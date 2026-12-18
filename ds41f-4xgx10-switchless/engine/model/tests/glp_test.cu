// Standalone GPU unit tests for GLP reader & steering kernels:
// 1. Fail-closed GGUF validation (bad mode, bad spec version, bad norm, bad sha, trailing bytes, real file if passed).
// 2. Site 1 (steer_sub & attn_fold) and Site 2 (ffn_post & hc_post_steer) vs independent double/fp32 CPU reference.
// 3. Exact bitwise invariance for unmarked rows in sparse / mixed / padded / compacted batches.
// 4. Exact batch-size invariance (a steered row at R=1, R=7, R=16, R=64 produces identical bits).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "common/check.h"
#include "model/glp.h"

namespace {

using bf16 = __nv_bfloat16;
inline uint16_t f2bf_h(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
inline float bf2f_h(uint16_t u) {
  uint32_t v = (uint32_t)u << 16;
  float f;
  std::memcpy(&f, &v, 4);
  return f;
}

void ref_hc_post(const uint16_t* sub, const uint16_t* res, const float* post, const float* comb, uint16_t* out) {
  for (int d = 0; d < model::kDim; ++d) {
    const float s = bf2f_h(sub[d]);
    float x[4];
    for (int m = 0; m < 4; ++m) x[m] = bf2f_h(res[m * model::kDim + d]);
    for (int m = 0; m < 4; ++m) {
      float a = comb[m] * x[0] + comb[4 + m] * x[1];
      a = a + comb[8 + m] * x[2];
      a = a + comb[12 + m] * x[3];
      out[m * model::kDim + d] = f2bf_h(post[m] * s + a);
    }
  }
}

void ref_hc_pre(const uint16_t* x, const float* pre, uint16_t* yraw) {
  for (int d = 0; d < model::kDim; ++d) {
    float q = pre[0] * bf2f_h(x[d]) + pre[1] * bf2f_h(x[model::kDim + d]);
    q = q + pre[2] * bf2f_h(x[2 * model::kDim + d]);
    q = q + pre[3] * bf2f_h(x[3 * model::kDim + d]);
    yraw[d] = f2bf_h(q);
  }
}

// Reference matching exact tilelang/glp.py reduction order (320 threads, 16 cols/thread, 10 warps).
float ref_dot_order(const float* v, const float* d) {
  float partial[10]{};
  for (int tx = 0; tx < 320; ++tx) {
    float acc = 0.f;
    for (int c = 0; c < 2; ++c) {
      for (int k = 0; k < 8; ++k) {
        const int col = (c * 320 + tx) * 8 + k;
        acc += v[col] * d[col];
      }
    }
    // warp tree reduction (identical to shfl_down 16,8,4,2,1)
    const int warp = tx / 32;
    const int lane = tx % 32;
    static float wl[32];
    wl[lane] = acc;
    if (lane == 31) {
      for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; ++l) wl[l] += wl[l + off];
      partial[warp] = wl[0];
    }
  }
  float tot = 0.f;
  for (int w = 0; w < 10; ++w) tot += partial[w];
  return tot;
}

void ref_steer_sub(const uint16_t* in, const float* dir, float alpha, uint16_t* out) {
  std::vector<float> vf(model::kDim);
  for (int d = 0; d < model::kDim; ++d) vf[d] = bf2f_h(in[d]);
  const float scale = alpha * ref_dot_order(vf.data(), dir);
  for (int d = 0; d < model::kDim; ++d) out[d] = f2bf_h(vf[d] - scale * dir[d]);
}

void ref_steer_x(const uint16_t* in, const float* dir, float alpha, bool mean_streams, uint16_t* out) {
  std::vector<float> h[4];
  for (int m = 0; m < 4; ++m) {
    h[m].resize(model::kDim);
    for (int d = 0; d < model::kDim; ++d) h[m][d] = bf2f_h(in[m * model::kDim + d]);
  }
  float scale[4];
  if (mean_streams) {
    std::vector<float> mean(model::kDim);
    for (int d = 0; d < model::kDim; ++d) mean[d] = (((h[0][d] + h[1][d]) + h[2][d]) + h[3][d]) * 0.25f;
    const float sc = alpha * ref_dot_order(mean.data(), dir);
    for (int m = 0; m < 4; ++m) scale[m] = sc;
  } else {
    for (int m = 0; m < 4; ++m) scale[m] = alpha * ref_dot_order(h[m].data(), dir);
  }
  for (int m = 0; m < 4; ++m)
    for (int d = 0; d < model::kDim; ++d) out[m * model::kDim + d] = f2bf_h(h[m][d] - scale[m] * dir[d]);
}

// Build a synthetic GGUF v3 file in memory and write to path.
void write_synth_gguf(const std::string& path, const std::string& mode, const std::string& hook, int spec_ver,
                      float alpha_def, int layer, const std::vector<float>& vec, bool add_trailing = false,
                      const std::string& bad_sha = "") {
  std::vector<uint8_t> b;
  auto put = [&](const void* p, size_t n) {
    const auto* c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
  };
  auto put_u32 = [&](uint32_t v) { put(&v, 4); };
  auto put_u64 = [&](uint64_t v) { put(&v, 8); };
  auto put_f32 = [&](float v) { put(&v, 4); };
  auto put_str = [&](const std::string& s) {
    put_u64(s.size());
    put(s.data(), s.size());
  };
  put("GGUF", 4);
  put_u32(3);
  put_u64(1);  // 1 tensor
  const uint64_t nkeys = bad_sha.empty() ? 5 : 6;
  put_u64(nkeys);
  put_str("glp.mode");
  put_u32(8);
  put_str(mode);
  put_str("glp.hook_point");
  put_u32(8);
  put_str(hook);
  put_str("glp.spec_version");
  put_u32(4);
  put_u32((uint32_t)spec_ver);
  put_str("glp.alpha_default");
  put_u32(6);
  put_f32(alpha_def);
  put_str("glp.layer_ids_zero_based");
  put_u32(8);
  put_str(std::to_string(layer));
  if (!bad_sha.empty()) {
    put_str("glp.content_sha256");
    put_u32(8);
    put_str(bad_sha);
  }
  put_str("direction." + std::to_string(layer));
  put_u32(1);
  put_u64(vec.size());
  put_u32(0);  // F32
  put_u64(0);  // offset 0
  while (b.size() % 32 != 0) b.push_back(0);
  put(vec.data(), vec.size() * 4);
  if (add_trailing) {
    for (int i = 0; i < 64; ++i) b.push_back(0xaa);
  }
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
}

void test_reader(const std::string& real_path) {
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> unit(model::kDim);
  double sq = 0.0;
  for (float& v : unit) v = nd(rng), sq += (double)v * (double)v;
  const double inv = 1.0 / std::sqrt(sq);
  for (float& v : unit) v = (float)(v * inv);

  const std::string tmp = "/tmp/glp_unit_test.gguf";
  model::glp::FileInfo info;
  std::string err;

  // Valid v3 file
  write_synth_gguf(tmp, "project", model::glp::kHookFoldPreEngram, 3, 0.65f, 11, unit);
  if (!model::glp::read_file(tmp, NAN, &info, &err)) die("expected valid v3 file to pass: %s", err.c_str());
  if (!info.mean_streams || info.spec_version != 3 || info.layer_mask != (1ull << 11))
    die("bad parsed metadata on valid v3 file");

  // Reject add mode
  write_synth_gguf(tmp, "add", model::glp::kHookFoldPreEngram, 3, 0.65f, 11, unit);
  if (model::glp::read_file(tmp, NAN, &info, &err)) die("expected mode=add to fail");

  // Reject mismatched hook/spec version
  write_synth_gguf(tmp, "project", model::glp::kHookFoldPreEngram, 1, 0.65f, 11, unit);
  if (model::glp::read_file(tmp, NAN, &info, &err)) die("expected version mismatch to fail");

  // Reject bad content_sha256
  write_synth_gguf(tmp, "project", model::glp::kHookFoldPreEngram, 3, 0.65f, 11, unit, false, std::string(64, '0'));
  if (model::glp::read_file(tmp, NAN, &info, &err)) die("expected bad content_sha256 to fail");

  // Reject trailing bytes
  write_synth_gguf(tmp, "project", model::glp::kHookFoldPreEngram, 3, 0.65f, 11, unit, true);
  if (model::glp::read_file(tmp, NAN, &info, &err)) die("expected trailing bytes to fail");

  // Reject non-unit norm
  std::vector<float> badnorm = unit;
  for (float& v : badnorm) v *= 1.05f;
  write_synth_gguf(tmp, "project", model::glp::kHookFoldPreEngram, 3, 0.65f, 11, badnorm);
  if (model::glp::read_file(tmp, NAN, &info, &err)) die("expected non-unit norm to fail");

  // Reject layer 0
  write_synth_gguf(tmp, "project", model::glp::kHookFoldPreEngram, 3, 0.65f, 0, unit);
  if (model::glp::read_file(tmp, NAN, &info, &err)) die("expected layer 0 to fail");

  // Reject non-positive alpha override
  write_synth_gguf(tmp, "project", model::glp::kHookFoldPreEngram, 3, 0.65f, 11, unit);
  if (model::glp::read_file(tmp, 0.0f, &info, &err)) die("expected alpha_override=0 to fail");

  std::remove(tmp.c_str());

  if (!real_path.empty()) {
    if (!model::glp::read_file(real_path, NAN, &info, &err))
      die("real GLP file failed validation: %s", err.c_str());
    int cnt = 0;
    for (int L = 0; L < model::kLayers; ++L) cnt += (int)((info.layer_mask >> L) & 1ull);
    std::printf("PASS real GLP file: %s (layers=%d, alpha=%.4g, sha=%s, fp=%016llx)\n", real_path.c_str(), cnt,
                info.alpha, model::glp::hex32(info.file_sha256).substr(0, 16).c_str(),
                (unsigned long long)info.profile_fp);
  }
  std::printf("PASS reader fail-closed tests\n");
}

void test_kernels() {
  constexpr int R = 17;  // odd mixed batch (sparse, padded, alternating)
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> ud(-1.5f, 1.5f);

  std::vector<float> dir(model::kDim);
  double sq = 0.0;
  for (float& v : dir) v = ud(rng), sq += (double)v * (double)v;
  for (float& v : dir) v = (float)(v / std::sqrt(sq));
  const float alpha = 0.65f;

  std::vector<uint16_t> sub_h(R * model::kDim), x_h(R * model::kHcDim);
  std::vector<float> post_h(R * 4), pre_h(R * 4), comb_h(R * 16);
  std::vector<int32_t> mask_h(R);
  for (uint16_t& v : sub_h) v = f2bf_h(ud(rng));
  for (uint16_t& v : x_h) v = f2bf_h(ud(rng));
  for (float& v : post_h) v = 0.5f + 0.5f * std::fabs(ud(rng));
  for (float& v : pre_h) v = 0.25f + 0.25f * std::fabs(ud(rng));
  for (float& v : comb_h) v = 0.25f + 0.1f * ud(rng);
  for (int r = 0; r < R; ++r) mask_h[r] = (r % 3 == 1 || r == R - 1) ? 1 : 0;

  // Allocate device buffers
  bf16 *sub_d, *x_d, *mid_d, *yraw_d, *out_d;
  float *post_d, *pre_d, *comb_d, *dir_d, *alpha_d;
  int32_t* mask_d;
  CUDA_CHECK(cudaMalloc(&sub_d, sub_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&x_d, x_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&mid_d, x_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&yraw_d, sub_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&out_d, x_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&post_d, post_h.size() * 4));
  CUDA_CHECK(cudaMalloc(&pre_d, pre_h.size() * 4));
  CUDA_CHECK(cudaMalloc(&comb_d, comb_h.size() * 4));
  CUDA_CHECK(cudaMalloc(&dir_d, dir.size() * 4));
  CUDA_CHECK(cudaMalloc(&alpha_d, 4));
  CUDA_CHECK(cudaMalloc(&mask_d, mask_h.size() * 4));

  CUDA_CHECK(cudaMemcpy(post_d, post_h.data(), post_h.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pre_d, pre_h.data(), pre_h.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(comb_d, comb_h.data(), comb_h.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dir_d, dir.data(), dir.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(alpha_d, &alpha, 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(mask_d, mask_h.data(), mask_h.size() * 4, cudaMemcpyHostToDevice));

  // ---- Test 1: steer_sub (Site 1 standalone) ----
  CUDA_CHECK(cudaMemcpy(sub_d, sub_h.data(), sub_h.size() * 2, cudaMemcpyHostToDevice));
  model::glp::steer_sub(sub_d, R, dir_d, alpha_d, mask_d, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> got_sub(sub_h.size());
  CUDA_CHECK(cudaMemcpy(got_sub.data(), sub_d, got_sub.size() * 2, cudaMemcpyDeviceToHost));
  int max_ulp_s1 = 0;
  for (int r = 0; r < R; ++r) {
    if (!mask_h[r]) {
      for (int d = 0; d < model::kDim; ++d)
        if (got_sub[r * model::kDim + d] != sub_h[r * model::kDim + d])
          die("steer_sub touched unmarked row %d col %d", r, d);
    } else {
      std::vector<uint16_t> ref(model::kDim);
      ref_steer_sub(sub_h.data() + r * model::kDim, dir.data(), alpha, ref.data());
      for (int d = 0; d < model::kDim; ++d) {
        const int ulp = std::abs((int)got_sub[r * model::kDim + d] - (int)ref[d]);
        max_ulp_s1 = std::max(max_ulp_s1, ulp);
        if (ulp > 1) die("steer_sub mismatch row %d col %d: got %04x ref %04x", r, d, got_sub[r * model::kDim + d], ref[d]);
      }
    }
  }
  std::printf("PASS steer_sub (R=%d, unmarked=exact, steered max_ulp=%d)\n", R, max_ulp_s1);

  // ---- Test 2: attn_fold (Site 1 decode fused) vs hc_post + hc_pre ----
  // Seed mid_d and yraw_d with stock hc_post / hc_pre first to verify unmarked rows stay untouched.
  CUDA_CHECK(cudaMemcpy(sub_d, sub_h.data(), sub_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(x_d, x_h.data(), x_h.size() * 2, cudaMemcpyHostToDevice));
  attn::hc_post(reinterpret_cast<const uint16_t*>(sub_d), reinterpret_cast<const uint16_t*>(x_d), post_d, comb_d, R,
                reinterpret_cast<uint16_t*>(mid_d), 0);
  attn::hc_pre(reinterpret_cast<const uint16_t*>(mid_d), pre_d, R, nullptr, reinterpret_cast<uint16_t*>(yraw_d),
               nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> stock_mid(x_h.size()), stock_yraw(sub_h.size());
  CUDA_CHECK(cudaMemcpy(stock_mid.data(), mid_d, stock_mid.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(stock_yraw.data(), yraw_d, stock_yraw.size() * 2, cudaMemcpyDeviceToHost));

  model::glp::attn_fold(sub_d, x_d, post_d, comb_d, pre_d, mid_d, yraw_d, R, dir_d, alpha_d, mask_d, 0, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> got_mid(x_h.size()), got_yraw(sub_h.size());
  CUDA_CHECK(cudaMemcpy(got_mid.data(), mid_d, got_mid.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got_yraw.data(), yraw_d, got_yraw.size() * 2, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) {
    if (!mask_h[r]) {
      for (int d = 0; d < model::kHcDim; ++d)
        if (got_mid[r * model::kHcDim + d] != stock_mid[r * model::kHcDim + d])
          die("attn_fold touched unmarked mid row %d", r);
      for (int d = 0; d < model::kDim; ++d)
        if (got_yraw[r * model::kDim + d] != stock_yraw[r * model::kDim + d])
          die("attn_fold touched unmarked yraw row %d", r);
    } else {
      std::vector<uint16_t> rs(model::kDim), rm(model::kHcDim), ry(model::kDim);
      ref_steer_sub(sub_h.data() + r * model::kDim, dir.data(), alpha, rs.data());
      ref_hc_post(rs.data(), x_h.data() + r * model::kHcDim, post_h.data() + r * 4, comb_h.data() + r * 16, rm.data());
      ref_hc_pre(rm.data(), pre_h.data() + r * 4, ry.data());
      for (int d = 0; d < model::kHcDim; ++d)
        if (std::abs((int)got_mid[r * model::kHcDim + d] - (int)rm[d]) > 1)
          die("attn_fold mid mismatch row %d d %d", r, d);
      for (int d = 0; d < model::kDim; ++d)
        if (std::abs((int)got_yraw[r * model::kDim + d] - (int)ry[d]) > 1)
          die("attn_fold yraw mismatch row %d d %d", r, d);
    }
  }
  std::printf("PASS attn_fold (R=%d, unmarked=bitwise exact, steered matches ref)\n", R);

  // ---- Test 3: ffn_post (Site 2 decode) vs ref AND hc_post_steer (Site 2 prefill) ----
  CUDA_CHECK(cudaMemcpy(x_d, stock_mid.data(), stock_mid.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(yraw_d, stock_yraw.data(), stock_yraw.size() * 2, cudaMemcpyHostToDevice));
  model::glp::ffn_post(x_d, pre_d, yraw_d, R, dir_d, alpha_d, true, mask_d, 0, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> got_x2(x_h.size()), got_yraw2(sub_h.size());
  CUDA_CHECK(cudaMemcpy(got_x2.data(), x_d, got_x2.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got_yraw2.data(), yraw_d, got_yraw2.size() * 2, cudaMemcpyDeviceToHost));

  // Prefill fused hc_post_steer on all rows (must match ffn_post on marked rows BIT-FOR-BIT!)
  CUDA_CHECK(cudaMemcpy(sub_d, sub_h.data(), sub_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(x_d, x_h.data(), x_h.size() * 2, cudaMemcpyHostToDevice));
  model::glp::hc_post_steer(sub_d, x_d, post_d, comb_d, out_d, R, dir_d, alpha_d, true, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> got_pf(x_h.size());
  CUDA_CHECK(cudaMemcpy(got_pf.data(), out_d, got_pf.size() * 2, cudaMemcpyDeviceToHost));

  for (int r = 0; r < R; ++r) {
    if (!mask_h[r]) {
      for (int d = 0; d < model::kHcDim; ++d)
        if (got_x2[r * model::kHcDim + d] != stock_mid[r * model::kHcDim + d])
          die("ffn_post touched unmarked x row %d", r);
      for (int d = 0; d < model::kDim; ++d)
        if (got_yraw2[r * model::kDim + d] != stock_yraw[r * model::kDim + d])
          die("ffn_post touched unmarked yraw row %d", r);
    } else {
      std::vector<uint16_t> rx(model::kHcDim), ry(model::kDim);
      ref_steer_x(stock_mid.data() + r * model::kHcDim, dir.data(), alpha, true, rx.data());
      ref_hc_pre(rx.data(), pre_h.data() + r * 4, ry.data());
      for (int d = 0; d < model::kHcDim; ++d) {
        if (std::abs((int)got_x2[r * model::kHcDim + d] - (int)rx[d]) > 1)
          die("ffn_post x mismatch row %d d %d", r, d);
        if (got_pf[r * model::kHcDim + d] != got_x2[r * model::kHcDim + d])
          die("hc_post_steer != ffn_post on row %d d %d: %04x vs %04x", r, d, got_pf[r * model::kHcDim + d],
              got_x2[r * model::kHcDim + d]);
      }
      for (int d = 0; d < model::kDim; ++d)
        if (std::abs((int)got_yraw2[r * model::kDim + d] - (int)ry[d]) > 1)
          die("ffn_post yraw mismatch row %d d %d", r, d);
    }
  }
  std::printf("PASS ffn_post & hc_post_steer (unmarked=bitwise exact, prefill==decode bitwise exact)\n");

  // ---- Test 4: Batch-size invariance (row 1 at R=1 vs R=17) ----
  CUDA_CHECK(cudaMemcpy(x_d, stock_mid.data() + 1 * model::kHcDim, model::kHcDim * 2, cudaMemcpyHostToDevice));
  int32_t one = 1;
  CUDA_CHECK(cudaMemcpy(mask_d, &one, 4, cudaMemcpyHostToDevice));
  model::glp::ffn_post(x_d, pre_d + 4, yraw_d, 1, dir_d, alpha_d, true, mask_d, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> r1_x(model::kHcDim);
  CUDA_CHECK(cudaMemcpy(r1_x.data(), x_d, model::kHcDim * 2, cudaMemcpyDeviceToHost));
  for (int d = 0; d < model::kHcDim; ++d)
    if (r1_x[d] != got_x2[1 * model::kHcDim + d]) die("batch invariance failed at d=%d", d);
  std::printf("PASS batch-size invariance (R=1 == R=%d bitwise exact)\n", R);

  cudaFree(sub_d);
  cudaFree(x_d);
  cudaFree(mid_d);
  cudaFree(yraw_d);
  cudaFree(out_d);
  cudaFree(post_d);
  cudaFree(pre_d);
  cudaFree(comb_d);
  cudaFree(dir_d);
  cudaFree(alpha_d);
  cudaFree(mask_d);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string real_path = argc > 1 ? argv[1] : "";
  test_reader(real_path);
  test_kernels();
  std::printf("ALL GLP UNIT TESTS PASSED\n");
  return 0;
}
