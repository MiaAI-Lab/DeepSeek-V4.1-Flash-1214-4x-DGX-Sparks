#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

namespace {

uint32_t rng_state = 0x12345678u;
uint32_t xorshift() {
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return rng_state = x;
}
float rand_f(float lo, float hi) { return lo + (hi - lo) * ((xorshift() & 0xFFFFFFu) / float(0x1000000u)); }

template <class T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

void check_attn_24() {
  constexpr int R = 6, H = 24, D = 512, KMAX = 512, CAP = 1024;
  float2* table = dmalloc<float2>(CAP * 32);
  attn::rope_table_build(table, CAP, true, 0);

  std::vector<uint16_t> hq(R * H * D);
  for (auto& v : hq) v = __bfloat16_as_ushort(__float2bfloat16_rn(rand_f(-1.f, 1.f)));
  std::vector<float> hsink(H);
  for (int i = 0; i < H; ++i) hsink[i] = rand_f(-2.f, 2.f);
  std::vector<int> hpos(R);
  for (int r = 0; r < R; ++r) hpos[r] = 700 + r;
  std::vector<int> htopk(R * KMAX);
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < KMAX; ++k) htopk[r * KMAX + k] = k;

  std::vector<uint8_t> hwin_kv(attn::kRing * D), hwin_sc(attn::kRing * 16);
  for (auto& v : hwin_kv) v = uint8_t(xorshift() & 0x7Fu);
  for (auto& v : hwin_sc) v = uint8_t(125 + (xorshift() % 4));
  std::vector<uint8_t> hckv(CAP * (D / 2)), hcsc(CAP * 32);
  for (auto& v : hckv) v = uint8_t(xorshift() & 0xFFu);
  for (auto& v : hcsc) v = uint8_t(0x38 + (xorshift() & 0x07));

  uint16_t* dq24 = dmalloc<uint16_t>(R * H * D);
  uint16_t* dq16 = dmalloc<uint16_t>(R * 16 * D);
  uint16_t* dq8 = dmalloc<uint16_t>(R * 8 * D);
  std::vector<uint16_t> hq16(R * 16 * D), hq8(R * 8 * D);
  for (int r = 0; r < R; ++r) {
    memcpy(&hq16[r * 16 * D], &hq[r * H * D], 16 * D * 2);
    memcpy(&hq8[r * 8 * D], &hq[(r * H + 16) * D], 8 * D * 2);
  }
  CUDA_CHECK(cudaMemcpy(dq24, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dq16, hq16.data(), hq16.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dq8, hq8.data(), hq8.size() * 2, cudaMemcpyHostToDevice));

  float* dsink = dmalloc<float>(H);
  int* dpos = dmalloc<int>(R);
  int* dtopk = dmalloc<int>(R * KMAX);
  uint8_t* dwkv = dmalloc<uint8_t>(hwin_kv.size());
  uint8_t* dwsc = dmalloc<uint8_t>(hwin_sc.size());
  uint8_t* dckv = dmalloc<uint8_t>(hckv.size());
  uint8_t* dcsc = dmalloc<uint8_t>(hcsc.size());
  CUDA_CHECK(cudaMemcpy(dsink, hsink.data(), H * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dpos, hpos.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dtopk, htopk.data(), htopk.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dwkv, hwin_kv.data(), hwin_kv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dwsc, hwin_sc.data(), hwin_sc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dckv, hckv.data(), hckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dcsc, hcsc.data(), hcsc.size(), cudaMemcpyHostToDevice));

  attn::Window win{dwkv, dwsc};
  attn::Compressed ckv{dckv, dcsc, CAP};
  uint16_t* do24 = dmalloc<uint16_t>(R * H * D);
  uint16_t* do16 = dmalloc<uint16_t>(R * 16 * D);
  uint16_t* do8 = dmalloc<uint16_t>(R * 8 * D);
  float* po = dmalloc<float>(R * 10 * H * D);
  float* pml = dmalloc<float>(R * 10 * H * 2);
  attn::AttnScratch scr{po, pml, 10};

  for (int splits : {1, 10}) {
    attn::sparse_attn(dq24, dpos, {}, R, table, win, ckv, dtopk, KMAX, dsink, do24, splits, scr, 0, false, 24);
    attn::sparse_attn(dq16, dpos, {}, R, table, win, ckv, dtopk, KMAX, dsink, do16, splits, scr, 0, false, 16);
    attn::sparse_attn(dq8, dpos, {}, R, table, win, ckv, dtopk, KMAX, dsink + 16, do8, splits, scr, 0, false, 8);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> o24(R * H * D), o16(R * 16 * D), o8(R * 8 * D);
    CUDA_CHECK(cudaMemcpy(o24.data(), do24, o24.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o16.data(), do16, o16.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o8.data(), do8, o8.size() * 2, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (int r = 0; r < R; ++r) {
      for (int i = 0; i < 16 * D; ++i) bad += (o24[r * H * D + i] != o16[r * 16 * D + i]);
      for (int i = 0; i < 8 * D; ++i) bad += (o24[(r * H + 16) * D + i] != o8[r * 8 * D + i]);
    }
    printf("ok? sparse_attn 24h vs 16h+8h (splits=%d): %zu bit mismatches\n", splits, bad);
    if (bad) abort();
  }

  // Also test sparse_attn_p (prefill 24h vs 16h+8h)
  dsk::sparse_attn_p(dq24, dpos, R, table, win, ckv, dtopk, KMAX, dsink, do24, 0, 0, 24);
  dsk::sparse_attn_p(dq16, dpos, R, table, win, ckv, dtopk, KMAX, dsink, do16, 0, 0, 16);
  dsk::sparse_attn_p(dq8, dpos, R, table, win, ckv, dtopk, KMAX, dsink + 16, do8, 0, 0, 8);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> o24(R * H * D), o16(R * 16 * D), o8(R * 8 * D);
  CUDA_CHECK(cudaMemcpy(o24.data(), do24, o24.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(o16.data(), do16, o16.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(o8.data(), do8, o8.size() * 2, cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < 16 * D; ++i) bad += (o24[r * H * D + i] != o16[r * 16 * D + i]);
    for (int i = 0; i < 8 * D; ++i) bad += (o24[(r * H + 16) * D + i] != o8[r * 8 * D + i]);
  }
  printf("ok? sparse_attn_p 24h vs 16h+8h: %zu bit mismatches\n", bad);
  if (bad) abort();
}

void check_moe_768() {
  constexpr int E = 128, D = 5120, I = dsk::kInter;
  static_assert(I == 768, "TP3 kInter");
  // Allocate synthetic L3 routed weights + L1 shared weights
  const size_t w13_bytes = (size_t)E * I * (D / 2);
  const size_t s13_bytes = (size_t)E * I * (D / 32);
  const size_t w2_bytes = (size_t)E * D * (I / 2);
  const size_t s2_bytes = (size_t)E * D * (I / 32);
  uint8_t* w1 = dmalloc<uint8_t>(w13_bytes);
  uint8_t* s1 = dmalloc<uint8_t>(s13_bytes);
  uint8_t* w3 = dmalloc<uint8_t>(w13_bytes);
  uint8_t* s3 = dmalloc<uint8_t>(s13_bytes);
  uint8_t* w2 = dmalloc<uint8_t>(w2_bytes);
  uint8_t* s2 = dmalloc<uint8_t>(s2_bytes);
  // Distinct signs, experts and projections expose tile and row permutation mistakes.
  std::vector<uint8_t> buf(std::max(w13_bytes, w2_bytes));
  for (auto& x : buf) x = uint8_t(xorshift());
  CUDA_CHECK(cudaMemcpy(w1, buf.data(), w13_bytes, cudaMemcpyHostToDevice));
  for (auto& x : buf) x = uint8_t(xorshift());
  CUDA_CHECK(cudaMemcpy(w3, buf.data(), w13_bytes, cudaMemcpyHostToDevice));
  for (auto& x : buf) x = uint8_t(xorshift());
  CUDA_CHECK(cudaMemcpy(w2, buf.data(), w2_bytes, cudaMemcpyHostToDevice));
  std::vector<uint8_t> sbuf(std::max(s13_bytes, s2_bytes), 119);
  for (size_t i = 0; i < sbuf.size(); i += 7) sbuf[i] = 120;
  for (size_t i = 0; i < sbuf.size(); i += 997) sbuf[i] = 121;
  CUDA_CHECK(cudaMemcpy(s1, sbuf.data(), s13_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s3, sbuf.data(), s13_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s2, sbuf.data(), s2_bytes, cudaMemcpyHostToDevice));

  uint8_t* sh_w1 = dmalloc<uint8_t>((size_t)I * D);
  uint8_t* sh_s1 = dmalloc<uint8_t>((size_t)(I / 32) * (D / 32));
  uint8_t* sh_w3 = dmalloc<uint8_t>((size_t)I * D);
  uint8_t* sh_s3 = dmalloc<uint8_t>((size_t)(I / 32) * (D / 32));
  uint8_t* sh_w2 = dmalloc<uint8_t>((size_t)D * I);
  uint8_t* sh_s2 = dmalloc<uint8_t>((size_t)(D / 32) * (I / 32));
  for (size_t j = 0; j < (size_t)I * D; ++j) buf[j] = uint8_t(xorshift() & 0xBF);
  CUDA_CHECK(cudaMemcpy(sh_w1, buf.data(), (size_t)I * D, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(sh_s1, 119, (size_t)(I / 32) * (D / 32)));
  for (size_t j = 0; j < (size_t)I * D; ++j) buf[j] = uint8_t(xorshift() & 0xBF);
  CUDA_CHECK(cudaMemcpy(sh_w3, buf.data(), (size_t)I * D, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(sh_s3, 119, (size_t)(I / 32) * (D / 32)));
  CUDA_CHECK(cudaMemset(sh_w2, 0x38, (size_t)D * I));
  CUDA_CHECK(cudaMemset(sh_s2, 119, (size_t)(D / 32) * (I / 32)));

  // Scale codes
  uint32_t* c1 = dmalloc<uint32_t>(dsk::scale_code_words(E, I, D / 32));
  uint32_t* c3 = dmalloc<uint32_t>(dsk::scale_code_words(E, I, D / 32));
  uint32_t* c2 = dmalloc<uint32_t>(dsk::scale_code_words(E, D, I / 32));
  int b1 = 0, b3 = 0, b2 = 0;
  dsk::scale_code(s1, E, I, D / 32, c1, &b1, 0);
  dsk::scale_code(s3, E, I, D / 32, c3, &b3, 0);
  dsk::scale_code(s2, E, D, I / 32, c2, &b2, 0);

  dsk::MoeWeights mw{w1, s1, w3, s3, w2, s2, sh_w1, sh_s1, sh_w3, sh_s3, sh_w2, sh_s2};
  dsk::MoeWeights mw_cs = mw;
  mw_cs.c1 = {c1, (uint32_t)b1 * 0x01010101u};
  mw_cs.c3 = {c3, (uint32_t)b3 * 0x01010101u};
  mw_cs.c2 = {c2, (uint32_t)b2 * 0x01010101u};

  // Test M = 8 (48 distinct experts > 36!) and M = 16 (96 distinct experts > 72!)
  void* ws = dmalloc<uint8_t>(dsk::moe_workspace_bytes());
  void* rws = dmalloc<uint8_t>(dsk::moe_rows_workspace_bytes());
  for (int M : {1, 2, 3, 7, 8, 9, 15, 16}) {
    std::vector<__nv_bfloat16> hx(M * D);
    for (auto& v : hx) v = __float2bfloat16_rn(rand_f(-0.5f, 0.5f));
    __nv_bfloat16* dx = dmalloc<__nv_bfloat16>(M * D);
    uint8_t* xq = dmalloc<uint8_t>(M * D);
    uint8_t* xs = dmalloc<uint8_t>(M * (D / 32));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    dsk::act_quant(dx, M, D, xq, xs, 0);

    // Every pick distinct! M=8 -> 48 distinct experts (>36), M=16 -> 96 distinct experts (>72)
    std::vector<int> hidx(M * 6);
    std::vector<float> hwts(M * 6);
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < 6; ++k) {
        hidx[m * 6 + k] = (m * 6 + k) % E;
        hwts[m * 6 + k] = 0.25f;
      }
    int* didx = dmalloc<int>(M * 6);
    float* dwts = dmalloc<float>(M * 6);
    CUDA_CHECK(cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwts, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));

    float* y_raw = dmalloc<float>(M * D);
    float* y_cs = dmalloc<float>(M * D);
    float* y_rows = dmalloc<float>(M * D);
    float* y_pf = dmalloc<float>(M * D);
    void* pws = dmalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, E));

    dsk::moe(xq, xs, M, didx, dwts, mw, ws, y_raw, dsk::MoeCfg{}, 0);
    dsk::MoeCfg serving{};
    serving.down = 2;
    serving.compact = true;
    dsk::moe(xq, xs, M, didx, dwts, mw_cs, ws, y_cs, serving, 0);
    dsk::moe_rows(xq, xs, M, didx, dwts, mw_cs, rws, y_rows, 0);
    dsk::moe_prefill(xq, xs, M, didx, dwts, E, mw_cs, pws, y_pf, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> a(M * D), b(M * D), c(M * D), d(M * D);
    CUDA_CHECK(cudaMemcpy(a.data(), y_raw, a.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), y_cs, b.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(c.data(), y_rows, c.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(d.data(), y_pf, d.size() * 4, cudaMemcpyDeviceToHost));
    size_t diff_cs = 0, diff_rg = 0;
    float max_pf_diff = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
      if (!std::isfinite(a[i]) || !std::isfinite(d[i]) || memcmp(&a[i], &b[i], 4) != 0) ++diff_cs;
      if (memcmp(&a[i], &c[i], 4) != 0) ++diff_rg;
      max_pf_diff = fmaxf(max_pf_diff, fabsf(a[i] - d[i]));
    }
    printf("ok? moe 768 M=%d (%d distinct experts): cs_diff=%zu rg_diff=%zu pf_max_diff=%.6f\n",
           M, M * 6, diff_cs, diff_rg, max_pf_diff);
    if (diff_cs || diff_rg || !(max_pf_diff < 1e-2f)) abort();
    cudaFree(dx); cudaFree(xq); cudaFree(xs); cudaFree(didx); cudaFree(dwts);
    cudaFree(y_raw); cudaFree(y_cs); cudaFree(y_rows); cudaFree(y_pf); cudaFree(pws);
  }

  // Test prefill M=2048 across k_moe_down_p, k_moe_down_g(D=3, D=6), and k_moe_up_96x192 (TMA!)
  constexpr int MP = 2048;
  __nv_bfloat16* dx = dmalloc<__nv_bfloat16>(MP * D);
  uint8_t* xq = dmalloc<uint8_t>(MP * D);
  uint8_t* xs = dmalloc<uint8_t>(MP * (D / 32));
  std::vector<__nv_bfloat16> prefill_x((size_t)MP * D);
  for (auto& v : prefill_x) v = __float2bfloat16_rn(rand_f(-0.5f, 0.5f));
  CUDA_CHECK(cudaMemcpy(dx, prefill_x.data(), prefill_x.size() * 2, cudaMemcpyHostToDevice));
  dsk::act_quant(dx, MP, D, xq, xs, 0);
  std::vector<int> hidx(MP * 6);
  std::vector<float> hwts(MP * 6, 0.25f);
  for (int m = 0; m < MP; ++m)
    for (int k = 0; k < 6; ++k) hidx[m * 6 + k] = (m * 7 + k * 13) % E;
  int* didx = dmalloc<int>(MP * 6);
  float* dwts = dmalloc<float>(MP * 6);
  CUDA_CHECK(cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dwts, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));
  void* pws = dmalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(MP, E));
  float* yp0 = dmalloc<float>(MP * D);
  float* yp1 = dmalloc<float>(MP * D);
  float* yp2 = dmalloc<float>(MP * D);

  dsk::PrefillTuning t{};
  t.dgrp = 0; dsk::prefill_tuning(t);
  dsk::moe_prefill(xq, xs, MP, didx, dwts, E, mw_cs, pws, yp0, 0);
  t.dgrp = 10; t.dring = 3; dsk::prefill_tuning(t);
  dsk::moe_prefill(xq, xs, MP, didx, dwts, E, mw_cs, pws, yp1, 0);
  t.dgrp = 10; t.dring = 6; dsk::prefill_tuning(t);
  dsk::moe_prefill(xq, xs, MP, didx, dwts, E, mw_cs, pws, yp2, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> v0(MP * D), v1(MP * D), v2(MP * D);
  CUDA_CHECK(cudaMemcpy(v0.data(), yp0, v0.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(v1.data(), yp1, v1.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(v2.data(), yp2, v2.size() * 4, cudaMemcpyDeviceToHost));
  size_t d1 = 0, d2 = 0;
  for (size_t i = 0; i < v0.size(); ++i) {
    d1 += (memcmp(&v0[i], &v1[i], 4) != 0);
    d2 += (memcmp(&v0[i], &v2[i], 4) != 0);
  }
  printf("ok? moe_prefill 768 M=2048 (TMA up96 + down_p vs down_g D=3/6): diff_d3=%zu diff_d6=%zu\n", d1, d2);
  if (d1 || d2) abort();
}

void check_sum3_no_stale_slot3() {
  constexpr size_t N = 5120 * 16;
  std::vector<__nv_bfloat16> h(4 * N);
  for (size_t i = 0; i < N; ++i) {
    h[0 * N + i] = __float2bfloat16_rn(1.0f);
    h[1 * N + i] = __float2bfloat16_rn(2.0f);
    h[2 * N + i] = __float2bfloat16_rn(4.0f);
    h[3 * N + i] = __float2bfloat16_rn(999.0f);  // poison 4th slot (A4 check!)
  }
  __nv_bfloat16* dp = dmalloc<__nv_bfloat16>(4 * N);
  __nv_bfloat16* dout = dmalloc<__nv_bfloat16>(N);
  CUDA_CHECK(cudaMemcpy(dp, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  dsk::sum4_bf16_p(dp, N, N, dout, 0, 3);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> out(N);
  CUDA_CHECK(cudaMemcpy(out.data(), dout, N * 2, cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < N; ++i) bad += (__bfloat162float(out[i]) != 7.0f);
  printf("ok? sum4_bf16_p(n_parts=3) ignores poisoned slot 3: %zu mismatches\n", bad);
  if (bad) abort();
}

}  // namespace

int main() {
  check_attn_24();
  check_moe_768();
  check_sum3_no_stale_slot3();
  printf("GATE 5 ALL PASS\n");
  return 0;
}
