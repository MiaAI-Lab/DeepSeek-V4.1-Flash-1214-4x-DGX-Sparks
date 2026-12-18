// GLP (GGUF Layer Projection) weightless steering loader and CUDA kernels.
// Implements GLP spec v3 (hc_fold_pre_engram) and v1 (residual_stream_post_layer)
// with per-row masking so stock and steered requests share one engine safely.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "model/config.h"

namespace comm {
class Ring;
}

namespace model::glp {

using bf16 = __nv_bfloat16;

constexpr const char* kHookPostLayer = "residual_stream_post_layer";
constexpr const char* kHookFoldPreEngram = "hc_fold_pre_engram";
constexpr int kSpecV1 = 1;
constexpr int kSpecV3 = 3;
constexpr double kUnitNormTol = 1e-3;

struct FileInfo {
  std::string path;
  std::string hook_point;
  std::string base_model;
  int spec_version = 0;
  bool mean_streams = false;  // true for hc_fold_pre_engram (spec v3)
  float alpha_default = 0.f;
  float alpha = 0.f;          // effective served alpha (after optional override)
  uint64_t layer_mask = 0;    // bit L set iff direction.L is present
  std::array<uint8_t, 32> file_sha256{};
  std::array<uint8_t, 32> content_sha256{};
  bool has_content_sha256 = false;
  uint64_t profile_fp = 0;    // rank-independent non-zero identity of this steering profile
  // [kLayers * kDim] row-major fp32; uncovered layers are zero-filled
  std::vector<float> directions;
};

// Fail-closed GGUF v3 GLP reader (matches spark_ds41/model/glp.py).
// Throws std::runtime_error (or returns false with *err) on any validation failure.
bool read_file(const std::string& path, float alpha_override, FileInfo* out, std::string* err);

// Hex formatting helper for 32-byte SHA-256 digests.
std::string hex32(const std::array<uint8_t, 32>& d);

// Device-resident GLP state for a Model::Impl.
struct State {
  bool loaded = false;
  bool mean_streams = false;  // true => Site 1 (attn write) + Site 2 (mean-stream post-FFN)
  int spec_version = 0;
  float alpha_host = 0.f;
  uint64_t layer_mask = 0;
  uint64_t profile_fp = 0;
  std::array<uint8_t, 32> file_sha256{};
  std::string hook_point;
  std::string model_name;
  float* directions_d = nullptr;  // [kLayers][kDim] fp32 on device
  float* alpha_d = nullptr;       // [1] fp32 on device

  bool has_layer(int L) const { return loaded && L >= 0 && L < kLayers && ((layer_mask >> L) & 1ull) != 0; }
  const float* dir(int L) const { return directions_d + (size_t)L * kDim; }
  void free();
};

// Load, validate, verify rank agreement across the 4-rank ring, and upload to device.
// Calls die() on any file error or cross-rank mismatch.
void bind(State& st, const std::string& path, const std::string& model_name, float alpha_override, comm::Ring& ring,
          int rank);

// Site 1 (standalone): project direction off sub [R][kDim] bf16 in place for rows where mask==null || mask[r]!=0.
void steer_sub(bf16* sub, int R, const float* dir, const float* alpha, const int32_t* mask, cudaStream_t s,
               bool pdl = false);

// Site 1 (decode fused with hc_post + hc_pre): for rows where mask[r]!=0, projects direction off sub[r],
// writes projected sub[r], computes mid[r] = hc_post(sub'[r], x[r], post[r], comb[r]) and
// yraw[r] = hc_pre(mid[r], pre[r]). Unmarked rows are bitwise untouched.
void attn_fold(bf16* sub, const bf16* x, const float* post, const float* comb, const float* pre, bf16* mid, bf16* yraw,
               int R, const float* dir, const float* alpha, const int32_t* mask, cudaStream_t s, bool pdl = true);

// Site 2 (decode): for rows where mask[r]!=0, projects direction off folded residual x[r][4][kDim] in place
// (using mean over 4 streams if mean_streams, else per-stream dot), and when yraw && pre are non-null recomputes
// yraw[r] = hc_pre(x'[r], pre[r]). Unmarked rows are bitwise untouched.
void ffn_post(bf16* x, const float* pre, bf16* yraw, int R, const float* dir, const float* alpha, bool mean_streams,
              const int32_t* mask, cudaStream_t s, bool pdl = true);

// Site 2 (prefill fused hc_post + steer): computes out[r] = steer(hc_post(sub[r], res[r], post[r], comb[r]))
// for all R rows in one DRAM pass.
void hc_post_steer(const bf16* sub, const bf16* res, const float* post, const float* comb, bf16* out, int R,
                   const float* dir, const float* alpha, bool mean_streams, cudaStream_t s);

}  // namespace model::glp
