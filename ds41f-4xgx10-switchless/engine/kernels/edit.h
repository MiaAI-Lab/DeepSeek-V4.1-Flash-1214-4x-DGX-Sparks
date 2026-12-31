// Run-time refusal edits (docs/refusal-edits.md): low-rank corrections of a projection's output, applied only
// on the rows whose request chose a variant that edits that projection. Stock rows are never written, so their
// bits are the unedited engine's; a launch whose rows are all stock reads the step's variants and returns.
//   kEditProj  (ablit):    y -= s Q (Q^T y)          Q [kDim][k] orthonormal, y the projection's output
//   kEditRank1 (derisked): y += s u (v^T x)          x the projection's input, v the matching slice of v
// Both are linear in what the rank holds, so they apply to a tensor-parallel partial as they apply to the sum:
// each rank corrects its own partial (decode) or each input slice's partial (prefill), and the all-reduce or the
// rank-order sum adds them as it adds the partials.
#pragma once
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "model/config.h"

namespace dsk {

constexpr int kEditVars = 4;      // variant ids 0 .. 3; 0 is stock and never edited
constexpr int kEditMaxK = 8;      // a projection's basis columns, at most
constexpr int kEditMaxSess = 16;  // model::ops::kMaxSess (checked where the model includes both)
constexpr int kEditSlots = 4;     // model::ops::kOutSlots: the debug counters' ring, by step
enum : uint8_t { kEditNone = 0, kEditProj = 1, kEditRank1 = 2 };

// Which variant each row of a call has: the step's (graph steps: row r of the call is row row0 + r of the step,
// its session sess[row0 + r], its variant sess_var[that session]; rows at or past *nrows are padding and left
// alone), or one for every row (eager calls, a prefill chunk of one session: sess_var null).
struct EditRows {
  const int32_t* sess_var = nullptr;  // device [kEditMaxSess] (ops::StepIn::edit_var)
  const int32_t* sess = nullptr;      // device [kMaxRows] (ops::StepIn::sess)
  const int32_t* nrows = nullptr;     // device (ops::StepIn::rows), or null: every row of the call is real
  int32_t row0 = 0;
  int32_t var = 0;
  // debug (DSGB10_EDIT_CHECK): +1 at count[row0 + r] for every row a launch corrects; with step given (device:
  // ops::StepIn::step), count is a ring [kEditSlots][kMaxRows] and the step's slot is step % kEditSlots
  uint32_t* count = nullptr;
  const uint32_t* step = nullptr;
};

// One projection of one layer: what each variant does there.
struct EditSite {
  uint8_t kind[kEditVars] = {};
  int32_t k[kEditVars] = {};           // kEditProj: Q's columns (1 .. kEditMaxK)
  float s[kEditVars] = {};             // kEditProj: the strength; kEditRank1: sigma
  const float* Q[kEditVars] = {};      // kEditProj: Q [kDim][k]; kEditRank1: u [kDim] (device)
  const float* V[kEditVars] = {};      // kEditRank1: v over the projection's whole input (device)
  const float* P[kEditVars] = {};      // kEditProj at the shared expert's w2: this rank's W2^T Q [kInterTile][k]
  uint32_t mask = 0;                   // bit v: kind[v] != kEditNone
  uint32_t* site_count = nullptr;      // debug, eager calls: +1 for every row a launch corrects, or null
};

// ---- host and device helpers (model/tests/edits_test.cpp checks them on the host) ----
__host__ __device__ inline float edit_pow2(int e) { return ldexpf(1.0f, e); }
// e4m3fn byte -> float (exact; 0x7f / 0xff are NaN)
__host__ __device__ inline float edit_e4m3(uint32_t b) {
  const uint32_t e = (b >> 3) & 15u, m = b & 7u;
  float v;
  if (e == 15u && m == 7u) {
    v = nanf("");
  } else if (e == 0u) {
    v = (float)m * (1.0f / 512.0f);  // m/8 * 2^-6
  } else {
    v = (1.0f + (float)m * 0.125f) * edit_pow2((int)e - 7);
  }
  return (b & 0x80u) ? -v : v;
}
// ue8m0 byte -> 2^(e - 127)
__host__ __device__ inline float edit_ue8m0(uint32_t e) { return edit_pow2((int)e - 127); }

// The shared expert's w2 input in a decode MoE workspace (the FP8 activations the up kernel wrote for w2):
// row m's kInterTile e4m3 values at q + m * q_ld, their ue8m0 scales (one per 32) at s + m * s_ld.
struct SharedH {
  const uint8_t* q = nullptr;
  const uint8_t* s = nullptr;
  size_t q_ld = 0, s_ld = 0;
};

// A site and its rows, for the MoE entry points that apply the shared expert's correction themselves (moe_prefill's
// MoePCfg::edit, moe_shared_slice): on the bf16 output of the shared expert, rows as the call's.
struct EditHook {
  EditSite site;
  EditRows rows;
};
// Where moe() / moe_routed() (M <= 16 rows) and moe_rows() (M <= 64) leave the shared expert's w2 input in their
// workspace ws after the call (moe.cu; valid until the workspace's next use).
SharedH moe_shared_h(const void* ws, int M);
SharedH moe_rows_shared_h(const void* ws, int M);

// y [R][kDim] bf16 (rows ld elements apart), in place. proj: rows whose variant projects here are corrected.
// xq given (x [R][kx] e4m3 with ue8m0 per 32 at xs, rows kx and kx/32 apart: the projection's input columns
// [x0, x0 + kx)): rows whose variant has a rank-1 term here get that slice's share s u (v[x0 ..]^T x).
void edit_rows_bf16(__nv_bfloat16* y, int ld, int R, const EditSite& site, const EditRows& rows, bool proj,
                    const uint8_t* xq, const uint8_t* xs, int kx, int x0, cudaStream_t st, bool pdl = true);
// y [R][kDim] fp32 (a MoE partial), in place: rows whose variant projects at the shared expert get
// y -= s Q (P^T h), h the row's shared-expert activations.
void edit_shared_h(float* y, int R, const SharedH& h, const EditSite& site, const EditRows& rows, cudaStream_t st,
                   bool pdl = true);
// debug: exp [kMaxRows] (a ring as EditRows::count with rows.step) = the variant of each row of the step (-1 past
// *rows): what the checks compare the counts with.
void edit_expect(const EditRows& rows, int32_t* exp, cudaStream_t st);
// debug (DSGB10_EDIT_CHECK): the values the shared expert's decode correction reads. h is where moe_shared_h /
// moe_rows_shared_h say the decode MoE left its w2 input; ref [R][kInterTile] e4m3 and refs [R][kInterTile / 32] ue8m0
// are the same activations computed again by the prefill GEMM (moe_shared_h_check). Per real row (rows.nrows), the
// relative L2 difference of the dequantised values; out (a ring as EditRows::count with rows.step) [kEditSlots]
// [kEditHOut]: rows checked, rows over kEditHTol, the largest difference (float bits). The two computations round
// differently, so a correct h differs by FP8 rounding (a few %); h read from the wrong place differs by ~1.
constexpr int kEditHOut = 4;
constexpr float kEditHTol = 0.25f;
void edit_check_h(const SharedH& h, const uint8_t* ref, const uint8_t* refs, int R, const EditRows& rows, uint32_t* out,
                  cudaStream_t st);

}  // namespace dsk
