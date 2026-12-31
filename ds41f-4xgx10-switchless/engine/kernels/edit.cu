// Run-time refusal edits (edit.h, docs/refusal-edits.md). One CTA per row; a row whose variant has nothing to do
// at the site returns at once, so a launch over stock rows costs its launch and one read of the step's variants.
// Sums are in fp32 in a fixed order (per thread, then the warps in order), so a row's correction does not depend
// on the other rows of its call.
#include "kernels/edit.h"

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

constexpr int kT = 256;              // threads per CTA
constexpr int kW = kT / 32;
constexpr int kPer = model::kDim / kT;  // output elements per thread (20)
static_assert(model::kDim % kT == 0);

__device__ __forceinline__ int row_var(const EditRows& e, int r) {
  if (!e.sess_var) return e.var;
  const int g = e.row0 + r;
  if (e.nrows && g >= *e.nrows) return 0;
  const int s = min(max(e.sess[g], 0), kEditMaxSess - 1);
  return e.sess_var[s];
}

// n values per thread summed over the CTA; every thread gets the sums (fixed order: lanes by shuffles, then warps
// 0 .. kW - 1).
template <int N>
__device__ __forceinline__ void cta_sums(float (&v)[N], int n, float (*red)[kEditMaxK]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int c = 0; c < N; ++c)
    if (c < n) v[c] = warp_sum(v[c]);
  if (lane == 0)
#pragma unroll
    for (int c = 0; c < N; ++c)
      if (c < n) red[warp][c] = v[c];
  __syncthreads();
#pragma unroll
  for (int c = 0; c < N; ++c)
    if (c < n) {
      float t = 0.f;
      for (int w = 0; w < kW; ++w) t += red[w][c];
      v[c] = t;
    }
}

__device__ __forceinline__ void counted(const EditRows& rows, const EditSite& site, int r) {
  if (threadIdx.x != 0) return;
  if (rows.count)
    atomicAdd(rows.count + (rows.step ? (size_t)(*rows.step % kEditSlots) * model::kMaxRows : 0) + rows.row0 + r, 1u);
  if (site.site_count) atomicAdd(site.site_count, 1u);
}

__global__ void __launch_bounds__(kT) k_edit_rows_bf16(__nv_bfloat16* y, int ld, EditSite site, EditRows rows,
                                                       int proj, const uint8_t* xq, const uint8_t* xs, int kx, int x0) {
  pdl_launch_dependents();
  pdl_wait();
  const int r = blockIdx.x, t = threadIdx.x;
  const int v = row_var(rows, r);
  if (v <= 0 || v >= kEditVars) return;
  const int kind = site.kind[v];
  if (!(kind == kEditProj && proj) && !(kind == kEditRank1 && xq)) return;
  __shared__ float red[kW][kEditMaxK];
  __nv_bfloat16* yr = y + (size_t)r * ld;
  float yv[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) yv[j] = __bfloat162float(yr[t + kT * j]);
  const float s = site.s[v];
  if (kind == kEditProj) {
    const int k = site.k[v];
    const float* Q = site.Q[v];
    float d[kEditMaxK];
#pragma unroll
    for (int c = 0; c < kEditMaxK; ++c) d[c] = 0.f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = t + kT * j;
#pragma unroll
      for (int c = 0; c < kEditMaxK; ++c)
        if (c < k) d[c] += Q[(size_t)i * k + c] * yv[j];
    }
    cta_sums(d, k, red);
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = t + kT * j;
      float q = 0.f;
#pragma unroll
      for (int c = 0; c < kEditMaxK; ++c)
        if (c < k) q += Q[(size_t)i * k + c] * d[c];
      yr[i] = __float2bfloat16_rn(yv[j] - s * q);
    }
  } else {
    const float* u = site.Q[v];
    const float* vv = site.V[v] + x0;
    const uint8_t* xr = xq + (size_t)r * kx;
    const uint8_t* sr = xs + (size_t)r * (kx / 32);
    float a[1] = {0.f};
    for (int j = t; j < kx; j += kT) a[0] += vv[j] * (edit_e4m3(xr[j]) * edit_ue8m0(sr[j >> 5]));
    cta_sums(a, 1, red);
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = t + kT * j;
      yr[i] = __float2bfloat16_rn(yv[j] + s * u[i] * a[0]);
    }
  }
  counted(rows, site, r);
}

__global__ void __launch_bounds__(kT) k_edit_shared_h(float* y, SharedH h, EditSite site, EditRows rows) {
  pdl_launch_dependents();
  pdl_wait();
  const int r = blockIdx.x, t = threadIdx.x;
  const int v = row_var(rows, r);
  if (v <= 0 || v >= kEditVars || site.kind[v] != kEditProj) return;
  __shared__ float red[kW][kEditMaxK];
  const int k = site.k[v];
  const float* P = site.P[v];
  const float* Q = site.Q[v];
  const uint8_t* hq = h.q + (size_t)r * h.q_ld;
  const uint8_t* hs = h.s + (size_t)r * h.s_ld;
  float d[kEditMaxK];
#pragma unroll
  for (int c = 0; c < kEditMaxK; ++c) d[c] = 0.f;
  for (int j = t; j < model::kInterTile; j += kT) {
    const float hv = edit_e4m3(hq[j]) * edit_ue8m0(hs[j >> 5]);
#pragma unroll
    for (int c = 0; c < kEditMaxK; ++c)
      if (c < k) d[c] += P[(size_t)j * k + c] * hv;
  }
  cta_sums(d, k, red);
  const float s = site.s[v];
  float* yr = y + (size_t)r * model::kDim;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = t + kT * j;
    float q = 0.f;
#pragma unroll
    for (int c = 0; c < kEditMaxK; ++c)
      if (c < k) q += Q[(size_t)i * k + c] * d[c];
    yr[i] -= s * q;
  }
  counted(rows, site, r);
}

__global__ void k_edit_expect(EditRows rows, int32_t* exp) {
  const int r = threadIdx.x;
  if (r >= model::kMaxRows) return;
  if (rows.step) exp += (size_t)(*rows.step % kEditSlots) * model::kMaxRows;
  exp[r] = rows.nrows && r >= *rows.nrows ? -1 : row_var(rows, r);
}

__global__ void __launch_bounds__(kT) k_edit_check_h(SharedH h, const uint8_t* ref, const uint8_t* refs, EditRows rows,
                                                     uint32_t* out) {
  const int r = blockIdx.x, t = threadIdx.x;
  if (rows.nrows && rows.row0 + r >= *rows.nrows) return;  // padding: not a row of the step
  const uint8_t* hq = h.q + (size_t)r * h.q_ld;
  const uint8_t* hs = h.s + (size_t)r * h.s_ld;
  const uint8_t* fq = ref + (size_t)r * model::kInterTile;
  const uint8_t* fs = refs + (size_t)r * (model::kInterTile / 32);
  __shared__ float red[kW][kEditMaxK];
  float a[2] = {0.f, 0.f};  // sum (h - ref)^2, sum ref^2
  for (int j = t; j < model::kInterTile; j += kT) {
    const float x = edit_e4m3(hq[j]) * edit_ue8m0(hs[j >> 5]), y = edit_e4m3(fq[j]) * edit_ue8m0(fs[j >> 5]);
    a[0] += (x - y) * (x - y), a[1] += y * y;
  }
  cta_sums(a, 2, red);
  if (t != 0) return;
  const float d = a[1] > 0.f ? sqrtf(a[0] / a[1]) : (a[0] > 0.f ? 1.f : 0.f);
  uint32_t* o = out + (rows.step ? (size_t)(*rows.step % kEditSlots) * kEditHOut : 0);
  atomicAdd(o, 1u);
  if (!(d <= kEditHTol)) atomicAdd(o + 1, 1u);  // NaN counts as over
  atomicMax(o + 2, __float_as_uint(d == d ? d : 1e30f));
}

}  // namespace

void edit_check_h(const SharedH& h, const uint8_t* ref, const uint8_t* refs, int R, const EditRows& rows, uint32_t* out,
                  cudaStream_t st) {
  if (R <= 0) return;
  if (!h.q || !h.s || !ref || !refs || !out) die("edit_check_h: no activations");
  k_edit_check_h<<<R, kT, 0, st>>>(h, ref, refs, rows, out);
  CUDA_CHECK(cudaGetLastError());
}

void edit_rows_bf16(__nv_bfloat16* y, int ld, int R, const EditSite& site, const EditRows& rows, bool proj,
                    const uint8_t* xq, const uint8_t* xs, int kx, int x0, cudaStream_t st, bool pdl) {
  if (R <= 0 || !site.mask) return;
  if (xq && (kx <= 0 || kx % 32 || !xs || x0 < 0)) die("edit_rows_bf16: input slice %d +%d", x0, kx);
  launch_pdl(k_edit_rows_bf16, dim3(R), dim3(kT), 0, st, pdl, y, ld, site, rows, proj ? 1 : 0, xq, xs, kx, x0);
}

void edit_shared_h(float* y, int R, const SharedH& h, const EditSite& site, const EditRows& rows, cudaStream_t st,
                   bool pdl) {
  if (R <= 0 || !site.mask) return;
  if (!h.q || !h.s) die("edit_shared_h: no activations");
  launch_pdl(k_edit_shared_h, dim3(R), dim3(kT), 0, st, pdl, y, h, site, rows);
}

void edit_expect(const EditRows& rows, int32_t* exp, cudaStream_t st) {
  k_edit_expect<<<1, model::kMaxRows, 0, st>>>(rows, exp);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
