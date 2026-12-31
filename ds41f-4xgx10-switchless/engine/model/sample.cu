// The step's sampling fused with its collective (ops.h sample). One block per row: the producer half
// reduces this rank's logits of the row to a RowCand, the consumer half picks the token from the
// ranks' RowCands in rank order, so every rank picks the same one.
//
// v17 P0: Centered binary32 weights w_i = expf((l_i - M) * invT), outward-rounded single-exchange
// boundary certificate (verified exhaustively on sm_121a for eps=2^-20, eta=2^-126), exact 192-bit
// integer top-k / uniform-CDF arithmetic, and conditional full-vocab exact recovery via lgath so
// zero kSampApprox rows are ever published.
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "attn/launch.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"
#include "model/sample_exact.cuh"
#include "model/spec_batch.h"

namespace model::ops {
namespace {

constexpr int kThreads = 1024;
constexpr int kVec = kVocabPart / 4;  // float4 per row
static_assert(kVocabPart % 4 == 0, "vocab part");
static_assert(kMaxRows <= 64, "exact recovery mask fits in uint64_t");

struct RowCand {   // one rank's view of one row
  float m;         // max logit
  int32_t mi;      // its lowest id
  float z;         // sum of exp((l - m) / T') over the rank's logits (T' = T, or 1 when greedy)
  float gv;        // Gumbel winner: l / T + g
  int32_t gi;
  float gl;        // its logit
  float t;         // every logit left out of the candidates is <= t (-inf: none)
  int32_t n;       // candidates
  float v[kCand];  // their logits, descending (ties: ascending id)
  int32_t id[kCand];
  float dl;        // c1fast: the logit of row b + 1's draft when this rank holds its id (-inf: not here)
  float tlo;       // certified top-p: lower-bound pruned tail sum exp (scaled to M_lo)
  float thi;       // certified top-p: upper-bound pruned tail sum exp (scaled to M_lo)
  float tu;        // certified top-p: max pruned upper bound
};
static_assert(sizeof(RowCand) % 16 == 0, "RowCand");
struct CompactCand {  // compact per-row exchange when no row in the step needs candidates (!any_cand)
  float m;
  int32_t mi;
  float z;
  float gv;
  int32_t gi;
  float gl;
  float dl;
  int32_t pad_;
};
static_assert(sizeof(CompactCand) == 32, "CompactCand");
constexpr int kHdr = 16;  // rank 0's control word, padded
// a rank's contribution: the control word and a RowCand per block (RB = sample's max_rows: kLowRows or kMaxRows)
template <int RB>
constexpr uint32_t kBytes = kHdr + RB * sizeof(RowCand);
constexpr int kChunks = sizeof(RowCand) / 16;
constexpr int kCompactChunks = sizeof(CompactCand) / 16;

__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// Grammar masks: spin until the host has published the step's mask slot (MaskHdr::seq == StepIn::mask_seq). Only
// called when StepIn::any_masked is set; a step without constrained rows never comes here.
__device__ __forceinline__ uint32_t mask_wait(const GrammarMask& gm, const StepIn* in) {
  const uint32_t* flag = &gm.hdr[in->mask_slot % grammar::kMaskSlots].seq;
  const uint32_t want = in->mask_seq;
  uint32_t spins = 0;
  while (ld_acquire_sys_u32(flag) != want) {
    __nanosleep(100);
    ++spins;
  }
  return spins;
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float unit(uint64_t h) {
  return fminf(((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}
__device__ __forceinline__ float gumbel(uint64_t h) {
  const float x = fminf(((float)(h >> 32) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -logf(-log1pf(-x));
}

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// Block reductions (fixed order, the result in every thread).
__device__ void block_argmax(float& v, int& i, float* sv, int* si) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v, si[w] = i;
  __syncthreads();
  v = sv[0], i = si[0];
  for (int k = 1; k < nw; ++k)
    if (better(sv[k], si[k], v, i)) v = sv[k], i = si[k];
  __syncthreads();
}
__device__ float block_sum(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s += sv[k];
  __syncthreads();
  return s;
}
__device__ float block_max(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s = fmaxf(s, sv[k]);
  __syncthreads();
  return s;
}

// Candidate bins: a logit l falls in bin floor((m - l) * 4) when that is in [0, 256).
// Rejects nonfinite inputs and negative differences (e.g. +INFINITY -> INT_MIN).
__device__ __forceinline__ int bin_of(float m, float l) {
  if (!isfinite(m) || !isfinite(l)) return 256;
  const float d = (m - l) * 4.f;
  if (!(d >= 0.f && d < 256.f)) return 256;
  return (int)d;
}

// Outward-rounded partition-sum bounds [Z_min, Z_max] for verified sm_121a expf contract
// (eps = 2^-20, eta = 2^-126, K = 1 + 90*2^-23, beta = 2^-46, depth d).
__device__ __forceinline__ void partition_bounds(float Z_hat, int depth, float& Z_min, float& Z_max) {
  constexpr float kU = 0x1p-24f;
  constexpr float kK = 1.0f + 90.0f * 0x1p-23f;  // exact binary32
  constexpr float kBeta = 0x1p-46f;
  constexpr float kEta = 0x1p-126f;
  const float B = __fmul_ru((float)kVocab, kBeta);
  const float A = __fmul_ru((float)(8 * kVocab), kEta);
  const float du = __fmul_ru((float)depth, kU);
  const float gamma_d = __fdiv_ru(du, __fsub_rd(1.0f, du));
  const float one_plus_gd = __fadd_ru(1.0f, gamma_d);
  const float one_minus_gd = __fsub_rd(1.0f, gamma_d);
  const float lo_num = __fsub_rd(__fdiv_rd(__fsub_rd(Z_hat, A), one_plus_gd), B);
  const float hi_num = __fadd_ru(__fdiv_ru(__fadd_ru(Z_hat, A), one_minus_gd), B);
  Z_min = fmaxf(0.0f, __fdiv_rd(lo_num, kK));
  Z_max = fminf((float)kVocab, __fmul_ru(kK, hi_num));
}

// Single-authority step finalization: called by thread 0 of the last CTA in k_sample (fast path)
// OR by thread 0 of k_sample_exact_recover (after repairing flagged rows).
__device__ __forceinline__ void finalize_sample(const StepIn* in, uint32_t s_ctl, SampleOut* outs, int32_t* fb,
                                                SpecState* ss) {
  const int R = in->rows;
  SampleOut& o = outs[in->step % kOutSlots];
  o.ctl = s_ctl;
  int nt = 0;  // the most of any session's
  for (int i = 0; i < min(in->nsess, kMaxSess); ++i) nt = max(nt, min(max(in->samp[i].n_top, 0), kTopLogprobs));
  o.n_top = nt;
  const int spec = ss ? in->spec : kSpecOff;
  if (spec == kSpecOff) {
    o.rows = R;
    __threadfence_system();
    st_release_sys_u32(&o.seq, in->step + 1);
    return;
  }
  const volatile int32_t* vfb = fb;
  if (in->sbatch) {
    SpecVerdict v[kMaxSess];
    spec_batch_verdicts(*in, vfb, spec == kSpecVerify || spec == kSpecHostVerify, v);
    for (int k = 0; k < kMaxSess; ++k) {
      o.sess_row0[k] = v[k].row0, o.sess_step_rows[k] = v[k].step_rows, o.sess_rows[k] = v[k].rows;
      o.sess_pos0[k] = v[k].pos0;
      o.next_srows[k] = 0, o.next_spos0[k] = 0;
      if (!v[k].step_rows) continue;
      // Do not extend speculative acceptance past a numerically corrupt/uncertified row.
      int safe_rows = v[k].rows;
      for (int j = 0; j < v[k].rows; ++j) {
        if (o.row[v[k].row0 + j].flags & (kSampNumerical | kSampApprox)) {
          safe_rows = j + 1;
          break;
        }
      }
      o.sess_rows[k] = safe_rows;
      ss[k].count = safe_rows;
      ss[k].pos0 = v[k].pos0;
      const int32_t raw_b = in->force >= 0 ? in->force : vfb[v[k].row0 + safe_rows - 1];
      ss[k].bonus = (raw_b >= 0 && raw_b < kVocab) ? raw_b : 0;
    }
    o.rows = R;
    o.pos0 = in->pos[0];
    o.step_rows = R;
    return;
  }
  int n = R - 1;
  if (spec == kSpecVerify || spec == kSpecHostVerify) {
    n = 0;
    while (n < R - 1 && !(o.row[n].flags & (kSampNumerical | kSampApprox)) && vfb[n] == in->tokens[n + 1]) ++n;
  }
  o.rows = n + 1;
  o.pos0 = in->pos[0];
  o.step_rows = R;
  ss->count = n + 1;
  ss->pos0 = in->pos[0];
  const int32_t raw_b = in->force >= 0 ? in->force : vfb[n];
  ss->bonus = (raw_b >= 0 && raw_b < kVocab) ? raw_b : 0;
}

__device__ __forceinline__ void atomic_add_192(ExactSum192* dst, const ExactSum192& v) {
  uint64_t c1 = 0, c2 = 0;
  if (v.w[0]) {
    const uint64_t old0 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[0]), (unsigned long long)v.w[0]);
    if (old0 + v.w[0] < old0) c1 = 1ull;
  }
  if (v.w[1]) {
    const uint64_t old1 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[1]), (unsigned long long)v.w[1]);
    if (old1 + v.w[1] < old1) c2 += 1ull;
  }
  if (c1) {
    const uint64_t old1 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[1]), 1ull);
    if (old1 + 1ull < old1) c2 += 1ull;
  }
  const uint64_t hi = v.w[2] + c2;
  if (hi) atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[2]), (unsigned long long)hi);
}

__device__ __forceinline__ void atomic_add_f32_unit(ExactSum192* dst, float x) {
  if (!(x > 0.f)) return;
  const uint32_t bits = __float_as_uint(x);
  const uint32_t exp = (bits >> 23) & 0xffu;
  const uint32_t frac = bits & 0x7fffffu;
  if (exp == 0xffu) return;
  const uint64_t mant = (exp == 0) ? (uint64_t)frac : ((1ull << 23) | (uint64_t)frac);
  const int shift = (exp == 0) ? 0 : ((int)exp - 1);
  if (shift < 0 || shift >= 192) return;
  const int idx = shift >> 6;
  const int off = shift & 63;
  const uint64_t lo = mant << off;
  const uint64_t hi = (off == 0) ? 0ull : (mant >> (64 - off));
  const uint64_t old = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx]), (unsigned long long)lo);
  const uint64_t carry = (old + lo < old) ? 1ull : 0ull;
  if (idx + 1 < 3 && (hi | carry)) {
    uint64_t c1 = 0;
    if (hi) {
      const uint64_t old1 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx + 1]), (unsigned long long)hi);
      if (old1 + hi < old1) c1 += 1ull;
    }
    if (carry) {
      const uint64_t old2 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx + 1]), 1ull);
      if (old2 + 1ull < old2) c1 += 1ull;
    }
    if (idx + 2 < 3 && c1) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx + 2]), (unsigned long long)c1);
    }
  }
}

// RB rows (the step's at most RB): the instance of kLowRows is the kernel of before B4, launch and bytes alike,
// the one of kDecodeRows serves steps of 9..16 rows; both a block per row (G = RB). wide64: kMaxRows rows in G = 16
// blocks (a kernel that waits must have every block resident), block g taking rows g, g + 16, .. in turn, each row
// by the same arithmetic.
template <int RB>
constexpr int sample_grid() { return RB < 16 ? RB : 16; }
template <int RB>
__global__ void __launch_bounds__(kThreads) k_sample(comm::DevChannel ch, const float* logits, int vocab0,
                                                     const StepIn* in, const uint32_t* ctl, SampleOut* outs,
                                                     int32_t* fb, uint32_t* counter, SpecState* ss, float relax,
                                                     float lpmin, CertSample cert, ExactSample exact, GrammarMask gm) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ int hist[257];
  __shared__ int s_n, s_b;
  __shared__ float s_gl;
  __shared__ float cv[kCand];
  __shared__ int ci[kCand];
  constexpr int G = sample_grid<RB>(), PER = RB / G;
  __shared__ __align__(16) RowCand all[PER][kRanks];
  __shared__ float uv[kRanks * kCand];
  __shared__ int ui[kRanks * kCand];
  __shared__ uint32_t s_ctl;
  __shared__ uint32_t s_hbad;

  wait_prev();
  const int t = threadIdx.x;
  const int R = in->rows;
  // Grammar masks: the step's slot must be the host's published one before any row reads it (the host fills it
  // while the step's forward pass runs). A step with no constrained row (any_masked == 0) skips all of it.
  const bool mask_on = gm.hdr != nullptr && in->any_masked != 0;
  if (mask_on) {
    if (t == 0) {
      const uint32_t spins = mask_wait(gm, in);
      if (blockIdx.x == 0 && gm.stall) {
        gm.stall->steps += 1;
        if (spins) gm.stall->stalled += 1, gm.stall->spins += spins;
      }
    }
    __syncthreads();
  }
  const bool cert_on = cert.active != nullptr && (*cert.active != 0u);
  const bool exact_armed = exact.mask != nullptr && exact.has_hexact;
  // Reset exact recovery bitmap before the post_grid/wait_all/finish_grid full-grid barrier.
  if (blockIdx.x == 0 && t == 0 && exact.mask) *exact.mask = 0ull;
  // Check whether any active row needs candidate lists (same on all ranks).
  bool any_cand = false;
  for (int r = 0; r < R; ++r) {
    const StepSamp sp0 = in->samp[min(max(in->sess[r], 0), kMaxSess - 1)];
    const int tk0 = sp0.top_k > 0 ? (sp0.top_k & (kSampGumbel - 1)) : 0;
    const bool tr0 = (sp0.temperature > 0.f) && (tk0 > 0 || sp0.top_p < 1.f);
    if (tr0 || sp0.n_top > 0) {
      any_cand = true;
      break;
    }
  }
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if (blockIdx.x == 0 && t == 0) {
    const uint32_t c = ch.rank == 0 ? *reinterpret_cast<const volatile uint32_t*>(ctl) : 0u;
    // DSGB10_GRAMMAR_CHECK: this rank's hash of the step's masks rides the header's spare words (0 otherwise, as before)
    const uint64_t mh = mask_on ? gm.hdr[in->mask_slot % grammar::kMaskSlots].hash : 0ull;
    *reinterpret_cast<uint4*>(sb) = make_uint4(c, (uint32_t)mh, (uint32_t)(mh >> 32), 0);
  }
#define ROW_PARAMS                                                                                          \
  const StepSamp sp = in->samp[min(max(b < R ? in->sess[b] : 0, 0), kMaxSess - 1)]; /* row b's session's */ \
  const float T = sp.temperature;                                                                           \
  const bool greedy = !(T > 0.f);                                                                           \
  const float invT = greedy ? 1.f : 1.f / T;                                                                \
  const int raw_top_k = sp.top_k > 0 ? (sp.top_k & (kSampGumbel - 1)) : 0; /* couple: the bit is not a top-k */ \
  const int top_k = raw_top_k >= kVocab ? 0 : raw_top_k;                                                    \
  const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;                                \
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);                                              \
  const int n_top = min(max(sp.n_top, 0), kTopLogprobs);                                                    \
  const bool cand = trunc || n_top > 0;                                                                     \
  const int pos = in->pos[b];                                                                               \
  const bool cert_mode2 = cert_on && !greedy && trunc && gum && top_k == 0;                                 \
  /* grammar: the row's mask (nullptr: unconstrained), and this rank's slice of it */                       \
  const uint32_t* mrow = (mask_on && b < R) ? mask_row(gm, in, b) : nullptr;                                \
  const uint32_t* mw = mrow ? mrow + vocab0 / 32 : nullptr;                                                 \
  (void)n_top, (void)cand, (void)pos, (void)trunc, (void)gum, (void)top_k, (void)cert_mode2, (void)mw;
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  RowCand* mine = any_cand ? (reinterpret_cast<RowCand*>(sb + kHdr) + b) : nullptr;
  CompactCand* cmine = !any_cand ? (reinterpret_cast<CompactCand*>(sb + kHdr) + b) : nullptr;
  if (b < R) {
    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
    // the max and its lowest id; ids ascend within a thread (vector i covers ids 4i .. 4i + 3)
    float m = -INFINITY;
    int mi = INT_MAX;
    uint32_t bad_local = 0;
    uint32_t range_local = 0;
    for (int i = t; i < kVec; i += kThreads) {
      if (cert_on && cert.mask[i >> 2] == 0) continue;
      const float4 q = l4[i];
      const float e[4] = {q.x, q.y, q.z, q.w};
      const uint32_t nib = mask_nib(mw, i);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (!isfinite(e[c]))
          bad_local = 1u;
        else {
          if (fabsf(e[c]) > 1e15f) range_local = 1u;
          if (((nib >> c) & 1u) && e[c] > m) m = e[c], mi = vocab0 + 4 * i + c;
        }
      }
    }
    const bool row_bad = __syncthreads_or(bad_local) != 0;
    const bool range_unsafe = (__syncthreads_or(range_local) != 0) ||
                              (!greedy && (!isfinite(invT) || !(invT >= 1e-15f && invT <= 1e15f)));
    block_argmax(m, mi, sv, si);
    // candidates first so we know nc before deciding whether a full-vocab Gumbel pass is needed
    float tcut = -INFINITY;
    int nc = 0;
    if (cand && !row_bad) {
      for (int k = t; k < 257; k += kThreads) hist[k] = 0;
      if (t == 0) s_n = 0;
      __syncthreads();
      for (int i0 = 0; i0 < kVec; i0 += kThreads) {  // whole warps in step (__match_any_sync)
        const int i = i0 + t;
        const bool active_i = i < kVec && (!cert_on || cert.mask[i >> 2] != 0);
        const float4 q = active_i ? l4[i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float e[4] = {q.x, q.y, q.z, q.w};
        const uint32_t nib = active_i ? mask_nib(mw, i) : 0u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int k = (active_i && isfinite(e[c]) && ((nib >> c) & 1u)) ? bin_of(m, e[c]) : 256;
          // warp-aggregated: one atomic per distinct bin of the warp
          const unsigned peers = __match_any_sync(0xffffffffu, k);
          if (k < 256 && (t & 31) == __ffs(peers) - 1) atomicAdd(&hist[k], __popc(peers));
        }
      }
      __syncthreads();
      if (t == 0) {
        int cum = 0, last = -1;
        for (int k = 0; k < 256 && cum + hist[k] <= kCand; ++k) cum += hist[k], last = k;
        s_b = last;
      }
      __syncthreads();
      const int last = s_b;
      float ex = -INFINITY;
      for (int i = t; i < kVec; i += kThreads) {
        if (cert_on && cert.mask[i >> 2] == 0) continue;
        const float4 q = l4[i];
        const float e[4] = {q.x, q.y, q.z, q.w};
        const uint32_t nib = mask_nib(mw, i);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (!isfinite(e[c]) || !((nib >> c) & 1u)) continue;
          if (bin_of(m, e[c]) <= last) {
            const int k = atomicAdd(&s_n, 1);
            cv[k] = e[c];
            ci[k] = vocab0 + 4 * i + c;
          } else {
            ex = fmaxf(ex, e[c]);
          }
        }
      }
      tcut = block_max(ex, sv);  // its barriers also publish cv, ci, s_n
      if (range_unsafe) tcut = INFINITY;  // force escalation to h_exact (or h_fb in CERT) outside verified domain
      nc = s_n;
      if (t < nc) {  // sort by counting: rank = the candidates that come before
        const float v = cv[t];
        const int id = ci[t];
        int rk = 0;
        for (int k = 0; k < nc; ++k) rk += better(cv[k], ci[k], v, id);
        mine->v[rk] = v;
        mine->id[rk] = id;
      }
    } else if (cand && range_unsafe) {
      tcut = INFINITY;
    }
    // partition sum, Gumbel-max winner (ONLY when untruncated or degenerate nc == 0), and certified Mode 2 tail bounds
    float z = 1.f, gv = -INFINITY, gl = 0.f;
    float tlo = 0.f, thi = 0.f, tu = -INFINITY;
    int gi = INT_MAX;
    const bool need_gum = !greedy && !row_bad && (!trunc || (nc == 0 && !exact_armed));
    const bool need_z = !row_bad && (!greedy || n_top > 0 || relax > 0.f);
    if (need_z || need_gum || (cert_mode2 && !row_bad)) {
      z = 0.f;
      const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      const float4* c4 = cert_mode2 ? reinterpret_cast<const float4*>(cert.clog + (size_t)b * kVocabPart) : nullptr;
      const float* B_use = (cert.B4 && R <= cert.fp4_max_r) ? cert.B4 : cert.B;
      const float4* b4 = cert_mode2 ? reinterpret_cast<const float4*>(B_use) : nullptr;
      const float xn_b = cert_mode2 ? cert.xn[b] : 0.f;
      const float M_lo = cert_mode2 ? cert.gcand[b].v : 0.f;
      for (int i = t; i < kVec; i += kThreads) {
        const bool pruned = cert_on && cert.mask[i >> 2] == 0;
        const uint32_t nib = mask_nib(mw, i);
        if (!pruned) {
          const float4 q = l4[i];
          const float e[4] = {q.x, q.y, q.z, q.w};
          if (need_z) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (!((nib >> c) & 1u)) continue;
              z += expf((e[c] - m) * invT);
            }
          }
          if (need_gum) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (!((nib >> c) & 1u)) continue;
              const int id = vocab0 + 4 * i + c;
              const float g = e[c] * invT + gumbel(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
              if (better(g, id, gv, gi)) gv = g, gi = id, gl = e[c];
            }
          }
        } else if (cert_mode2) {
          const float4 cv4 = c4[i], bv4 = b4[i];
          const float cv_[4] = {cv4.x, cv4.y, cv4.z, cv4.w};
          const float bv_[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            if (!((nib >> c) & 1u)) continue;  // the pruned tail is the ALLOWED tokens of the pruned blocks
            const float err = xn_b * bv_[c] + 1e-3f;
            const float lo = cv_[c] - err;
            const float hi = cv_[c] + err;
            tlo += expf((lo - M_lo) * invT);
            thi += expf((hi - M_lo) * invT);
            tu = fmaxf(tu, hi);
          }
        }
      }
      if (need_z) z = block_sum(z, sv);
      if (need_gum) {
        const int my = gi;
        const float myl = gl;
        if (t == 0) s_gl = 0.f;
        block_argmax(gv, gi, sv, si);
        if (gi != INT_MAX && my == gi) s_gl = myl;
      }
      if (cert_mode2) {
        tlo = block_sum(tlo, sv);
        thi = block_sum(thi, sv);
        tu = block_max(tu, sv);
      }
    }
    __syncthreads();
    if (t == 0) {
      float dl = -INFINITY;
      if (relax > 0.f && greedy && ss && in->spec == kSpecVerify && !in->sbatch && b + 1 < R) {
        const int d = in->tokens[b + 1];
        // a draft the row's mask does not allow is never relax-accepted (dl stays -inf: rejected)
        if (d >= vocab0 && d < vocab0 + kVocabPart && mask_ok(mw, d - vocab0))
          dl = logits[(size_t)b * kVocabPart + (d - vocab0)];
      }
      const float z_pub = row_bad ? -1.f : z;
      // For untruncated Gumbel outside safe uncentered range, signal recovery via gv = -INFINITY, gi = INT_MAX.
      const bool gum_unsafe = need_gum && !trunc && (range_unsafe || !isfinite(gv) || gi < 0 || gi >= kVocab || fabsf(m) > 1e6f);
      const float gv_pub = gum_unsafe ? -INFINITY : gv;
      const int32_t gi_pub = gum_unsafe ? INT_MAX : gi;
      if (any_cand) {
        mine->dl = dl;
        mine->tlo = tlo, mine->thi = thi, mine->tu = tu;
        mine->m = m, mine->mi = mi, mine->z = z_pub;
        mine->gv = gv_pub, mine->gi = gi_pub, mine->gl = (need_gum && !gum_unsafe) ? s_gl : 0.f;
        mine->t = tcut, mine->n = nc;
      } else {
        cmine->m = m, cmine->mi = mi, cmine->z = z_pub;
        cmine->gv = gv_pub, cmine->gi = gi_pub, cmine->gl = (need_gum && !gum_unsafe) ? s_gl : 0.f;
        cmine->dl = dl, cmine->pad_ = row_bad ? 1 : 0;
      }
    }
  }
  if (PER > 1) __syncthreads();  // wide64: the block's shared memory serves the next row
  }
  const uint32_t post_bytes = kHdr + (uint32_t)R * (any_cand ? (uint32_t)sizeof(RowCand) : (uint32_t)sizeof(CompactCand));
  comm::post_grid(ch, s, post_bytes);
  comm::wait_all(ch, s);
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    if (b < R) {
      if (any_cand) {
        for (int k = t; k < kRanks * kChunks; k += kThreads) {
          const int r = k / kChunks, c = k % kChunks;
          reinterpret_cast<uint4*>(&all[j][r])[c] =
              comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(RowCand) + 16 * c);
        }
      } else if (t < kRanks * kCompactChunks) {
        const int r = t / kCompactChunks, c = t % kCompactChunks;
        const uint4 u = comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(CompactCand) + 16 * c);
        if (c == 0) {
          reinterpret_cast<uint4*>(&all[j][r])[0] = u;  // m, mi, z, gv
        } else {
          // u = {gi, gl, dl, pad_}
          all[j][r].gi = (int32_t)u.x;
          all[j][r].gl = __uint_as_float(u.y);
          all[j][r].dl = __uint_as_float(u.z);
          all[j][r].t = -INFINITY;
          all[j][r].n = 0;
          all[j][r].tlo = 0.f, all[j][r].thi = 0.f, all[j][r].tu = -INFINITY;
        }
      }
    }
  }
  if (t == 0) {
    const uint4 h0 = comm::ld_cv16(comm::src(ch, s, 0));
    s_ctl = h0.x;
    uint32_t hb = 0;  // the ranks' mask hashes (0 everywhere unless DSGB10_GRAMMAR_CHECK): any difference fails the step closed
    for (int r = 1; r < kRanks; ++r) {
      const uint4 hr = comm::ld_cv16(comm::src(ch, s, r));
      hb |= (hr.y != h0.y || hr.z != h0.z) ? 1u : 0u;
    }
    s_hbad = hb;
  }
  comm::finish_grid(ch, s);  // starts with a barrier: the copies above are done

  SampleOut& o = outs[in->step % kOutSlots];
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  const RowCand* all_ = all[j];
  if (b < R) {
    // the union of the candidates, sorted (thread k: candidate k)
    int nu = 0;
    float tx = -INFINITY;
    if (cand) {
      int off[kRanks + 1];
      off[0] = 0;
      for (int r = 0; r < kRanks; ++r) off[r + 1] = off[r] + all_[r].n, tx = fmaxf(tx, all_[r].t);
      nu = off[kRanks];
      if (t < nu) {
        int r = 0;
        while (t >= off[r + 1]) ++r;
        const float v = all_[r].v[t - off[r]];
        const int id = all_[r].id[t - off[r]];
        int rk = 0;
        for (int q = 0; q < kRanks; ++q)
          for (int k = 0; k < all_[q].n; ++k) rk += better(all_[q].v[k], all_[q].id[k], v, id);
        uv[rk] = v;
        ui[rk] = id;
      }
      __syncthreads();
    }
    if (t == 0) {
      float M = -INFINITY;
      int Mi = INT_MAX;
      for (int r = 0; r < kRanks; ++r)
        if (better(all_[r].m, all_[r].mi, M, Mi)) M = all_[r].m, Mi = all_[r].mi;
      float Z = 0.f;
      bool num_bad = !isfinite(M) || (!greedy && (!isfinite(invT) || !(invT > 0.f)));
      const bool masked = mrow != nullptr;
      if (s_hbad) num_bad = true;  // the ranks hold different masks for this step: no token of it is trusted
      if (gm.chk) {
        grammar::MaskCheck& ck = gm.chk[in->step % kOutSlots];
        atomicOr(reinterpret_cast<unsigned long long*>(masked ? &ck.applied : &ck.unapplied), 1ull << b);
        if (s_hbad) ck.hash_bad = 1u;
      }
      for (int r = 0; r < kRanks; ++r) {
        if (all_[r].z < 0.f || !isfinite(all_[r].z))
          num_bad = true;
        else if (all_[r].z > 0.f)
          Z += all_[r].z * expf((all_[r].m - M) * invT);
      }
      if (!isfinite(Z) || !(Z > 0.f)) num_bad = true;
      const float log_z_rel = num_bad ? 0.f : (Z < 2.f ? log1pf(fmaxf(0.f, Z - 1.f)) : logf(Z));
      int tok = Mi;
      float val = M, lp = -log_z_rel;
      uint32_t fl = num_bad ? kSampNumerical : 0u;
      if (masked && M == -INFINITY) fl |= kSampMaskEmpty;  // no allowed token on any rank: a grammar dead end
      bool row_need_exact = false;

      if (!greedy && (!trunc || nu == 0)) {
        if (trunc) {
          // Degenerate candidate overflow (nu == 0 on a truncated row)
          if (cert_mode2) {
            if (cert.fb_flag) atomicOr(cert.fb_flag, 1u);
          } else if (!num_bad && exact_armed) {
            row_need_exact = true;
          } else {
            fl |= kSampApprox;
          }
        }
        if (!row_need_exact) {
          float g = -INFINITY, gl = 0.f;
          int gi = INT_MAX;
          for (int r = 0; r < kRanks; ++r)
            if (better(all_[r].gv, all_[r].gi, g, gi)) g = all_[r].gv, gi = all_[r].gi, gl = all_[r].gl;
          // Untruncated Gumbel overflow / invalid winner: route to centered exact recovery if armed, else flag numerical.
          if (!isfinite(g) || gi < 0 || gi >= kVocab) {
            if (!num_bad && !cert_on && exact_armed) {
              row_need_exact = true;
            } else if (!num_bad && cert_on && cert.fb_flag) {
              atomicOr(cert.fb_flag, 1u);
            } else {
              num_bad = true;
              fl |= kSampNumerical;
            }
          } else {
            tok = gi, val = g, lp = (gl - M) * invT - log_z_rel;
          }
        }
      } else if (trunc) {
        // Temperature -> top-k -> top-p over the certified union.
        int exact_cnt = 0;
        while (exact_cnt < nu && uv[exact_cnt] > tx) ++exact_cnt;
        int K = nu;
        if (top_k > 0 && top_k < K) K = top_k;
        // grammar: when no rank left an allowed logit out of its candidates (tx == -inf, which only a masked row
        // can reach), the union IS the row's whole allowed set: a top-k or top-logprobs count past it is exact
        const bool all_in = masked && tx == -INFINITY;
        bool exact_ok = !num_bad && (top_k == 0 || top_k <= exact_cnt || all_in) && (n_top <= exact_cnt || all_in);
        int keep = K;
        bool crossed = (sp.top_p >= 1.f);

        if (cert_mode2) {
          // Outward-rounded single-exchange certificate for certified-head Mode 2 (top_k == 0, top_p < 1).
          const float M_lo = cert.gcand[b].v;
          float tlo_s = 0.f, thi_s = 0.f, T_u = -INFINITY;
          for (int r = 0; r < kRanks; ++r) {
            tlo_s += all_[r].tlo;
            thi_s += all_[r].thi;
            T_u = fmaxf(T_u, all_[r].tu);
          }
          const bool m_ok = exact_ok && isfinite(M_lo) && (M_lo <= M) && isfinite(tlo_s) && isfinite(thi_s);
          const float sc = m_ok ? expf((M_lo - M) * invT) : INFINITY;
          constexpr int kDepthCert = (kRanks == 8) ? 60 : 72;
          float z_kept_lo = 0.f, z_kept_hi = 0.f, tail_lo = 0.f, tail_hi = 0.f;
          float unused_hi = 0.f, unused_lo = 0.f;
          partition_bounds(Z, kDepthCert, z_kept_lo, z_kept_hi);
          partition_bounds(__fmul_rd(sc, tlo_s), kDepthCert, tail_lo, unused_hi);
          partition_bounds(__fmul_ru(sc, thi_s), kDepthCert, unused_lo, tail_hi);
          const float Z_min = fmaxf(1.0f, __fadd_rd(z_kept_lo, tail_lo));
          const float Z_max = fminf((float)kVocab, __fadd_ru(z_kept_hi, tail_hi));
          const float p_Zmin_lo = __fmul_rd(sp.top_p, Z_min);
          const float p_Zmax_hi = __fmul_ru(sp.top_p, Z_max);
          float L_cum = 0.f, U_cum = 0.f;
          int keep_found = -1;
          const bool tail_valid = (T_u == -INFINITY && tlo_s == 0.f && thi_s == 0.f) || isfinite(T_u);
          bool prefix_ok = m_ok && isfinite(Z_min) && isfinite(Z_max) && tail_valid && (tx < INFINITY);
          for (int i = 0; i < K && prefix_ok; ++i) {
            const float w_i = expf((uv[i] - M) * invT);
            const float U_prev = U_cum;
            L_cum = __fadd_rd(L_cum, w_i);
            U_cum = __fadd_ru(U_cum, w_i);
            if (L_cum >= p_Zmax_hi) {
              if (i == 0 || U_prev < p_Zmin_lo) keep_found = i + 1;
              else prefix_ok = false;
              break;
            }
          }
          const bool ok = prefix_ok && keep_found > 0 && keep_found <= exact_cnt && uv[keep_found - 1] > T_u;
          if (!ok) {
            if (cert.fb_flag) atomicOr(cert.fb_flag, 1u);
            exact_ok = false;
            crossed = false;
          } else {
            keep = keep_found;
            crossed = true;
          }
        } else if (top_k > 0) {
          // When top_k <= exact_cnt, uv[0..K-1] is the exact global top-K set; compute exact 192-bit nucleus.
          if (exact_ok && sp.top_p < 1.f) {
            ExactSum192 Zk;
            for (int i = 0; i < K; ++i) Zk.add_f32_unit(expf((uv[i] - M) * invT));
            ExactSum192 cum;
            crossed = false;
            for (int i = 0; i < K; ++i) {
              cum.add_f32_unit(expf((uv[i] - M) * invT));
              if (exact_ge(cum, sp.top_p, Zk)) {
                keep = i + 1;
                crossed = true;
                break;
              }
            }
          }
        } else if (sp.top_p < 1.f) {
          // Ordinary single-exchange outward-rounded boundary certificate (top_k == 0, top_p < 1).
          constexpr int kDepthOrd = (kRanks == 8) ? 59 : 71;
          float Z_min_raw = 0.f, Z_max = 0.f;
          partition_bounds(Z, kDepthOrd, Z_min_raw, Z_max);
          const float Z_min = fmaxf(1.0f, Z_min_raw);
          const float p_Zmin_lo = __fmul_rd(sp.top_p, Z_min);
          const float p_Zmax_hi = __fmul_ru(sp.top_p, Z_max);
          float L_cum = 0.f, U_cum = 0.f;
          int keep_found = -1;
          bool prefix_ok = exact_ok && isfinite(Z_min) && isfinite(Z_max) && (tx < INFINITY);
          for (int i = 0; i < K && prefix_ok; ++i) {
            const float w_i = expf((uv[i] - M) * invT);
            const float U_prev = U_cum;
            L_cum = __fadd_rd(L_cum, w_i);
            U_cum = __fadd_ru(U_cum, w_i);
            if (L_cum >= p_Zmax_hi) {
              if (i == 0 || U_prev < p_Zmin_lo) keep_found = i + 1;
              else prefix_ok = false;
              break;
            }
          }
          if (prefix_ok && keep_found > 0 && keep_found <= exact_cnt) {
            keep = keep_found;
            crossed = true;
          } else {
            exact_ok = false;
            crossed = false;
          }
        }

        if (!exact_ok || !crossed || keep > exact_cnt) {
          if (!cert_mode2 && !num_bad && exact_armed) {
            row_need_exact = true;
          } else if (!num_bad) {
            fl |= kSampApprox;
          }
        }
        if (!row_need_exact) {
          int pick = keep > 0 ? keep - 1 : 0;
          if (gum) {
            const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
            float bg = -INFINITY;
            int bid = INT_MAX;
            for (int i = 0; i < keep; ++i) {
              // Centered Gumbel score avoids large-offset cancellation (M=2^24) and underflow to -INF (T=1e-37).
              const float g = (uv[i] - M) * invT + gumbel(mix64(base + (uint64_t)ui[i] * 0xD1B54A32D192ED03ull));
              if (better(g, ui[i], bg, bid)) bg = g, bid = ui[i], pick = i;
            }
            if (!isfinite(bg) || bid < 0 || bid >= kVocab) {
              num_bad = true;
              fl |= kSampNumerical;
            }
          } else {
            // Exact 192-bit uniform CDF pick over the certified nucleus uv[0..keep-1].
            ExactSum192 Z_nuc;
            for (int i = 0; i < keep; ++i) Z_nuc.add_f32_unit(expf((uv[i] - M) * invT));
            const float u_rng = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos));
            ExactSum192 acc;
            for (int i = 0; i < keep; ++i) {
              acc.add_f32_unit(expf((uv[i] - M) * invT));
              if (exact_gt(acc, u_rng, Z_nuc)) {
                pick = i;
                break;
              }
            }
          }
          tok = ui[pick], val = uv[pick], lp = (uv[pick] - M) * invT - log_z_rel;
        }
      }

      // If top_logprobs overflowed the certified candidate prefix on a non-truncated row, recover exact top-n_top.
      if (!trunc && n_top > 0 && !num_bad) {
        int exact_cnt = 0;
        while (exact_cnt < nu && uv[exact_cnt] > tx) ++exact_cnt;
        if (n_top > exact_cnt && !(masked && tx == -INFINITY)) {
          if (exact_armed) row_need_exact = true;
          else fl |= kSampApprox;
        }
      }

      // c1fast (DSGB10_RELAX, lossy, greedy one-session verify steps only)
      if (relax > 0.f && greedy && tok == Mi) {
        float D = -INFINITY;
        for (int r = 0; r < kRanks; ++r) D = fmaxf(D, all_[r].dl);
        if (D > -INFINITY && M - D <= relax && (D - M) * invT - log_z_rel >= lpmin) {
          const int d = in->tokens[b + 1];
          if (d != tok) tok = d, val = D, lp = (D - M) * invT - log_z_rel;
        }
      }

      // Enforce valid in-bounds token ID for device feedback even on numerical failure (C3).
      if (num_bad || (!row_need_exact && (tok < 0 || tok >= kVocab))) {
        fl |= kSampNumerical;
        tok = 0;
        lp = 0.f;
      }
      o.row[b] = SampleRow{tok, lp, val, fl};
      fb[b] = tok;
      for (int i = 0; i < n_top; ++i) {
        o.top_id[b][i] = i < nu ? ui[i] : -1;
        o.top_lp[b][i] = i < nu ? ((uv[i] - M) * invT - log_z_rel) : -INFINITY;
      }
      if (row_need_exact) {
        atomicOr(reinterpret_cast<unsigned long long*>(exact.mask), 1ull << b);
      }
    }
  }
  if (PER > 1) __syncthreads();
  }
#undef ROW_PARAMS
  // the last block to finish publishes the step (or triggers h_fb / h_exact)
  __threadfence_system();
  __syncthreads();
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
    *counter = 0;
    __threadfence_system();
    if (cert.fb_flag) {
      const uint32_t raw_fb = atomicExch(cert.fb_flag, 0u);
      const uint32_t need_fb = cert_on ? raw_fb : 0u;
      if (cert.has_hfb) {
        const unsigned val = need_fb ? (cert.fb_switch ? (R <= kLowRows ? 1u : 2u) : 1u) : 0u;
        cudaGraphSetConditional(cert.h_fb, val);
      }
      if (need_fb) {
        if (exact.mask) *exact.mask = 0ull;
        if (exact.has_hexact) cudaGraphSetConditional(exact.h_exact, 0u);
        if (cert.stats) cert.stats[6] += 1u;
        return;
      }
    }
    if (exact_armed) {
      const uint64_t emask = *reinterpret_cast<volatile uint64_t*>(exact.mask);
      if (emask != 0ull) {
        if (exact.ctl_save) *exact.ctl_save = s_ctl;
        __threadfence();
        cudaGraphSetConditional(exact.h_exact, 1u);
        return;
      }
      cudaGraphSetConditional(exact.h_exact, 0u);
    }
    finalize_sample(in, s_ctl, outs, fb, ss);
  }
}

// Single-CTA full-vocab exact 192-bit recovery kernel (executes inside h_exact IF branch).
// Gathers ONLY flagged rows in ascending order into lgath[0..kVocab-1], resolves exact top-k / top-p /
// Gumbel / uniform-CDF / top-logprobs with 0 rounding ambiguity, clears exact.mask, and calls finalize_sample.
__global__ void __launch_bounds__(kThreads) k_sample_exact_recover(comm::DevChannel ch, const float* logits,
                                                                   float* lgath, const StepIn* in, SampleOut* outs,
                                                                   int32_t* fb, SpecState* ss, ExactSample exact,
                                                                   GrammarMask gm) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ ExactSum192 bmass[256];
  __shared__ uint32_t bcnt[256];
  __shared__ ExactSum192 s_z[32];
  __shared__ uint64_t s_mask;
  __shared__ uint64_t s_kbound, s_eff_bound, s_prefix, s_prev_key;
  __shared__ ExactSum192 s_acc, s_Zfull, s_Zk, s_Znuc;
  __shared__ uint32_t s_ctl;
  __shared__ int s_rem;

  const int t = threadIdx.x;
  if (t == 0) {
    s_mask = exact.mask ? *reinterpret_cast<volatile uint64_t*>(exact.mask) : 0ull;
    s_ctl = exact.ctl_save ? *reinterpret_cast<volatile uint32_t*>(exact.ctl_save) : 0u;
  }
  __syncthreads();
  const uint64_t mask = s_mask;
  if (mask == 0ull) return;

  const int R = in->rows;
  SampleOut& o = outs[in->step % kOutSlots];

  auto reduce_sum192 = [&](const ExactSum192& loc, ExactSum192& out_shared) {
    if (t < 32) s_z[t] = ExactSum192{};
    __syncthreads();
    atomic_add_192(&s_z[t & 31], loc);
    __syncthreads();
    if (t == 0) {
      ExactSum192 tot{};
      for (int k = 0; k < 32; ++k) tot.add(s_z[k]);
      out_shared = tot;
    }
    __syncthreads();
  };

  for (int b = 0; b < R; ++b) {
    if (!((mask >> b) & 1ull)) continue;

    // 1. All-gather row b's kVocabPart logits across all kRanks into contiguous lgath[0..kVocab-1].
    const uint64_t s = comm::next_seq(ch);
    uint4* sb4 = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    const uint4* l4 = reinterpret_cast<const uint4*>(logits + (size_t)b * kVocabPart);
    for (int i = t; i < kVec; i += kThreads) sb4[i] = l4[i];
    comm::post_grid(ch, s, (uint32_t)(kVocabPart * sizeof(float)));
    comm::wait_all(ch, s);
    for (int r = 0; r < kRanks; ++r) {
      const uint8_t* src_r = comm::src(ch, s, r);
      uint4* dst_r = reinterpret_cast<uint4*>(lgath + (size_t)r * kVocabPart);
      for (int i = t; i < kVec; i += kThreads) dst_r[i] = comm::ld_cv16(src_r + (size_t)i * 16);
    }
    comm::finish_grid(ch, s);
    __syncthreads();

    const StepSamp sp = in->samp[min(max(in->sess[b], 0), kMaxSess - 1)];
    const float T = sp.temperature;
    const bool greedy = !(T > 0.f);
    const float invT = greedy ? 1.f : 1.f / T;
    const int raw_top_k = sp.top_k > 0 ? (sp.top_k & (kSampGumbel - 1)) : 0;
    const int top_k = raw_top_k >= kVocab ? 0 : raw_top_k;
    const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;
    const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);
    const int n_top = min(max(sp.n_top, 0), kTopLogprobs);
    const int pos = in->pos[b];
    // grammar: the row's FULL mask (every rank holds all kMaskWords words); a token it does not allow takes no
    // part in anything below (mask_ok is true everywhere for an unconstrained row)
    const uint32_t* mw = mask_row(gm, in, b);
    if (t == 0 && gm.chk) {
      grammar::MaskCheck& ck = gm.chk[in->step % kOutSlots];
      atomicOr(reinterpret_cast<unsigned long long*>(mw ? &ck.applied : &ck.unapplied), 1ull << b);
    }

    // 2. Global argmax (M, Mi) and finiteness check over all kVocab logits.
    float M = -INFINITY;
    int Mi = INT_MAX;
    uint32_t bad_loc = 0;
    uint32_t ok_loc = 0;
    for (int i = t; i < kVocab; i += kThreads) {
      const float v = lgath[i];
      if (!isfinite(v))
        bad_loc = 1u;
      else if (mask_ok(mw, i)) {
        ++ok_loc;
        if (v > M) M = v, Mi = i;
      }
    }
    const bool row_bad = (__syncthreads_or(bad_loc) != 0) || (!greedy && (!isfinite(invT) || !(invT > 0.f)));
    block_argmax(M, Mi, sv, si);
    // the allowed tokens' count: a top-k at or past it keeps them all
    if (t < 32) si[t] = 0;
    __syncthreads();
    atomicAdd(&si[t & 31], (int)ok_loc);
    __syncthreads();
    int n_ok = 0;
    for (int k = 0; k < 32; ++k) n_ok += si[k];
    __syncthreads();
    const bool num_bad = row_bad || !isfinite(M);
    if (num_bad) {
      if (t == 0) {
        o.row[b] = SampleRow{0, 0.f, M, kSampNumerical | ((mw && !row_bad && M == -INFINITY) ? kSampMaskEmpty : 0u)};
        fb[b] = 0;
        for (int k = 0; k < n_top; ++k) o.top_id[b][k] = -1, o.top_lp[b][k] = -INFINITY;
      }
      __syncthreads();
      continue;
    }

    // 3. Exact 192-bit full-vocab partition sum Z_full.
    ExactSum192 z_loc{};
    for (int i = t; i < kVocab; i += kThreads)
      if (mask_ok(mw, i)) z_loc.add_f32_unit(expf((lgath[i] - M) * invT));
    reduce_sum192(z_loc, s_Zfull);
    const double Zd = s_Zfull.to_double();
    const float log_z_rel = (float)(Zd < 2.0 ? log1p(fmax(0.0, Zd - 1.0)) : log(Zd));

    // 4. Exact top-k / top-p truncation (or centered untruncated Gumbel) and winner selection.
    if (trunc) {
      __shared__ int s_fail;
      if (t == 0) {
        s_fail = 0;
        s_kbound = ~0ull;
        s_Zk = s_Zfull;
      }
      __syncthreads();
      if (top_k > 0 && top_k < n_ok) {
        if (t == 0) s_prefix = 0ull, s_rem = top_k;
        __syncthreads();
        for (int pass = 7; pass >= 0; --pass) {
          const int shift = pass * 8;
          const uint64_t pmask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
          const uint64_t pref = s_prefix;
          if (t < 256) bcnt[t] = 0u;
          __syncthreads();
          for (int i = t; i < kVocab; i += kThreads) {
            const uint64_t key = make_desc_key(lgath[i], (uint32_t)i);
            if (mask_ok(mw, i) && (key & pmask) == pref) atomicAdd(&bcnt[(key >> shift) & 0xffu], 1u);
          }
          __syncthreads();
          if (t == 0) {
            int rem = s_rem, chosen = -1;
            for (int bin = 0; bin < 256; ++bin) {
              if (rem <= (int)bcnt[bin]) {
                chosen = bin;
                break;
              }
              rem -= (int)bcnt[bin];
            }
            if (chosen < 0) s_fail = 1, chosen = 0;
            s_rem = rem;
            s_prefix = pref | ((uint64_t)chosen << shift);
          }
          __syncthreads();
        }
        if (t == 0) s_kbound = s_prefix;
        __syncthreads();
        if (sp.top_p < 1.f) {
          ExactSum192 zk_loc{};
          const uint64_t kb = s_kbound;
          for (int i = t; i < kVocab; i += kThreads) {
            if (mask_ok(mw, i) && make_desc_key(lgath[i], (uint32_t)i) <= kb)
              zk_loc.add_f32_unit(expf((lgath[i] - M) * invT));
          }
          reduce_sum192(zk_loc, s_Zk);
        }
      }

      if (t == 0) s_eff_bound = s_kbound;
      __syncthreads();
      if (sp.top_p < 1.f) {
        if (!(sp.top_p > 0.f)) {
          if (t == 0) s_eff_bound = make_desc_key(M, (uint32_t)Mi);
          __syncthreads();
        } else {
          if (t == 0) s_prefix = 0ull, s_acc = ExactSum192{};
          __syncthreads();
          const uint64_t kb = s_kbound;
          for (int pass = 7; pass >= 0; --pass) {
            const int shift = pass * 8;
            const uint64_t pmask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
            const uint64_t pref = s_prefix;
            if (t < 256) bmass[t] = ExactSum192{}, bcnt[t] = 0u;
            __syncthreads();
            for (int i = t; i < kVocab; i += kThreads) {
              const uint64_t key = make_desc_key(lgath[i], (uint32_t)i);
              if (mask_ok(mw, i) && key <= kb && (key & pmask) == pref) {
                const int bin = (int)((key >> shift) & 0xffu);
                atomicAdd(&bcnt[bin], 1u);
                atomic_add_f32_unit(&bmass[bin], expf((lgath[i] - M) * invT));
              }
            }
            __syncthreads();
            if (t == 0) {
              ExactSum192 acc = s_acc;
              int chosen = -1;
              for (int bin = 0; bin < 256; ++bin) {
                if (bcnt[bin] == 0u) continue;
                ExactSum192 cand = acc;
                cand.add(bmass[bin]);
                if (exact_ge(cand, sp.top_p, s_Zk)) {
                  chosen = bin;
                  break;
                }
                acc = cand;
              }
              if (chosen < 0) s_fail = 1, chosen = 0;
              s_acc = acc;
              s_prefix = pref | ((uint64_t)chosen << shift);
            }
            __syncthreads();
          }
          if (t == 0) s_eff_bound = s_prefix;
          __syncthreads();
        }
      }

      const uint64_t eb = s_eff_bound;
      int tok = -1;
      if (gum) {
        const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
        float bg = -INFINITY;
        int bid = INT_MAX;
        for (int i = t; i < kVocab; i += kThreads) {
          if (mask_ok(mw, i) && make_desc_key(lgath[i], (uint32_t)i) <= eb) {
            const float g = (lgath[i] - M) * invT + gumbel(mix64(base + (uint64_t)i * 0xD1B54A32D192ED03ull));
            if (better(g, i, bg, bid)) bg = g, bid = i;
          }
        }
        block_argmax(bg, bid, sv, si);
        if (isfinite(bg) && bid >= 0 && bid < kVocab) tok = bid;
        else if (t == 0) s_fail = 1;
        __syncthreads();
      } else {
        ExactSum192 zn_loc{};
        for (int i = t; i < kVocab; i += kThreads) {
          if (mask_ok(mw, i) && make_desc_key(lgath[i], (uint32_t)i) <= eb)
            zn_loc.add_f32_unit(expf((lgath[i] - M) * invT));
        }
        reduce_sum192(zn_loc, s_Znuc);
        const float u_rng = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos));
        if (t == 0) {
          s_prefix = 0ull, s_acc = ExactSum192{};
          if (!s_Znuc.nonzero()) s_fail = 1;
        }
        __syncthreads();
        for (int pass = 7; pass >= 0; --pass) {
          const int shift = pass * 8;
          const uint64_t pmask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
          const uint64_t pref = s_prefix;
          if (t < 256) bmass[t] = ExactSum192{}, bcnt[t] = 0u;
          __syncthreads();
          for (int i = t; i < kVocab; i += kThreads) {
            const uint64_t key = make_desc_key(lgath[i], (uint32_t)i);
            if (mask_ok(mw, i) && key <= eb && (key & pmask) == pref) {
              const int bin = (int)((key >> shift) & 0xffu);
              atomicAdd(&bcnt[bin], 1u);
              atomic_add_f32_unit(&bmass[bin], expf((lgath[i] - M) * invT));
            }
          }
          __syncthreads();
          if (t == 0) {
            ExactSum192 acc = s_acc;
            int chosen = -1;
            for (int bin = 0; bin < 256; ++bin) {
              if (bcnt[bin] == 0u) continue;
              ExactSum192 cand = acc;
              cand.add(bmass[bin]);
              if (exact_gt(cand, u_rng, s_Znuc)) {
                chosen = bin;
                break;
              }
              acc = cand;
            }
            if (chosen < 0) s_fail = 1, chosen = 0;
            s_acc = acc;
            s_prefix = pref | ((uint64_t)chosen << shift);
          }
          __syncthreads();
        }
        tok = (int)(s_prefix & 0xffffffffull);
      }
      if (t == 0) {
        if (s_fail || tok < 0 || tok >= kVocab) {
          o.row[b] = SampleRow{0, 0.f, M, kSampNumerical};
          fb[b] = 0;
        } else {
          const float vtok = lgath[tok];
          const float lp = (vtok - M) * invT - log_z_rel;
          o.row[b] = SampleRow{tok, lp, vtok, 0u};
          fb[b] = tok;
        }
      }
      __syncthreads();
    } else if (!greedy) {
      // Untruncated Gumbel recovery (triggered when uncentered Gumbel overflowed or n_top overflowed):
      // compute centered full-vocab Gumbel winner safely and refresh logprob consistently with log_z_rel.
      const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      float bg = -INFINITY;
      int bid = INT_MAX;
      for (int i = t; i < kVocab; i += kThreads) {
        if (!mask_ok(mw, i)) continue;
        const float g = (lgath[i] - M) * invT + gumbel(mix64(base + (uint64_t)i * 0xD1B54A32D192ED03ull));
        if (better(g, i, bg, bid)) bg = g, bid = i;
      }
      block_argmax(bg, bid, sv, si);
      if (t == 0) {
        if (!isfinite(bg) || bid < 0 || bid >= kVocab) {
          o.row[b] = SampleRow{0, 0.f, M, kSampNumerical};
          fb[b] = 0;
        } else {
          const float lp = (lgath[bid] - M) * invT - log_z_rel;
          o.row[b] = SampleRow{bid, lp, bg, 0u};
          fb[b] = bid;
        }
      }
      __syncthreads();
    } else if (t == 0) {
      // Greedy row flagged solely for top_logprobs overflow: preserve winner, recompute consistent logprob (M1).
      const int ptok = o.row[b].token;
      if (ptok < 0 || ptok >= kVocab) {
        o.row[b] = SampleRow{0, 0.f, M, kSampNumerical};
        fb[b] = 0;
      } else {
        o.row[b].logprob = (lgath[ptok] - M) * invT - log_z_rel;
        o.row[b].flags &= ~kSampApprox;
      }
    }

    // 5. Exact top-n_top logprobs if requested.
    if (n_top > 0) {
      if (t == 0) s_prev_key = 0ull;
      __syncthreads();
      for (int k = 0; k < n_top; ++k) {
        const bool has_prev = (k > 0);
        const uint64_t prev_k = s_prev_key;
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int i = t; i < kVocab; i += kThreads) {
          const float v = lgath[i];
          const uint64_t key = make_desc_key(v, (uint32_t)i);
          if (!mask_ok(mw, i) || (has_prev && key <= prev_k)) continue;
          if (better(v, i, bv, bi)) bv = v, bi = i;
        }
        block_argmax(bv, bi, sv, si);
        if (t == 0) {
          // a masked row may allow fewer tokens than n_top: the list ends there (-1, -inf), as the fast path's
          const bool none = bi == INT_MAX;
          o.top_id[b][k] = none ? -1 : bi;
          o.top_lp[b][k] = none ? -INFINITY : (bv - M) * invT - log_z_rel;
          if (!none) s_prev_key = make_desc_key(bv, (uint32_t)bi);
        }
        __syncthreads();
      }
    }
  }

  __threadfence_system();
  __syncthreads();
  if (t == 0) {
    if (exact.mask) *exact.mask = 0ull;
    if (exact.stats) exact.stats[0] += 1ull;
    finalize_sample(in, s_ctl, outs, fb, ss);
  }
}

}  // namespace

void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint32_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, GrammarMask gm, SpecState* ss,
            int max_rows, CertSample cert, ExactSample exact) {
  static const float lpmin = [] {
    const char* e = getenv("DSGB10_RELAX_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : -INFINITY;
  }();
  static const float relax = [] {
    const char* e = getenv("DSGB10_RELAX");
    float v = e ? (float)atof(e) : 0.f;
    if (!(v > 0.f) && lpmin > -INFINITY) v = INFINITY;
    if (v > 0.f)
      fprintf(stderr, "sample: DSGB10_RELAX=%g DSGB10_RELAX_P lp>=%g: greedy one-session drafts accepted near the max (lossy)\n",
              v, lpmin);
    return v;
  }();
  if (kBytes<kMaxRows> > ch.cap) die("sample: %u bytes exceed the channel's %u", kBytes<kMaxRows>, ch.cap);
  if (max_rows == kLowRows)
    attn::launch(k_sample<kLowRows>, dim3(kLowRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs, fb,
                 counter, ss, relax, lpmin, cert, exact, gm);
  else if (max_rows == kDecodeRows)
    attn::launch(k_sample<kDecodeRows>, dim3(kDecodeRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs,
                 fb, counter, ss, relax, lpmin, cert, exact, gm);
  else if (max_rows == kMaxRows)
    attn::launch(k_sample<kMaxRows>, dim3(sample_grid<kMaxRows>()), dim3(kThreads), 0, s, true, ch, logits, vocab0, in,
                 ctl, outs, fb, counter, ss, relax, lpmin, cert, exact, gm);
  else
    die("sample: max_rows %d (%d, %d or %d)", max_rows, kLowRows, kDecodeRows, kMaxRows);
}

void sample_exact_recover(const comm::DevChannel& ch, const float* logits, float* lgath, const StepIn* in,
                          SampleOut* outs, int32_t* fb, SpecState* ss, ExactSample exact, cudaStream_t s,
                          GrammarMask gm) {
  if ((size_t)kVocabPart * sizeof(float) > ch.cap)
    die("sample_exact_recover: %zu bytes exceed the channel's %u", (size_t)kVocabPart * sizeof(float), ch.cap);
  k_sample_exact_recover<<<1, kThreads, 0, s>>>(ch, logits, lgath, in, outs, fb, ss, exact, gm);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model::ops
