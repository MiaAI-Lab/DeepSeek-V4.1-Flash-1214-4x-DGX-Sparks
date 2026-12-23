// The CPU reference of sampling under a grammar mask and of the certified head under a mask
// (docs/structured-output.md, "Sampling under a mask" and "The certified head under a mask"). Plain C++, any
// vocabulary size: the tests fuzz it (tests/sampler_ref_tests.cpp), the mock engine samples with it, and the
// hardware harness compares the device's kernels with it (model/tests/mask_tests.cu).
//
// The contract, in order: logits -> temperature -> MASK -> top-k -> top-p over the allowed tokens -> the draw.
// A token the mask does not allow is in no maximum, no partition sum, no candidate set and no draw. The draw is the
// unmasked sampler's: greedy argmax (ties to the lowest id); Gumbel-max with noise hashed from (seed, position,
// token id); or, off the Gumbel path, one uniform from (seed, position) through the exact CDF. The arithmetic follows
// model/sample.cu: weights expf((l - M) / T) centred on the allowed maximum M, sums exact (ExactSum192), an
// untruncated Gumbel row scored uncentred (l / T + g) as the fast path does, a truncated one centred.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "model/sample_exact.cuh"

namespace grammar::ref {

using model::ops::ExactSum192;

inline uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
inline float unit(uint64_t h) { return std::fmin(((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f); }
inline float gumbel(uint64_t h) {
  const float x = std::fmin(((float)(h >> 32) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -std::log(-std::log1p(-x));
}
inline uint64_t noise_base(uint64_t seed, int pos) { return mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull); }
inline float noise(uint64_t base, int id) { return gumbel(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)); }
inline bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
inline bool allowed(const uint32_t* mask, int id) { return !mask || ((mask[id >> 5] >> (id & 31)) & 1u); }

struct Samp {
  float temperature = 0;  // 0: greedy
  float top_p = 1;        // 1: off
  int top_k = 0;          // 0: off
  bool gum = false;       // truncated rows on the Gumbel path (ops::kSampGumbel)
  uint64_t seed = 0;
  int pos = 0;
};
struct Result {
  int token = -1;       // -1: the mask allows no token (a dead end: never sampled, the request ends)
  int kept = 0;         // tokens in the draw after the mask, top-k and top-p
  float logprob = 0;    // of the token under the masked, renormalised distribution (before top-k / top-p)
  // how close the draw was to another outcome, relative: tiny values mean a different libm or FMA contraction may
  // legitimately choose otherwise (the hardware harness reports such cases apart; greedy rows are always exact)
  double margin = 1e30;
};

// The masked sampler over one row's full logits [V]. mask: V / 32 words (bit t & 31 of word t >> 5), nullptr: none.
inline Result sample(const float* l, int V, const uint32_t* mask, const Samp& sp) {
  Result r;
  float M = -INFINITY;
  int Mi = -1;
  for (int i = 0; i < V; ++i)
    if (allowed(mask, i) && l[i] > M) M = l[i], Mi = i;
  if (Mi < 0) return r;
  const bool greedy = !(sp.temperature > 0.f);
  const float invT = greedy ? 1.f : 1.f / sp.temperature;
  const int top_k = sp.top_k >= V ? 0 : sp.top_k;
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);
  double Z = 0;
  for (int i = 0; i < V; ++i)
    if (allowed(mask, i)) Z += std::exp((double)((l[i] - M) * invT));
  auto lp = [&](int id) { return (float)((double)((l[id] - M) * invT) - std::log(Z)); };
  const uint64_t base = noise_base(sp.seed, sp.pos);
  if (greedy) {
    float second = -INFINITY;
    for (int i = 0; i < V; ++i)
      if (allowed(mask, i) && i != Mi) second = std::max(second, l[i]);
    r.token = Mi, r.kept = 1, r.logprob = lp(Mi), r.margin = 1e30;  // exact: comparisons only
    (void)second;
    return r;
  }
  if (!trunc) {  // Gumbel-max over every allowed token, uncentred
    float g1 = -INFINITY, g2 = -INFINITY;
    int i1 = -1;
    for (int i = 0; i < V; ++i) {
      if (!allowed(mask, i)) continue;
      const float g = l[i] * invT + noise(base, i);
      ++r.kept;
      if (i1 < 0 || better(g, i, g1, i1)) g2 = g1, g1 = g, i1 = i;
      else g2 = std::max(g2, g);
    }
    r.token = i1, r.logprob = lp(i1);
    r.margin = g2 == -INFINITY ? 1e30 : (double)(g1 - g2) / std::max(1.0, (double)std::fabs(g1));
    return r;
  }
  // temperature -> (mask) -> top-k -> top-p: the allowed tokens by descending logit, ties by ascending id
  std::vector<int> ord;
  for (int i = 0; i < V; ++i)
    if (allowed(mask, i)) ord.push_back(i);
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return better(l[a], a, l[b], b); });
  size_t K = ord.size();
  if (top_k > 0 && (size_t)top_k < K) K = top_k;
  size_t keep = K;
  auto w = [&](int id) { return std::exp((l[id] - M) * invT); };  // binary32 expf, as the device's
  if (sp.top_p < 1.f) {
    if (!(sp.top_p > 0.f)) {
      keep = 1;
    } else {
      ExactSum192 Zk, cum;
      for (size_t i = 0; i < K; ++i) Zk.add_f32_unit(w(ord[i]));
      for (size_t i = 0; i < K; ++i) {
        cum.add_f32_unit(w(ord[i]));
        if (model::ops::exact_ge(cum, sp.top_p, Zk)) {
          keep = i + 1;
          // how far the boundary is from moving by one token
          const double c = cum.to_double(), z = Zk.to_double() * sp.top_p;
          r.margin = std::min(r.margin, std::fabs(c - z) / z);
          if (i > 0) r.margin = std::min(r.margin, std::fabs(c - (double)w(ord[i]) - z) / z);
          break;
        }
      }
    }
  }
  r.kept = (int)keep;
  if (sp.gum) {
    float g1 = -INFINITY, g2 = -INFINITY;
    int i1 = -1;
    for (size_t i = 0; i < keep; ++i) {
      const int id = ord[i];
      const float g = (l[id] - M) * invT + noise(base, id);
      if (i1 < 0 || better(g, id, g1, i1)) g2 = g1, g1 = g, i1 = id;
      else g2 = std::max(g2, g);
    }
    r.token = i1;
    if (g2 > -INFINITY) r.margin = std::min(r.margin, (double)(g1 - g2) / std::max(1.0, (double)std::fabs(g1)));
  } else {
    ExactSum192 Zn, acc;
    for (size_t i = 0; i < keep; ++i) Zn.add_f32_unit(w(ord[i]));
    const float u = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)sp.pos));
    r.token = ord[keep - 1];
    for (size_t i = 0; i < keep; ++i) {
      acc.add_f32_unit(w(ord[i]));
      if (model::ops::exact_gt(acc, u, Zn)) {
        r.token = ord[i];
        const double a = acc.to_double(), z = Zn.to_double() * u;
        r.margin = std::min(r.margin, std::fabs(a - z) / std::max(z, 1e-300));
        break;
      }
    }
  }
  r.logprob = lp(r.token);
  return r;
}

// ---- the certified head under a mask (model.cu k_cert_lo / k_cert_mask, sample.cu's certified paths) ------------
// The head's exact logits l [V] are known only inside the blocks the certificate keeps; outside them only a coarse
// logit c [V] with |c - l| <= err [V]. V is `ranks` slices of `blocks` blocks of kBlock tokens.
constexpr int kBlock = 16;
struct Cert {
  std::vector<uint8_t> keep;  // per block: 1 = a contender, computed exactly
  float thresh = 0;
  bool all = false;           // the threshold was not finite: every block computed
};
// The rows' modes, as cert_row_ok / k_cert_mask: 0 greedy, 1 untruncated Gumbel-max, 2 top-p on the Gumbel path.
inline int cert_mode(const Samp& sp) {
  if (!(sp.temperature > 0.f)) return 0;
  if (sp.top_k > 0) return -1;
  if (sp.top_p >= 1.f) return 1;
  return sp.gum ? 2 : -1;
}
// The selection: the threshold is the best LOWER bound over the allowed tokens (minus the kernels' slack), and a
// block is a contender only through an allowed token whose UPPER bound reaches it. mask_aware = false is the
// selection of before (over the whole vocabulary), kept for the tests' negative control.
inline Cert cert_select(const float* c, const float* err, int V, const uint32_t* mask, const Samp& sp, bool mask_aware = true,
                        float delta_scale = 10.5f) {
  const int mode = cert_mode(sp);
  const float invT = mode == 0 ? 1.f : 1.f / sp.temperature;
  const uint64_t base = noise_base(sp.seed, sp.pos);
  const uint32_t* mk = mask_aware ? mask : nullptr;
  Cert out;
  out.keep.assign(V / kBlock, 0);
  float T = -INFINITY;
  for (int i = 0; i < V; ++i) {
    if (!allowed(mk, i)) continue;
    const float lo = mode == 1 ? (c[i] - err[i]) * invT + noise(base, i) : c[i] - err[i];
    T = std::max(T, lo);
  }
  const float slack = mode == 1 ? (1e-3f * invT + 1e-4f) : 1e-3f;
  T -= slack;
  out.all = !(std::fabs(T) < INFINITY);
  const float thresh = mode == 2 ? T - std::max(7.5f, delta_scale * sp.temperature) : T;
  out.thresh = T;
  for (int i = 0; i < V; ++i) {
    bool hit = out.all;
    if (!hit && allowed(mk, i)) {
      if (mode == 1) hit = !((c[i] + err[i]) * invT + noise(base, i) + slack < T);
      else hit = !(c[i] + err[i] + 1e-3f < thresh);
    }
    if (hit) out.keep[i / kBlock] = 1;
  }
  return out;
}
// The certified step's token: the masked sampler over the contender blocks' exact logits; for top-p (mode 2) with
// the pruned ALLOWED tokens' mass bounded from their coarse logits, and -2 when the certificate does not hold (the
// engine then takes the exact fallback: the masked sampler over everything). -1: no allowed token.
inline int cert_sample(const float* l, const float* c, const float* err, int V, const uint32_t* mask, const Samp& sp,
                       const Cert& ct, bool mask_aware = true) {
  const int mode = cert_mode(sp);
  const uint32_t* mk = mask_aware ? mask : nullptr;  // the selection's view; the SAMPLER always applies the mask
  (void)mk;
  auto in = [&](int i) { return allowed(mask, i) && ct.keep[i / kBlock]; };
  float M = -INFINITY;
  int Mi = -1;
  for (int i = 0; i < V; ++i)
    if (in(i) && l[i] > M) M = l[i], Mi = i;
  if (Mi < 0) return -1;
  if (mode == 0) return Mi;
  const float invT = 1.f / sp.temperature;
  const uint64_t base = noise_base(sp.seed, sp.pos);
  if (mode == 1) {
    float g1 = -INFINITY;
    int i1 = -1;
    for (int i = 0; i < V; ++i) {
      if (!in(i)) continue;
      const float g = l[i] * invT + noise(base, i);
      if (i1 < 0 || better(g, i, g1, i1)) g1 = g, i1 = i;
    }
    return i1;
  }
  // mode 2: the nucleus over the kept tokens with the pruned allowed tail's mass in [tlo, thi] (scaled to M)
  std::vector<int> ord;
  double tlo = 0, thi = 0;
  float Tu = -INFINITY;
  for (int i = 0; i < V; ++i) {
    if (!allowed(mask, i)) continue;
    if (ct.keep[i / kBlock]) {
      ord.push_back(i);
    } else {
      const float e = err[i] + 1e-3f;
      tlo += std::exp((double)((c[i] - e - M) * invT)), thi += std::exp((double)((c[i] + e - M) * invT));
      Tu = std::max(Tu, c[i] + e);
    }
  }
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return better(l[a], a, l[b], b); });
  double zk = 0;
  for (int id : ord) zk += (double)std::exp((l[id] - M) * invT);
  const double eps = 1e-5;  // the kernels' outward rounding, generously
  const double zmin = (zk + tlo) * (1 - eps), zmax = (zk + thi) * (1 + eps);
  double cum = 0;
  int keep = -1;
  for (size_t i = 0; i < ord.size(); ++i) {
    const double prev = cum;
    cum += (double)std::exp((l[ord[i]] - M) * invT);
    if (cum * (1 - eps) >= sp.top_p * zmax) {
      if (i == 0 || prev * (1 + eps) < sp.top_p * zmin) keep = (int)i + 1;
      break;
    }
  }
  if (keep < 1 || !(l[ord[keep - 1]] > Tu)) return -2;  // not certified: the exact fallback
  float g1 = -INFINITY;
  int i1 = -1;
  for (int i = 0; i < keep; ++i) {
    const int id = ord[i];
    const float g = (l[id] - M) * invT + noise(base, id);
    if (i1 < 0 || better(g, id, g1, i1)) g1 = g, i1 = id;
  }
  return i1;
}

}  // namespace grammar::ref
