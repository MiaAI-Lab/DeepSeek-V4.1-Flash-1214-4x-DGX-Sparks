// The reference sampler's own checks, and the fuzz of the certified head's claim (docs/structured-output.md): for the same logits,
// mask and seed, the certified head under the mask picks the token of exact sampling under the mask.
//   sampler_ref_tests [cases = 1000000] [threads = hardware]
// Per case: random exact logits, a coarse copy within random per-token error bounds, a random mask (singleton, sparse
// (<= 16 allowed), dense, all ones, and ADVERSARIAL: the allowed tokens only in blocks the certificate of before the
// mask, over the whole vocabulary, prunes), a random mode (greedy, Gumbel-max, top-p on the Gumbel path).
// Negative control: the same cases through the mask-blind selection must go wrong on adversarial masks, or the test
// has no teeth.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "grammar/ref_sampler.h"

using namespace grammar::ref;

static int g_fail = 0;
#define CHECK(c)                                                 \
  do {                                                           \
    if (!(c)) ++g_fail, std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
  } while (0)

static void basics() {
  const int V = 256;
  std::vector<float> l(V);
  std::mt19937_64 rng(1);
  std::normal_distribution<float> nd(0, 3);
  for (float& x : l) x = nd(rng);
  std::vector<uint32_t> none(V / 32, 0), all(V / 32, ~0u), one(V / 32, 0), two(V / 32, 0);
  Samp g;
  // no allowed token: a dead end, never a token
  CHECK(sample(l.data(), V, none.data(), g).token == -1);
  // an all-ones mask is no mask, in every mode
  for (int mode = 0; mode < 5; ++mode) {
    Samp s;
    s.seed = 42, s.pos = 7;
    if (mode >= 1) s.temperature = 0.8f;
    if (mode == 2) s.top_p = 0.9f, s.gum = true;
    if (mode == 3) s.top_k = 5;
    if (mode == 4) s.top_p = 0.7f, s.top_k = 40;
    CHECK(sample(l.data(), V, all.data(), s).token == sample(l.data(), V, nullptr, s).token);
    // a singleton mask forces its token, whatever the mode and the seed
    one.assign(V / 32, 0), one[100 >> 5] = 1u << (100 & 31);
    for (int k = 0; k < 20; ++k) {
      s.seed = k, s.pos = k * 3;
      const Result r = sample(l.data(), V, one.data(), s);
      CHECK(r.token == 100 && r.kept == 1 && std::fabs(r.logprob) < 1e-6f);  // renormalised: probability 1
    }
  }
  // greedy under a mask: the best ALLOWED token, ties to the lowest id
  int best = 0;
  for (int i = 1; i < V; ++i)
    if (l[i] > l[best]) best = i;
  std::vector<uint32_t> m = all;
  m[best >> 5] &= ~(1u << (best & 31));
  const int second = sample(l.data(), V, m.data(), g).token;
  CHECK(second != best && second >= 0);
  for (int i = 0; i < V; ++i) CHECK(i == best || l[i] <= l[second]);
  l[3] = l[9] = 50.f;
  CHECK(sample(l.data(), V, nullptr, g).token == 3);
  m = all, m[0] &= ~(1u << 3);
  CHECK(sample(l.data(), V, m.data(), g).token == 9);
  // mask BEFORE truncation: top-k = 1 over a mask that excludes the global best gives the best allowed token, where
  // truncating first would leave nothing
  Samp k1;
  k1.temperature = 1.f, k1.top_k = 1, k1.seed = 5;
  CHECK(sample(l.data(), V, m.data(), k1).token == 9);
  // top-p over the allowed distribution: two allowed tokens of equal logit, p = 0.6 keeps both; of very unequal, one
  two[0] = (1u << 20) | (1u << 21);
  l[20] = 1.f, l[21] = 1.f;
  Samp p6;
  p6.temperature = 1.f, p6.top_p = 0.6f, p6.gum = true;
  CHECK(sample(l.data(), V, two.data(), p6).kept == 2);
  l[21] = -20.f;
  CHECK(sample(l.data(), V, two.data(), p6).kept == 1 && sample(l.data(), V, two.data(), p6).token == 20);
  // the draw is the unmasked sampler's: restricted to allowed tokens the Gumbel winner is the allowed token with the
  // best perturbed score, so when the unmasked winner is allowed the masked draw is the same token
  Samp gs;
  gs.temperature = 1.f;
  int same = 0, tried = 0;
  for (int k = 0; k < 500; ++k) {
    gs.seed = 1000 + k, gs.pos = k;
    const int u = sample(l.data(), V, nullptr, gs).token;
    std::vector<uint32_t> mm(V / 32);
    for (uint32_t& w : mm) w = (uint32_t)rng();
    if (!allowed(mm.data(), u)) continue;
    ++tried, same += sample(l.data(), V, mm.data(), gs).token == u;
  }
  CHECK(tried > 100 && same == tried);
  // the masked Gumbel draw has the masked distribution's law: frequencies over seeds against softmax over the allowed
  std::vector<uint32_t> few(V / 32, 0);
  const int ids[4] = {10, 77, 130, 200};
  const float lg[4] = {0.f, 1.f, -1.f, 0.5f};
  double z = 0, p[4];
  for (int i = 0; i < 4; ++i) few[ids[i] >> 5] |= 1u << (ids[i] & 31), l[ids[i]] = lg[i], z += std::exp(lg[i]);
  for (int i = 0; i < 4; ++i) p[i] = std::exp(lg[i]) / z;
  for (int mode = 0; mode < 2; ++mode) {
    int cnt[4] = {};
    const int N = 200000;
    Samp s;
    s.temperature = 1.f, s.top_k = mode ? 100 : 0;  // mode 1: the uniform-CDF path (top-k past the allowed set keeps it all)
    for (int k = 0; k < N; ++k) {
      s.seed = 7777 + k, s.pos = k & 1023;
      const int t = sample(l.data(), V, few.data(), s).token;
      for (int i = 0; i < 4; ++i) cnt[i] += t == ids[i];
    }
    for (int i = 0; i < 4; ++i) CHECK(std::fabs(cnt[i] / (double)N - p[i]) < 0.006);
    CHECK(cnt[0] + cnt[1] + cnt[2] + cnt[3] == N);
  }
}

struct Tally {
  std::atomic<uint64_t> cases{0}, certified{0}, fallback{0}, mismatch{0}, dead{0}, blind_mismatch{0}, adversarial{0}, pruned_blocks{0}, blocks{0};
};

static void fuzz(uint64_t seed, uint64_t n, Tally& t) {
  constexpr int kRanks = 4, kBlocks = 16, V = kRanks * kBlocks * kBlock;  // 1024 tokens: 64 blocks of 16
  std::mt19937_64 rng(seed);
  std::vector<float> l(V), c(V), err(V);
  std::vector<uint32_t> mask(V / 32);
  for (uint64_t it = 0; it < n; ++it) {
    std::normal_distribution<float> nd(0, 1.f + (float)(rng() % 600) / 100.f);
    const float xn = 0.2f + (float)(rng() % 300) / 100.f;
    for (int i = 0; i < V; ++i) {
      l[i] = nd(rng);
      err[i] = xn * (0.02f + (float)(rng() % 1000) / 2000.f);  // the bound ||x|| B[v]
      const float u = (float)((double)(rng() >> 11) * (1.0 / 9007199254740992.0)) * 2 - 1;
      c[i] = l[i] + u * err[i] * 0.999f;                        // the coarse logit, within the bound
    }
    if (rng() % 16 == 0) {  // a few clear leaders, and exact ties
      const int a = rng() % V, b = rng() % V;
      l[a] += 12, c[a] += 12, l[b] = l[a], c[b] = l[b];  // (b's coarse logit within b's own bound)
    }
    Samp sp;
    sp.seed = rng(), sp.pos = (int)(rng() % 100000);
    const int mode = (int)(rng() % 3);
    if (mode >= 1) sp.temperature = 0.2f + (float)(rng() % 180) / 100.f;
    if (mode == 2) sp.top_p = 0.5f + (float)(rng() % 49) / 100.f, sp.gum = true;
    // the mask
    const int kind = (int)(rng() % 5);
    const uint32_t* mk = mask.data();
    std::fill(mask.begin(), mask.end(), 0u);
    auto set = [&](int i) { mask[i >> 5] |= 1u << (i & 31); };
    if (kind == 0) {
      set((int)(rng() % V));
    } else if (kind == 1) {
      for (int k = 1 + (int)(rng() % 16); k > 0; --k) set((int)(rng() % V));
    } else if (kind == 2) {
      for (uint32_t& w : mask) w = (uint32_t)rng() | (uint32_t)rng();
    } else if (kind == 3) {
      mk = nullptr;
    } else {
      // adversarial: allowed tokens only where the mask-blind certificate prunes
      const Cert blind = cert_select(c.data(), err.data(), V, nullptr, sp, false);
      int any = 0;
      for (int k = 0; k < 64 && any < 12; ++k) {
        const int i = (int)(rng() % V);
        if (!blind.keep[i / kBlock]) set(i), ++any;
      }
      if (!any) set((int)(rng() % V));
      else ++t.adversarial;
    }
    ++t.cases;
    const int exact = sample(l.data(), V, mk, sp).token;
    if (exact < 0) {
      ++t.dead;
      continue;
    }
    const Cert ct = cert_select(c.data(), err.data(), V, mk, sp);
    for (uint8_t k : ct.keep) t.pruned_blocks += !k;
    t.blocks += ct.keep.size();
    const int got = cert_sample(l.data(), c.data(), err.data(), V, mk, sp, ct);
    if (got == -2) ++t.fallback;  // the exact fallback: the masked sampler over everything, which is `exact`
    else if (got == exact) ++t.certified;
    else if (++t.mismatch <= 5)
      std::printf("MISMATCH seed %llu case %llu: mode %d mask kind %d: certified %d, exact %d\n", (unsigned long long)seed,
                  (unsigned long long)it, mode, kind, got, exact);
    // the negative control: the selection of before the mask
    if (kind == 4) {
      const Cert blind = cert_select(c.data(), err.data(), V, mk, sp, false);
      const int b = cert_sample(l.data(), c.data(), err.data(), V, mk, sp, blind, false);
      if (b != -2 && b != exact) ++t.blind_mismatch;
    }
  }
}

int main(int argc, char** argv) {
  basics();
  std::printf("reference sampler basics: %s\n", g_fail ? "FAILED" : "ok");
  const uint64_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000000ull;
  const unsigned th = argc > 2 ? (unsigned)std::atoi(argv[2]) : std::max(1u, std::thread::hardware_concurrency());
  Tally t;
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < th; ++i) pool.emplace_back(fuzz, 0x5EED0000ull + i, n / th + (i < n % th ? 1 : 0), std::ref(t));
  for (auto& p : pool) p.join();
  std::printf("masked certification vs masked exact: %llu cases (%llu adversarial, %llu dead-end masks): %llu certified equal, "
              "%llu exact fallbacks, %llu MISMATCHES; %.1f%% of blocks pruned\n",
              (unsigned long long)t.cases, (unsigned long long)t.adversarial, (unsigned long long)t.dead,
              (unsigned long long)t.certified, (unsigned long long)t.fallback, (unsigned long long)t.mismatch,
              t.blocks ? 100.0 * t.pruned_blocks / t.blocks : 0.0);
  std::printf("negative control (mask-blind selection on the adversarial masks): %llu wrong tokens (must be > 0)\n",
              (unsigned long long)t.blind_mismatch);
  if (t.mismatch) ++g_fail;
  if (n >= 10000 && !t.blind_mismatch) ++g_fail, std::printf("FAIL: the negative control found nothing\n");
  if (n >= 10000 && t.certified < t.cases / 2) ++g_fail, std::printf("FAIL: the certificate rarely held: the fuzz tests little\n");
  std::printf("%s\n", g_fail ? "FAILED" : "PASSED");
  return g_fail ? 1 : 0;
}
