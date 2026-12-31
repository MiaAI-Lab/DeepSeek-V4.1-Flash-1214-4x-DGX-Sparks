// HARDWARE test (the four-node ring): the device's sampler under grammar masks against the CPU reference
// (grammar/ref_sampler.h; docs/structured-output.md, docs/structured-output-hardware-test.md step 3).
//   engine/comm/run4.sh build/model/mask_tests [--cases 400] [--seed 1]
// Every rank builds the same logits and masks from the seed, uploads its slice of the logits, publishes the masks in
// a mask ring as the engine's host does, and runs model::ops::sample over the ring, in the sampler's own graph (the exact
// recovery under its if node, as Model::ensure_sample_graph). Per step of 8 rows:
//   - masks: none (-1), all ones, singleton, sparse (<= 16 allowed), dense; one step in eight has no constrained row
//     and any_masked = 0 (the unconstrained path), and its tokens must be those of a build without masks: the
//     reference's with no mask;
//   - modes: greedy, temperature (Gumbel-max), top-k, top-p, top-k + top-p, top-p on the Gumbel path, by row;
//   - checks: every row's token is the reference's (rows whose reference margin is below 1e-5 are counted apart: a
//     different libm may choose otherwise there; greedy and singleton rows are always exact), no row is flagged, a
//     masked row's token is allowed, top logprobs hold only allowed tokens, an all-zero mask is flagged
//     kSampMaskEmpty and never a token; and with DSGB10_GRAMMAR_CHECK semantics, MaskCheck says the rows masked are
//     the rows published.
// Every rank must print the same summary; rank 0's exit code is the result.
// NOT run in the development container (no GPU): written against the code as read, compiled for sm_121a only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "comm/collectives.h"
#include "comm/ring.h"
#include "common/check.h"
#include "grammar/ref_sampler.h"
#include "model/ops.h"

using namespace model;
namespace ref = grammar::ref;

namespace {
template <class T>
T* dalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return static_cast<T*>(p);
}
template <class T>
T* halloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
  std::memset(p, 0, n * sizeof(T));
  return static_cast<T*>(p);
}
}  // namespace

int main(int argc, char** argv) {
  comm::Options o;
  int cases = 400;
  uint64_t seed = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&] {
      if (i + 1 >= argc) die("%s needs a value", a.c_str());
      return std::string(argv[++i]);
    };
    if (a == "--rank") o.rank = std::atoi(val().c_str());
    else if (a == "--fleet") o.fleet = val();
    else if (a == "--cases") cases = std::atoi(val().c_str());
    else if (a == "--seed") seed = std::strtoull(val().c_str(), nullptr, 10);
    else die("unknown: %s", a.c_str());
  }
  comm::Ring ring(o);
  const int rank = ring.rank();
  const comm::DevChannel ch = ring.dev();
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  constexpr int R = 8;
  float* logits = dalloc<float>((size_t)R * kVocabPart);
  float* lgath = dalloc<float>(kVocab);
  model::ops::StepIn* in_h = halloc<model::ops::StepIn>(model::ops::kInSlots);
  model::ops::StepIn* in_d = dalloc<model::ops::StepIn>(1);
  uint32_t* in_ctr = dalloc<uint32_t>(1);
  int32_t* fb = dalloc<int32_t>(kMaxRows);
  model::ops::SampleOut* out_h = halloc<model::ops::SampleOut>(model::ops::kOutSlots);
  uint32_t* ctl_h = halloc<uint32_t>(1);
  uint32_t* samp_ctr = dalloc<uint32_t>(1);
  uint64_t* exact_mask = dalloc<uint64_t>(1);
  uint32_t* exact_ctl = dalloc<uint32_t>(1);
  uint64_t* exact_stats = dalloc<uint64_t>(1);
  model::ops::GrammarMask gm;
  grammar::MaskHdr* hdr = halloc<grammar::MaskHdr>(grammar::kMaskSlots);
  uint32_t* bits = halloc<uint32_t>((size_t)grammar::kMaskSlots * kMaxRows * grammar::kMaskWords);
  grammar::MaskCheck* chk = halloc<grammar::MaskCheck>(model::ops::kOutSlots);
  model::ops::MaskStall* stall = halloc<model::ops::MaskStall>(1);
  gm.hdr = hdr, gm.bits = bits, gm.chk = chk, gm.stall = stall;
  // the sampler's graph, as Model::ensure_sample_graph
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h_exact{};
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_exact, g, 0, cudaGraphCondAssignDefault));
  const model::ops::ExactSample ex{exact_mask, exact_ctl, exact_stats, h_exact, true};
  const auto mode = cudaStreamCaptureModeThreadLocal;
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  model::ops::step_in(in_h, in_ctr, fb, in_d, st);
  model::ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, gm, nullptr, model::ops::kLowRows, {}, ex);
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> sdeps(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphNodeParams ep{};
  ep.type = cudaGraphNodeTypeConditional;
  ep.conditional.handle = h_exact;
  ep.conditional.type = cudaGraphCondTypeIf;
  ep.conditional.size = 1;
  cudaGraphNode_t enode;
  CUDA_CHECK(cudaGraphAddNode(&enode, g, sdeps.data(), nullptr, sdeps.size(), &ep));
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, ep.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
  model::ops::sample_exact_recover(ch, logits, lgath, in_d, out_h, fb, nullptr, ex, st, gm);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t exec;
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, cudaGraphInstantiateFlagUseNodePriority));

  std::mt19937_64 rng(seed);
  std::vector<float> full((size_t)R * kVocab), mine((size_t)R * kVocabPart);
  long rows = 0, equal = 0, ambiguous = 0, wrong = 0, flagged = 0, disallowed = 0, top_bad = 0, empty_ok = 0, empty_bad = 0, check_bad = 0;
  uint64_t digest = 0;
  for (int n = 0; n < cases; ++n) {
    ring.barrier();
    const int slot = n % grammar::kMaskSlots;
    std::normal_distribution<float> nd0(0.f, 1.f + (float)(rng() % 500) / 100.f);
    for (float& x : full) x = nd0(rng);
    for (int r = 0; r < R; ++r)
      std::memcpy(&mine[(size_t)r * kVocabPart], &full[(size_t)r * kVocab + (size_t)rank * kVocabPart], (size_t)kVocabPart * 4);
    CUDA_CHECK(cudaMemcpy(logits, mine.data(), mine.size() * 4, cudaMemcpyHostToDevice));
    model::ops::StepIn& in = in_h[n % model::ops::kInSlots];
    std::memset(&in, 0, sizeof in);
    in.rows = R, in.nsess = R, in.step = (uint32_t)n, in.force = -1;
    const bool any = n % 8 != 7;
    in.mask_slot = (uint32_t)slot, in.mask_seq = (uint32_t)n + 1, in.any_masked = any ? 1 : 0;
    grammar::MaskHdr& h = hdr[slot];
    uint32_t* sb = bits + (size_t)slot * kMaxRows * grammar::kMaskWords;
    std::memset(&chk[slot], 0, sizeof(grammar::MaskCheck));
    ref::Samp sp[R];
    int kinds[R];
    for (int r = 0; r < kMaxRows; ++r) h.row[r] = -1, in.sess[r] = std::min(r, R - 1), in.pos[r] = 1000 + n * 8 + std::min(r, R - 1);
    for (int r = 0; r < R; ++r) {
      model::ops::StepSamp& s = in.samp[r];
      const int m = (int)(rng() % 6);
      s.seed = rng(), s.temperature = m == 0 ? 0.f : 0.3f + (float)(rng() % 150) / 100.f, s.top_p = 1.f, s.top_k = 0;
      s.n_top = (r == 3) ? 5 : 0;
      if (m == 2) s.top_k = 1 + (int)(rng() % 50);
      if (m == 3) s.top_p = 0.5f + (float)(rng() % 49) / 100.f;
      if (m == 4) s.top_k = 1 + (int)(rng() % 50), s.top_p = 0.5f + (float)(rng() % 49) / 100.f;
      if (m == 5) s.top_p = 0.5f + (float)(rng() % 49) / 100.f, s.top_k = model::ops::kSampGumbel;
      sp[r].temperature = s.temperature, sp[r].top_p = s.top_p, sp[r].top_k = s.top_k & (model::ops::kSampGumbel - 1);
      sp[r].gum = (s.top_k & model::ops::kSampGumbel) != 0, sp[r].seed = s.seed, sp[r].pos = in.pos[r];
      uint32_t* w = sb + (size_t)r * grammar::kMaskWords;
      const int kind = any ? (int)(rng() % 6) : 0;  // 0 none, 1 all ones, 2 singleton, 3 sparse, 4 dense, 5 empty (rarely)
      kinds[r] = kind == 5 && rng() % 4 ? 3 : kind;
      std::memset(w, 0, (size_t)grammar::kMaskWords * 4);
      auto set = [&](int t) { w[t >> 5] |= 1u << (t & 31); };
      if (kinds[r] == 1) std::memset(w, 0xff, (size_t)grammar::kMaskWords * 4);
      if (kinds[r] == 2) set((int)(rng() % kVocab));
      if (kinds[r] == 3)
        for (int k = 1 + (int)(rng() % 16); k > 0; --k) set((int)(rng() % kVocab));
      if (kinds[r] == 4)
        for (int i = 0; i < grammar::kMaskWords; ++i) w[i] = (uint32_t)rng();
      if (kinds[r]) h.row[r] = (int16_t)r;
    }
    h.rows = R, h.hash = grammar::mask_hash(h, R, sb);
    // launch first, publish after: the sampler waits for the masks as it does in a step
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    __atomic_store_n(&h.seq, (uint32_t)n + 1, __ATOMIC_RELEASE);
    const model::ops::SampleOut& out = out_h[n % model::ops::kOutSlots];
    while (__atomic_load_n(&out.seq, __ATOMIC_ACQUIRE) != (uint32_t)n + 1) {
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    uint64_t want = 0;
    for (int r = 0; r < R; ++r) {
      const uint32_t* w = kinds[r] ? sb + (size_t)r * grammar::kMaskWords : nullptr;
      const ref::Result rr = ref::sample(&full[(size_t)r * kVocab], kVocab, w, sp[r]);
      const model::ops::SampleRow& got = out.row[r];
      if (kinds[r]) want |= 1ull << r;
      ++rows;
      digest = (digest ^ (uint64_t)(uint32_t)got.token ^ ((uint64_t)got.flags << 32)) * 0x100000001b3ull;
      if (rr.token < 0) {  // an empty mask: flagged as such, never a token
        ((got.flags & model::ops::kSampMaskEmpty) && (got.flags & model::ops::kSampNumerical)) ? ++empty_ok : ++empty_bad;
        continue;
      }
      if (got.flags) ++flagged;
      if (w && !ref::allowed(w, got.token)) ++disallowed;
      if (got.token == rr.token) ++equal;
      else if (rr.margin < 1e-5) ++ambiguous;
      else if (++wrong <= 10 && rank == 0)
        std::printf("WRONG case %d row %d (mask kind %d, T %.2f top_k %d top_p %.2f gum %d): device %d (flags %x), reference %d (margin %.3g)\n",
                    n, r, kinds[r], sp[r].temperature, sp[r].top_k, sp[r].top_p, (int)sp[r].gum, got.token, got.flags, rr.token, rr.margin);
      if (in.samp[r].n_top > 0)
        for (int k = 0; k < in.samp[r].n_top; ++k)
          if (out.top_id[r][k] >= 0 && w && !ref::allowed(w, out.top_id[r][k])) ++top_bad;
    }
    const grammar::MaskCheck c = chk[slot];
    if ((c.applied & 0xff) != (any ? want : 0) || (c.unapplied & want) || c.hash_bad || c.seq_bad) ++check_bad;
  }
  uint64_t all[comm::kRanks];
  ring.allgather_host(&digest, all, sizeof digest);
  bool same = true;
  for (int r = 1; r < comm::kRanks; ++r) same &= all[r] == all[0];
  const bool ok = !wrong && !flagged && !disallowed && !top_bad && !empty_bad && !check_bad && same;
  std::printf("rank %d: mask_tests: %ld rows: %ld equal to the reference, %ld ambiguous (margin < 1e-5), %ld WRONG; %ld flagged, "
              "%ld disallowed tokens, %ld disallowed top logprobs, empty masks %ld flagged / %ld not, %ld mask-check mismatches; "
              "ranks %s; sampler waited on %llu of %llu steps: %s\n",
              rank, rows, equal, ambiguous, wrong, flagged, disallowed, top_bad, empty_ok, empty_bad, check_bad,
              same ? "agree" : "DISAGREE", (unsigned long long)stall->stalled, (unsigned long long)stall->steps, ok ? "PASSED" : "FAILED");
  return ok ? 0 : 1;
}
