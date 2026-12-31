#include "server/gram.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/check.h"
#include "server/cmd.h"

namespace srv {

namespace {
std::unique_ptr<grammar::Hub> g_hub;
bool env_on(const char* k, bool def) {
  const char* v = std::getenv(k);
  return v && *v ? std::atoi(v) != 0 : def;
}
double ms_now() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

grammar::Hub* gram_hub() { return g_hub.get(); }
void gram_init(std::unique_ptr<grammar::Engine> e, int threads) {
  g_hub = std::make_unique<grammar::Hub>(std::move(e), threads);
}

std::vector<uint8_t> gram_payload(const grammar::Spec& s, bool thinking, const std::vector<int32_t>& stops) {
  const std::vector<uint8_t> w = grammar::encode_spec(s);
  std::vector<uint8_t> p(8 + stops.size() * 4 + w.size());
  const uint32_t th = thinking ? 1 : 0, ns = (uint32_t)stops.size();
  std::memcpy(p.data(), &th, 4), std::memcpy(p.data() + 4, &ns, 4);
  if (ns) std::memcpy(p.data() + 8, stops.data(), ns * 4);
  std::memcpy(p.data() + 8 + ns * 4, w.data(), w.size());
  return p;
}

void gram_apply(int32_t id, const uint8_t* p, size_t n) {
  if (!g_hub) die("grammar: a grammar command on a rank without grammar support");
  if (n == 0) {
    g_hub->drop(id);
    return;
  }
  uint32_t th, ns;
  if (n < 8) die("grammar: payload of %zu bytes", n);
  std::memcpy(&th, p, 4), std::memcpy(&ns, p + 4, 4);
  if (ns > (uint32_t)kMaxStop || n < 8 + (size_t)ns * 4) die("grammar: payload with %u stop ids", ns);
  std::vector<int32_t> stops(ns);
  if (ns) std::memcpy(stops.data(), p + 8, ns * 4);
  grammar::Spec s;
  std::string err;
  if (!grammar::parse_spec(p + 8 + ns * 4, n - 8 - ns * 4, &s, &err)) die("grammar: %s", err.c_str());
  g_hub->add(id, std::move(s), th != 0, std::move(stops));
}

void gram_fill(model::Model& m, uint64_t step, const GramRun* runs, int nruns, int R) {
  uint32_t* bits = nullptr;
  grammar::MaskHdr* h = m.mask_begin(step, &bits);
  const double t0 = ms_now();
  int masked = 0;
  if (g_hub && nruns > 0) {
    // every constrained run walks its own matcher into its own rows of the slot: in parallel across sessions
    std::vector<int> idx;
    for (int k = 0; k < nruns; ++k)
      if (runs[k].id > 0 && runs[k].rows > 0) idx.push_back(k);
    std::vector<int> got(idx.size(), 0);
    g_hub->parallel((int)idx.size(), [&](int i) {
      const GramRun& r = runs[idx[i]];
      if (r.row0 < 0 || r.row0 + r.rows > model::kMaxRows) die("grammar: a run of rows %d..%d", r.row0, r.row0 + r.rows);
      grammar::State* st = g_hub->get(r.id);
      if (!st) return;  // unknown or uncompiled: its rows stay unconstrained, and its tokens fail gram_commit
      int8_t kind[model::kMaxRows + 1];
      got[i] = st->walk(r.tok ? r.tok + 1 : nullptr, r.rows - 1, bits + (size_t)r.row0 * grammar::kMaskWords, kind);
      for (int j = 0; j < r.rows; ++j)
        if (kind[j] == grammar::kRowMasked) h->row[r.row0 + j] = (int16_t)(r.row0 + j);
      if (kind[0] == grammar::kRowDead && st->phase() == grammar::kActive) {
        g_hub->count(&grammar::Stats::dead_ends);
        if (m.rank() == 0)
          std::fprintf(stderr, "ERROR: grammar: request grammar %d reached a dead end after %u tokens (no token allowed)\n",
                       r.id, st->committed());
      }
    });
    for (int g : got) masked += g;
  }
  m.mask_publish(step, R);
  if (g_hub && nruns > 0) g_hub->count_fill(ms_now() - t0, masked);
}

bool gram_commit(int32_t id, int32_t t) {
  if (id <= 0) return true;
  std::string err;
  grammar::State* st = g_hub ? g_hub->get(id, &err) : nullptr;
  if (!st) {
    std::fprintf(stderr, "ERROR: grammar: no matcher for grammar %d (%s)\n", id, err.c_str());
    return false;
  }
  if (st->commit(t)) return true;
  g_hub->count(&grammar::Stats::faults);
  std::fprintf(stderr, "ERROR: grammar: grammar %d: %s (after %u tokens); the request ends with a grammar error\n", id,
               st->fault().c_str(), st->committed() - 1);
  return false;
}

bool gram_sync(int32_t id, uint32_t n, int32_t last) {
  if (id <= 0) return true;
  std::string err;
  grammar::State* st = g_hub ? g_hub->get(id, &err) : nullptr;
  if (!st) {
    std::fprintf(stderr, "ERROR: grammar: no matcher for grammar %d (%s)\n", id, err.c_str());
    return false;
  }
  if (st->phase() == grammar::kFaulted) return false;
  if (st->committed() == n) return true;
  if (st->committed() + 1 == n && last >= 0) return gram_commit(id, last);
  std::fprintf(stderr, "ERROR: grammar: grammar %d has %u tokens committed, the command says %u\n", id, st->committed(), n);
  st->fail("the command does not go on where the matcher stands");
  return false;
}

int gram_forced(int32_t id, int32_t* out, int n) {
  // 0: off; 1 (default): the tokens the grammar forces one by one (singleton masks); 2: also the longest token of
  // text the grammar forces without forcing its tokenization (a guess, verified like any draft)
  static const int force = std::getenv("DSGB10_GRAMMAR_FORCE") ? std::atoi(std::getenv("DSGB10_GRAMMAR_FORCE")) : 1;
  if (force <= 0 || id <= 0 || !g_hub || n <= 0) return 0;
  grammar::State* st = g_hub->get(id);
  if (!st) return 0;
  const int k = st->forced(out, n, force >= 2);
  if (k) g_hub->count(&grammar::Stats::forced_tokens, (uint64_t)k);
  return k;
}

void gram_check(model::Model& m, uint64_t step) {
  if (!m.grammar_check()) return;
  std::string why;
  if (m.mask_check(step, &why)) die("grammar check (DSGB10_GRAMMAR_CHECK): rank %d: %s", m.rank(), why.c_str());
}

uint32_t gram_end_of(uint32_t flags) { return (flags & model::ops::kSampMaskEmpty) ? kEndGrammar : kEndNumerical; }

std::string gram_stats_line(const model::Model& m) {
  if (!g_hub) return "";
  const grammar::Stats s = g_hub->stats();
  const model::ops::MaskStall w = m.mask_stall();
  char buf[640];
  int n = std::snprintf(buf, sizeof buf,
                        "grammar: requests %llu, compiles %llu (%.1f ms mean, %.1f max, %llu failed, cache %zu), fills %llu "
                        "(%llu rows; %.3f ms mean, %.3f max), forced %llu, faults %llu, dead ends %llu, sampler waits %llu of %llu "
                        "steps (%.1f us mean), unpublished %llu; fill ms hist",
                        (unsigned long long)s.requests, (unsigned long long)s.compiles,
                        s.compiles ? s.compile_ms_sum / s.compiles : 0.0, s.compile_ms_max, (unsigned long long)s.compile_fail,
                        g_hub->engine().cache_size(), (unsigned long long)s.fills, (unsigned long long)s.fill_rows,
                        s.fills ? s.fill_ms_sum / s.fills : 0.0, s.fill_ms_max, (unsigned long long)s.forced_tokens,
                        (unsigned long long)s.faults, (unsigned long long)s.dead_ends, (unsigned long long)w.stalled,
                        (unsigned long long)w.steps, w.stalled ? 0.1 * w.spins / w.stalled : 0.0,
                        (unsigned long long)m.mask_missed());
  for (int i = 0; i < 12 && n < (int)sizeof buf - 12; ++i)
    n += std::snprintf(buf + n, sizeof buf - n, " %llu", (unsigned long long)s.fill_hist[i]);
  return buf;
}

}  // namespace srv
