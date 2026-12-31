// Grammar-constrained decoding, the host side (docs/structured-output.md): the request's grammar spec, its
// compilation by xgrammar (cached by content hash), and the per-request matcher that fills the masks the device's
// sampler applies (grammar/mask.h). Every rank runs the same matcher over the same committed tokens, so the masks
// are equal everywhere and none travels between ranks.
//
// Plain C++: xgrammar stays behind this header (the engine's CUDA translation units never see it).
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "grammar/mask.h"

namespace grammar {

// ---- the spec (docs/protocol.md, SUBMIT's grammar section) ---------------------------------------------------
enum Kind : uint8_t { kJsonSchema = 1, kJsonObject = 2, kStructuralTag = 3, kRegex = 4, kEbnf = 5 };
enum SpecFlag : uint8_t {
  kAfterThink = 1,  // the grammar starts after the reply's </think> (thinking on): the reasoning is unconstrained
  kParallel = 2,    // tool calls: more than one call allowed (informational: the structural tag encodes it)
  kStrict = 4,      // the client asked for strict (informational: enforcement is the same)
};
constexpr size_t kSpecHeader = 40;       // kind, flags, reserved u16, body_len u32, hash [32]
constexpr size_t kMaxBody = 1u << 20;    // 1 MiB
struct Spec {
  uint8_t kind = 0, flags = 0;
  std::array<uint8_t, 32> hash{};  // sha256(kind, flags, body): the compile cache's key, the same on every rank
  std::string body;                // UTF-8: the schema, the structural tag's JSON, the regex or the EBNF
};
void sha256(const void* data, size_t n, uint8_t out[32]);
std::array<uint8_t, 32> spec_hash(uint8_t kind, uint8_t flags, const std::string& body);
// The wire section -> spec. false with *err: truncated, an unknown kind, an oversize body or a hash that is not
// the content's.
bool parse_spec(const void* p, size_t n, Spec* out, std::string* err);
std::vector<uint8_t> encode_spec(const Spec& s);
std::string hex(const std::array<uint8_t, 32>& h, int bytes = 8);

// ---- compilation -----------------------------------------------------------------------------------------------
class Compiled;  // a compiled grammar (xgrammar::CompiledGrammar), shared by the matchers made from it

// The tokenizer's view and the compile cache: one per process. Thread-safe.
class Engine {
 public:
  // tokenizer.json of the checkpoint; vocab: the logits' width (model::kVocab). nullptr with *err on failure.
  // Every added token (the checkpoint's special tokens: <｜User｜>, <think>, ...) is special to the grammars and
  // can never be sampled under one; only the tool-call grammars (kStructuralTag) also see ｜DSML｜ as text.
  static std::unique_ptr<Engine> open(const std::string& tokenizer_json, int vocab, std::string* err);
  static std::unique_ptr<Engine> from_json(const std::string& tokenizer_json_text, int vocab, std::string* err);
  ~Engine();
  uint64_t vocab_hash() const;  // of the vocabulary as the grammars see it: the ranks compare it at startup
  int think_end() const;        // the id of </think> (-1: the tokenizer has none)
  int vocab() const;
  // decoded bytes ("" for a special token); tool: as the tool-call grammars see it (｜DSML｜ is text there, and
  // the ordinary tokens that hold a plain "｜" are not)
  const std::string& token_text(int id, bool tool = false) const;
  // The spec's compiled grammar, from the cache (LRU of `cache` entries by Spec::hash; an entry evicted while a
  // request still uses it lives on with that request) or compiled now. nullptr with *err when xgrammar rejects it:
  // the message names what is unsupported. *ms (optional): the compile's time, 0 for a hit.
  std::shared_ptr<const Compiled> compile(const Spec& s, std::string* err, double* ms = nullptr);
  void set_cache(size_t entries);  // default 256
  size_t cache_size() const;
  uint64_t cache_hits() const, cache_misses() const;

  struct Impl;
  Impl* impl() const { return d_.get(); }

 private:
  Engine();
  std::unique_ptr<Impl> d_;
};

// ---- a request's matcher ---------------------------------------------------------------------------------------
enum Phase : uint8_t {
  kThinking,    // before </think>: nothing is constrained, nothing advances the matcher
  kActive,      // the grammar constrains every token
  kTerminated,  // a stop token was committed after the grammar completed: the request ends
  kFaulted,     // a committed token was not the grammar's (a consistency fault) or the grammar reached a dead end
};
// What a row of a step samples under.
enum RowMask : int8_t {
  kRowFree = 0,    // no mask: thinking, or a row behind a draft the grammar rejects (its sample is never committed)
  kRowMasked = 1,  // the words written for it
  kRowDead = 2,    // the grammar allows no token there: a dead end if the row's sample would be committed
};

class State {
 public:
  // stops: the request's stop ids (the grammar allows exactly them once it is complete). thinking: the reply starts
  // inside the reasoning (the prompt ends with <think>) and the spec has kAfterThink.
  State(std::shared_ptr<const Compiled> g, const Engine& e, bool thinking, const int32_t* stops, int nstops);
  ~State();
  Phase phase() const { return phase_; }
  uint32_t committed() const { return n_; }  // tokens committed so far (the request's tokens emitted)
  // One token the request emitted. false: a consistency fault (the token is not the grammar's): the state is
  // kFaulted and the request ends with a grammar error.
  bool commit(int32_t token);
  // The masks of the session's rows of a step: row 0 samples the token after the committed ones, row j (1 .. nd)
  // the token after drafts d[0 .. j - 1] were accepted too. words: [nd + 1][kMaskWords], row j's written only when
  // kind[j] is kRowMasked. Walks a draft only while the grammar takes it: the rows behind the first draft it
  // rejects (verification cuts the chain there) are kRowFree. The committed state is unchanged on return.
  // Returns the number of rows that are kRowMasked.
  int walk(const int32_t* d, int nd, uint32_t* words, int8_t* kind);
  // Jump-forward: the tokens the grammar forces after the committed ones, each the only token its mask allows
  // (never a stop token), at most n. The committed state is unchanged.
  // guess: where the grammar forces TEXT but not its tokenization (several tokens spell its start, so no mask is a
  // singleton), go on with the longest token that spells the start of the forced text (xgrammar's jump-forward
  // string; never its last character, which a model often joins to what follows). Such a token is a guess at the
  // model's tokenization, not a forced token: it is only ever a draft, verified like any other.
  int forced(int32_t* out, int n, bool guess = false);
  const std::string& fault() const { return fault_; }
  // The request's tokens are no longer the matcher's (a command that does not go on where the matcher stands):
  // kFaulted, so that the request's next token ends it with a grammar error.
  void fail(const std::string& why) { phase_ = kFaulted, fault_ = why; }

  struct Impl;

 private:
  std::unique_ptr<Impl> d_;
  Phase phase_;
  uint32_t n_ = 0;
  int think_end_;
  std::string fault_;
};

// popcount of a row's mask, stopping at 2 (0: dead, 1: forced): *only gets the one token when the count is 1
int mask_count2(const uint32_t* words, int* only);

// ---- the per-process hub ---------------------------------------------------------------------------------------
// The grammars of the requests in flight, by the id rank 0 gave them (kCmdGrammar), on every rank alike; the fill
// pool; the counters.
struct Stats {
  uint64_t requests = 0, compiles = 0, compile_fail = 0, faults = 0, dead_ends = 0;
  uint64_t fills = 0, fill_rows = 0;       // steps filled, their masked rows
  uint64_t forced_tokens = 0;              // tokens offered as forced drafts
  double fill_ms_sum = 0, fill_ms_max = 0, compile_ms_sum = 0, compile_ms_max = 0;
  uint64_t fill_hist[12] = {};             // a step's fill time: < 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, more (ms)
};
class Hub {
 public:
  Hub(std::unique_ptr<Engine> e, int threads);
  ~Hub();
  Engine& engine() { return *eng_; }
  // A request's grammar under id (> 0): compiled in the background from now. thinking as State's.
  void add(int id, Spec s, bool thinking, std::vector<int32_t> stops);
  void drop(int id);
  bool has(int id) const;
  // The request's state, made at its first use (waits for the compile). nullptr: unknown id or the compile failed
  // (*err).
  State* get(int id, std::string* err = nullptr);
  // fn(i) for i in [0, n) on the pool (the caller's thread takes part); returns when all are done.
  void parallel(int n, const std::function<void(int)>& fn);
  Stats stats() const;
  void count_fill(double ms, int rows);
  void count(uint64_t Stats::*field, uint64_t by = 1);

  struct Impl;

 private:
  std::unique_ptr<Engine> eng_;
  std::unique_ptr<Impl> d_;
};

}  // namespace grammar
