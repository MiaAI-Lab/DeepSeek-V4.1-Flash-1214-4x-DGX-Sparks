// Grammar-constrained decoding in the decode loops (docs/structured-output.md): what every rank does alike, from the
// same commands and the same samples, so that every rank's matcher is in the same state at every step and no mask
// ever travels between ranks.
//
// A constrained request has a grammar id (> 0; rank 0's kCmdGrammar gave it to every rank with the spec). The loops
// hold to three rules:
//   1. gram_commit() every token the request EMITS (exactly the tokens its `on` callback gets), in order, before the
//      callback: a token the grammar does not take ends the request with kEndGrammar and is not emitted.
//   2. while a command decodes a constrained request the model is armed (GramArm), and then EVERY step launched gets
//      gram_fill() (or gram_none() for a step whose tokens are dropped) once its rows are known and the tokens before
//      them are committed, and before it is waited for.
//   3. a command's first token to feed is the last one emitted: gram_sync() checks the matcher is exactly there.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "grammar/grammar.h"
#include "model/model.h"

namespace srv {

// The process's hub (nullptr: no grammar support: DSGB10_GRAMMAR=0 or no --tokenizer).
grammar::Hub* gram_hub();
void gram_init(std::unique_ptr<grammar::Engine> e, int threads);

// kCmdGrammar's payload: thinking (u32), n_stops (u32), the stop ids, then the spec's wire bytes (grammar.h)
std::vector<uint8_t> gram_payload(const grammar::Spec& s, bool thinking, const std::vector<int32_t>& stops);
// every rank: the payload under id (compiled in the background from now); an empty payload drops the id
void gram_apply(int32_t id, const uint8_t* p, size_t n);

// One session's rows of a step: rows [row0, row0 + rows); tok[0 .. rows): their input tokens, tok[0] the token after
// which row 0 samples (already committed), tok[1 ..] the drafts.
struct GramRun {
  int32_t id = 0;  // 0: unconstrained rows
  int row0 = 0, rows = 0;
  const int32_t* tok = nullptr;
};
// Step `step`'s masks from the runs' matchers, published. R: the step's rows. Always publishes (rows of runs without
// an id, and rows outside every run, are unconstrained).
void gram_fill(model::Model& m, uint64_t step, const GramRun* runs, int nruns, int R);
inline void gram_none(model::Model& m, uint64_t step) { gram_fill(m, step, nullptr, 0, 0); }
// The request emitted t. false: t is not the grammar's (or the id is unknown): the request ends with kEndGrammar.
bool gram_commit(int32_t id, int32_t t);
// The matcher has n tokens committed, the last of them `last`: true. One behind: commits `last`. Else false (logged).
bool gram_sync(int32_t id, uint32_t n, int32_t last);
// Jump-forward: the tokens the grammar forces after the committed ones (State::forced); DSGB10_GRAMMAR_FORCE=0: none,
// 1 (default): singleton masks only, 2: also guesses at the tokenization of forced text.
int gram_forced(int32_t id, int32_t* out, int n);
// DSGB10_GRAMMAR_CHECK=1, after wait(step): dies when the device did not apply exactly the masks published.
void gram_check(model::Model& m, uint64_t step);
// a row's sampler flags -> the loop's end reason for it
uint32_t gram_end_of(uint32_t flags);

// Arms the model for the scope when on (the steps launched in it wait for their masks), and disarms it after.
struct GramArm {
  model::Model& m;
  const bool on;
  GramArm(model::Model& mm, bool o) : m(mm), on(o && gram_hub() && mm.grammar_on()) {
    if (on) m.mask_arm(true);
  }
  ~GramArm() {
    if (on) m.mask_arm(false);
  }
};

// One line of the hub's counters and the sampler's waits (serve's request log; the hardware runbook reads it).
std::string gram_stats_line(const model::Model& m);

}  // namespace srv
