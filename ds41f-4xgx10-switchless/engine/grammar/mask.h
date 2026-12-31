// Grammar masks (docs/structured-output.md): the layout the host's matcher fills and the device's sampler reads.
// Plain C++ (no CUDA, no xgrammar): shared by engine/grammar (host), model/ops.h (device) and the tests.
//
// Bit layout: token t (a GLOBAL id, 0 .. kVocab - 1) is bit t & 31 of word t >> 5; 1 = allowed. A row's mask is
// kMaskWords words; rank r's slice of the vocabulary, ids [r kVocabPart, (r + 1) kVocabPart), is words
// [r kMaskPartWords, (r + 1) kMaskPartWords) exactly (kVocabPart is a multiple of 32). xgrammar's bitmask has the
// same layout, so the matcher fills a row in place.
#pragma once
#include <cstddef>
#include <cstdint>

#include "model/config.h"

namespace grammar {

constexpr int kMaskWords = model::kVocab / 32;          // 4040
constexpr int kMaskPartWords = model::kVocabPart / 32;  // 1010 (TP=4)
static_assert(model::kVocab % 32 == 0 && model::kVocabPart % 32 == 0, "a rank's slice is whole mask words");
static_assert(kMaskPartWords * model::kRanks == kMaskWords, "the slices tile the mask");
// A slot per StepIn slot (ops::kInSlots, asserted in ops.h): step n's masks live in slot n % kMaskSlots, which is
// free again once step n - kMaskSlots is done (the host waits for that before it writes step n's StepIn).
constexpr int kMaskSlots = 4;

constexpr bool mask_allows(const uint32_t* words, int token) { return (words[token >> 5] >> (token & 31)) & 1u; }
constexpr int mask_word0(int rank) { return rank * kMaskPartWords; }  // rank's first word of a row's mask

// One per slot, pinned host memory the device reads in place. The host writes row[] and the mask words, then
// publishes seq with a release store; the step's wait node (ops::mask_wait) spins until seq is the step's.
struct MaskHdr {
  uint32_t seq;   // StepIn::mask_seq of the step the slot serves (its number + 1), written last
  uint32_t rows;  // the step's rows the host described (diagnostics)
  uint64_t hash;  // DSGB10_GRAMMAR_CHECK: mask_hash() of the slot as published (0 otherwise)
  // row r of the step: -1 unconstrained; else the index (0 .. kMaxRows - 1) of its mask in the slot's bits. The
  // row layout of a verify step is the device's choice (spec.cu), made after the host wrote the step's StepIn, so
  // the table lives here, written once the host knows the rows, and not in StepIn.
  int16_t row[model::kMaxRows];
};
static_assert(sizeof(MaskHdr) == 16 + 2 * model::kMaxRows, "MaskHdr");

// DSGB10_GRAMMAR_CHECK=1 only: what the device did with step n's masks, per SampleOut slot. The host zeroes it at
// the launch and compares it with the MaskHdr it published once the step is done (Model::mask_check).
struct MaskCheck {
  uint64_t applied;         // bit r: a sampler pass sampled row r under its mask
  uint64_t unapplied;       // bit r: a sampler pass sampled row r without a mask
  uint64_t cert_applied;    // the same for the certified head's threshold and block selection
  uint64_t cert_unapplied;
  uint32_t hash_bad;        // the ranks' MaskHdr::hash differed (the sampler's exchange carries them)
  uint32_t seq_bad;         // a sampler pass found the slot's seq not the step's (no wait node before it)
};

// The check hash of a published slot: FNV-1a over row[0 .. rows) and the words of every mask in use.
inline uint64_t mask_hash(const MaskHdr& h, int rows, const uint32_t* bits /* [kMaxRows][kMaskWords] */) {
  uint64_t x = 0xcbf29ce484222325ull;
  auto mix = [&x](uint64_t v) { x = (x ^ v) * 0x100000001b3ull; };
  for (int r = 0; r < rows; ++r) {
    mix((uint16_t)h.row[r]);
    if (h.row[r] < 0) continue;
    const uint32_t* w = bits + (size_t)h.row[r] * kMaskWords;
    for (int i = 0; i < kMaskWords; ++i) mix(w[i]);
  }
  return x ? x : 1;  // 0 means "no check"
}

}  // namespace grammar
