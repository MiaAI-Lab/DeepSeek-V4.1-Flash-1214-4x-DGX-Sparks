// Unified calibrated per-(active S, body bucket) step-latency tables for batch speculative decoding (v7 Bet 1).
// Indexed by b = model::ops::spec_body(R) + 1:
//   b = 0      : invalid
//   b = 1..16  : exact bodies R = 1..16
//   b = 17..24 : wide64 buckets {20, 24, 28, 32, 40, 48, 56, 64}
// Deterministic integer microseconds used identically on all 4 TP ranks.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "model/spec_batch.h"

namespace model {

constexpr int kBatchCostBuckets = 25;

// Representative full-step GPU microseconds C[S][b] for active session count S = 0..16, bucket b = 0..24.
// Fit to live K3-A 3x GB10 (TP=3, sm_121a) OEA=off, CERT=1, WIDE=64, WIDE_EXACT=95, WIDE_AR=2, down=2, rg 0-spill
// telemetry (SOLO R=1..8: 24.2..48.5 ms; BATCH R=4..16: 39.0..85.1 ms, Rb=24: 109.4 ms, Rb=28: 126.1 ms).
// Compiled identical constant on all 3 TP ranks (deterministic allocator).
inline constexpr uint32_t kBatchCostUsV7[ops::kMaxSess + 1][kBatchCostBuckets] = {
    {0},
    // S = 1 (exact 1..16, wide 20..64)
    {0, 24150, 27630, 31700, 35210, 38570, 42080, 44720, 48540, 52100, 55600, 59100, 62600, 66100, 69600, 73100, 76600,
     92000, 106000, 121000, 136000, 166000, 196000, 226000, 256000},
    // S = 2
    {0, 24150, 29430, 33200, 36800, 40300, 43900, 47400, 50900, 54500, 58000, 61500, 65000, 68500, 72000, 75500, 79000,
     93000, 106800, 121800, 136800, 166800, 196800, 226800, 256800},
    // S = 3
    {0, 24150, 29430, 33600, 37800, 41200, 44600, 48400, 52000, 55800, 59400, 62800, 66200, 69600, 73200, 76800, 80400,
     93800, 107400, 122400, 137400, 167400, 197400, 227400, 257400},
    // S = 4 (live: R=4: 39.0ms, R=6: 45.3ms, R=8: 53.8ms, R=12: 69.0ms)
    {0, 24150, 29430, 33600, 38960, 41780, 45290, 49470, 53790, 57800, 61600, 64800, 68500, 71200, 75000, 79000, 82500,
     94600, 108000, 123000, 138000, 168000, 198000, 228000, 258000},
    // S = 5
    {0, 24150, 29430, 33600, 38960, 42200, 45800, 49900, 54200, 58200, 62100, 65100, 68700, 71400, 75300, 79500, 83200,
     95200, 108400, 123400, 138400, 168400, 198400, 228400, 258400},
    // S = 6
    {0, 24800, 30000, 34200, 39500, 42800, 46400, 50500, 54800, 58600, 62500, 65400, 68900, 71600, 75600, 80000, 84000,
     95800, 108800, 123800, 138800, 168800, 198800, 228800, 258800},
    // S = 7
    {0, 25400, 30600, 34800, 40100, 43400, 47000, 51100, 55400, 59000, 62800, 65600, 69000, 71800, 75800, 80200, 84600,
     96400, 109100, 124200, 139200, 169200, 199200, 229200, 259200},
    // S = 8 (live: R=8: 53.8ms, R=12: 69.0ms, R=14: 75.7ms, R=15: 80.4ms, R=16: 85.1ms)
    {0, 26000, 31200, 35400, 40700, 44000, 47600, 51700, 56000, 59400, 63040, 65800, 69000, 72000, 76000, 80430, 85140,
     97000, 109400, 124600, 139600, 169600, 199600, 229600, 259600},
    // S = 9
    {0, 26400, 31600, 35800, 41100, 44400, 48000, 52100, 56400, 59800, 63400, 66100, 69300, 72300, 76300, 80700, 85300,
     97400, 109600, 124800, 139800, 169800, 199800, 229800, 259800},
    // S = 10
    {0, 26800, 32000, 36200, 41500, 44800, 48400, 52500, 56800, 60200, 63800, 66400, 69600, 72600, 76600, 81000, 85500,
     97800, 109800, 125000, 140000, 170000, 200000, 230000, 260000},
    // S = 11
    {0, 27200, 32400, 36600, 41900, 45200, 48800, 52900, 57200, 60600, 64200, 66700, 69900, 72900, 76900, 81300, 85700,
     98200, 110000, 125200, 140200, 170200, 200200, 230200, 260200},
    // S = 12
    {0, 27600, 32800, 37000, 42300, 45600, 49200, 53300, 57600, 61000, 64600, 67000, 70200, 73200, 77200, 81600, 85900,
     98600, 110200, 125400, 140400, 170400, 200400, 230400, 260400},
    // S = 13
    {0, 28000, 33200, 37400, 42700, 46000, 49600, 53700, 58000, 61400, 65000, 67300, 70500, 73500, 77500, 81900, 86100,
     99000, 110400, 125600, 140600, 170600, 200600, 230600, 260600},
    // S = 14
    {0, 28400, 33600, 37800, 43100, 46400, 50000, 54100, 58400, 61800, 65400, 67600, 70800, 73800, 77800, 82200, 86300,
     99400, 110600, 125800, 140800, 170800, 200800, 230800, 260800},
    // S = 15
    {0, 28800, 34000, 38200, 43500, 46800, 50400, 54500, 58800, 62200, 65800, 67900, 71100, 74100, 78100, 82500, 86500,
     99800, 110800, 126000, 141000, 171000, 201000, 231000, 261000},
    // S = 16 (live: R=16: 85.1ms, Rb=24: 109.4ms, Rb=28: 126.1ms)
    {0, 29200, 34400, 38600, 43900, 47200, 50800, 54900, 59200, 62600, 66200, 68200, 71400, 74400, 78400, 82800, 86700,
     100200, 111000, 126100, 141200, 171200, 201200, 231200, 261200},
};

inline uint32_t batch_tail_us(int S, int b) {
  if (S < 1 || S > ops::kMaxSess || b < 1 || b >= kBatchCostBuckets) return 0;
  const uint32_t base = kBatchCostUsV7[S][b];
  // Upper-tail guard: +6% for exact R<=16, +8% for wide64 buckets.
  return b <= kDecodeRows ? (base * 106u) / 100u : (base * 108u) / 100u;
}

// Per-S ITL latency cap in microseconds (DSGB10_BATCH_MAX_STEP_US: "auto", "0", or explicit us).
inline uint32_t batch_max_step_us(int S) {
  static const int mode = [] {
    const char* v = std::getenv("DSGB10_BATCH_MAX_STEP_US");
    if (!v || !*v || std::strcmp(v, "auto") == 0) return -1;  // auto
    return std::atoi(v);
  }();
  if (mode >= 0) return (uint32_t)mode;
  // Auto per-S ITL tail caps calibrated for K3-A TP=3 (compared against batch_tail_us = 1.06x..1.08x representative):
  //   S <= 5  : uncapped (R<=16 already <= 83ms)
  //   S = 6..8: 92ms tail cap (keeps C=6..8 in exact R<=16 <= 85.1ms, eliminating wide spikes)
  //   S = 9..12: 121ms tail cap (allows up to Rb=24 <= 110.2ms)
  //   S = 13..16: 139ms tail cap (allows up to Rb=28 <= 126.1ms)
  if (S <= 5) return 0;
  if (S <= 8) return 92000u;
  if (S <= 12) return 121000u;
  return 139000u;
}

inline uint32_t batch_allowed_mask(int S, int rows_cap, uint32_t max_step_us) {
  if (S < 1 || S > ops::kMaxSess) return 0;
  uint32_t mask = 0;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if (b >= 1 && b < kBatchCostBuckets && kBatchCostUsV7[S][b] > 0) {
      if (max_step_us == 0 || batch_tail_us(S, b) <= max_step_us) mask |= (1u << b);
    }
  }
  // Always allow mandatory R = S (0 drafts) so every live session makes progress.
  const int b0 = ops::spec_body(S) + 1;
  if (b0 >= 1 && b0 < kBatchCostBuckets) mask |= (1u << b0);
  return mask;
}

inline int batch_resume_row_cap(int S, int rows_cap, uint32_t max_step_us) {
  if (max_step_us == 0 || S < 1 || S > ops::kMaxSess) return rows_cap;
  const uint32_t mask = batch_allowed_mask(S, rows_cap, max_step_us);
  int best = S;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if ((mask >> b) & 1u) best = R;
  }
  return best;
}

}  // namespace model
