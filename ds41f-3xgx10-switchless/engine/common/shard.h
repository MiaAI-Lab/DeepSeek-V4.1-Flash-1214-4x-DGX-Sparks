// Canonical uneven TP sharding helpers shared across weights/, model/, attn/, and dspark/.
//
// Uniform-prefix ceiling cut aligned to `unit`:
//   part  = ceil((total / unit) / world) * unit
//   begin = min(rank * part, total)
//   count = min(part, total - begin)
//
// Guarantees:
// - begin(rank) == rank * part for every non-empty rank (preserving `rank * kPartMax` addressing).
// - Every rank's count is a multiple of `unit` (preserving L1/L2/L3 tiles and 32x32 FP8 / 1x32 MXFP4 scales).
// - Sum of count(rank) over rank = 0..world-1 equals `total` with zero gaps or overlaps.
#pragma once
#include <cstdint>

namespace shard {

inline constexpr int part_max(int total, int unit, int world) {
  const int units = total / unit;
  return ((units + world - 1) / world) * unit;
}

inline constexpr int begin(int total, int unit, int rank, int world) {
  const int p = part_max(total, unit, world);
  const int b = rank * p;
  return b < total ? b : total;
}

inline constexpr int count(int total, int unit, int rank, int world) {
  const int p = part_max(total, unit, world);
  const int b = begin(total, unit, rank, world);
  const int rem = total - b;
  return rem < p ? rem : p;
}

inline constexpr uint64_t part_max_u64(uint64_t total, uint64_t unit, uint64_t world) {
  const uint64_t units = total / unit;
  return ((units + world - 1) / world) * unit;
}

inline constexpr uint64_t begin_u64(uint64_t total, uint64_t unit, uint64_t rank, uint64_t world) {
  const uint64_t p = part_max_u64(total, unit, world);
  const uint64_t b = rank * p;
  return b < total ? b : total;
}

inline constexpr uint64_t count_u64(uint64_t total, uint64_t unit, uint64_t rank, uint64_t world) {
  const uint64_t p = part_max_u64(total, unit, world);
  const uint64_t b = begin_u64(total, unit, rank, world);
  const uint64_t rem = total - b;
  return rem < p ? rem : p;
}

}  // namespace shard
