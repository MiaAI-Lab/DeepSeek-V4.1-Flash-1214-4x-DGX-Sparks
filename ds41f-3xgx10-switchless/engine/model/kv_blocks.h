// Active compressed KV and index entries use contiguous runs. The step graph
// already addresses a session through its first physical unit. No new lookup
// is needed in the attention kernels.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include "model/config.h"

namespace model {
struct BlockRun {
  uint8_t first = 0, count = 0;
  int end() const { return first + count; }
  bool operator==(const BlockRun&) const = default;
};
using BlockMap = std::array<BlockRun, kMaxSlots>;
static_assert(kMaxUnits <= 255 && sizeof(BlockMap) == 2 * kMaxSlots);

inline int blocks_for(int tokens, int block_tokens) {
  return 1 + (std::max(1, tokens) - 1) / block_tokens;
}

inline bool valid_runs(const BlockMap& runs, int capacity) {
  if (capacity < kUnitMul || capacity > kMaxUnits) return false;
  std::array<bool, kMaxUnits> used{};
  for (auto r : runs) {
    if (r.count > kUnitMul || r.end() > capacity || (!r.count && r.first)) return false;
    for (int u = r.first; u < r.end(); ++u) {
      if (used[u]) return false;
      used[u] = true;
    }
  }
  return true;
}

struct BlockPlan {
  BlockMap next{};
  int target = -1;
  uint32_t evict = 0;
  explicit operator bool() const { return target >= 0; }
};

// Shorten idle reservations to the committed history before considering LRU
// eviction. Preserve live physical order on compaction to avoid copy cycles.
struct BlockPool {
  int slots, capacity;
  struct Resident {
    BlockRun run{};
    int used_blocks = 0;  // includes any active request's output reservation
    uint64_t last_use = 0;
    bool pinned = false;
  };
  std::array<Resident, kMaxSlots> resident{};

  BlockPlan plan(int want, int reuse = -1) const {
    if (want < 1 || want > kUnitMul || slots < 1 || slots > kMaxSlots || reuse >= slots) return {};
    BlockPlan p;
    p.target = reuse;
    int used = 0;
    for (int s = 0; s < slots; ++s) {
      const auto& a = resident[s];
      if (!a.run.count) {
        if (p.target < 0) p.target = s;
        continue;
      }
      auto& r = p.next[s];
      r = a.run;
      if (a.used_blocks < 0 || a.used_blocks > r.count) return {};
      if (a.used_blocks) r.count = a.used_blocks;
      used += r.count;
    }
    if (!valid_runs(p.next, capacity) || (reuse >= 0 && !p.next[reuse].count)) return {};
    if (reuse >= 0) {
      used -= p.next[reuse].count;
      want = std::max(want, int(p.next[reuse].count));
    }
    while (p.target < 0 || used + want > capacity) {
      int victim = -1;
      for (int s = 0; s < slots; ++s)
        if (s != reuse && p.next[s].count && !resident[s].pinned &&
            (victim < 0 || resident[s].last_use < resident[victim].last_use)) victim = s;
      if (victim < 0) return {};
      p.evict |= 1u << victim;
      used -= p.next[victim].count;
      p.next[victim] = {};
      if (p.target < 0) p.target = victim;
    }
    auto& selected = p.next[p.target];
    selected.count = want;
    if (reuse >= 0) {
      if (valid_runs(p.next, capacity)) return p;
    } else {
      for (int first = 0; first + want <= capacity; ++first) {
        selected.first = first;
        if (valid_runs(p.next, capacity)) return p;
      }
    }
    // Pack in old order. Append a new resident after every survivor.
    int pos = 0;
    for (int u = 0; u < capacity; ++u)
      for (int s = 0; s < slots; ++s)
        if (p.next[s].count && resident[s].run.first == u && (s != p.target || reuse >= 0)) {
          p.next[s].first = pos;
          pos += p.next[s].count;
        }
    if (reuse < 0) selected.first = pos;
    return valid_runs(p.next, capacity) ? p : BlockPlan{};
  }
};

// Move left in ascending order, then right in descending order. Each copy
// covers a single allocation unit so overlapping ranges never reach cudaMemcpy.
template <class Move>
bool relocate_runs(const BlockMap& old, const BlockMap& next, int capacity, Move move) {
  if (!valid_runs(old, capacity) || !valid_runs(next, capacity)) return false;
  int prev = -1;
  for (int u = 0; u < capacity; ++u)
    for (int s = 0; s < kMaxSlots; ++s)
      if (old[s].count && old[s].first == u) {
        if (!next[s].count || next[s].first <= prev) return false;
        prev = next[s].first;
      }
  for (int dir : {1, -1})
    for (int j = 0; j < capacity; ++j) {
      const int u = dir == 1 ? j : capacity - 1 - j;
      for (int s = 0; s < kMaxSlots; ++s) {
        const auto a = old[s], b = next[s];
        if (!a.count || a.first != u || (a.first - b.first) * dir <= 0) continue;
        int n = std::min(a.count, b.count);
        for (int k = 0; k < n; ++k) {
          int offset = dir == 1 ? k : n - 1 - k;
          move(a.first + offset, b.first + offset, offset == 0);
        }
      }
    }
  return true;
}
}  // namespace model
