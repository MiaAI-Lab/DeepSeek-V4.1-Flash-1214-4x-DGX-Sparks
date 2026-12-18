// Host-only: track every unit through growth, contraction, eviction and
// overlapping moves. Do not use assert (release builds set NDEBUG).
#include "model/kv_blocks.h"
#include <cstdio>
#include <random>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)
using namespace model;

int main() {
  CHECK(blocks_for(131072, 131072) == 1 && blocks_for(131073, 131072) == 2);
  CHECK(blocks_for(1048576, 131072) == 8 && blocks_for(200000, 131072) == 2);
  BlockPool pool{16, 32};
  for (int s = 0; s < 4; ++s) {
    const auto p = pool.plan(8);
    CHECK(p && p.target == s && p.next[s].first == 8*s);
    pool.resident[s] = {p.next[s], 8, 0, true};
  }
  CHECK(!pool.plan(1));
  pool.resident[1].pinned = false;
  CHECK(pool.plan(8).evict == 2);
  pool.resident[1].pinned = true;
  pool.resident[1].used_blocks = 1;
  CHECK(pool.plan(7) && !pool.plan(8));
  pool = {16, 32};
  for (int s = 0; s < 16; ++s) {
    const auto p = pool.plan(2);
    CHECK(p && p.target == s && p.next[s].first == s * 2);
    pool.resident[s] = {p.next[s], 2, 0, true};
  }
  CHECK(!pool.plan(1));
  BlockMap bad{}, good{};
  bad[0] = {0, 8}; bad[1] = {7, 1};
  CHECK(!valid_runs(bad, 8));
  bad[1] = {8, 1};
  CHECK(!valid_runs(bad, 8));
  good[0] = {1, 1}; good[1] = {0, 1};
  CHECK(!relocate_runs(bad, good, 16, [](int, int, bool) {}));
  std::mt19937 gen(861);
  int left = 0, right = 0, evictions = 0, blocked = 0;
  for (int i = 0; i < 100000; ++i) {
    const int slots = 1 + gen()%16, cap = std::max(slots, 8 + int(gen()%57));
    BlockPool b{slots, cap};
    BlockMap old{};
    std::array<int,kMaxUnits> state{}, heads{};
    int pos = 0, pinned = 0, occupied = 0;
    for (int s = 0; s < slots && pos < cap; ++s) {
      pos += gen()%3;
      if (pos >= cap) break;
      int n = std::min(cap-pos, 1+int(gen()%8)), used = 1+gen()%n;
      old[s] = {uint8_t(pos),uint8_t(n)};
      b.resident[s] = {old[s], used, gen(), bool(gen()%2)};
      if (b.resident[s].pinned) pinned += used;
      heads[pos] = s+1;
      for (int j = 0; j < n; ++j) state[pos+j] = (s+1)*10+j;
      ++occupied;
      pos += n;
    }
    int reuse = occupied && gen()%2 ? int(gen()%occupied) : -1;
    int want = 1+gen()%8;
    if (reuse >= 0) {
      if (b.resident[reuse].pinned) pinned -= b.resident[reuse].used_blocks;
      b.resident[reuse].pinned = false;
      want = std::max(want, b.resident[reuse].used_blocks);
    }
    auto p = b.plan(want, reuse);
    bool free = false;
    for (int s = 0; s < slots; ++s) free |= !b.resident[s].pinned;
    CHECK(bool(p) == (free && pinned + want <= cap));
    if (!p) { ++blocked; continue; }
    CHECK(valid_runs(p.next, cap) && p.next[p.target].count == want);
    CHECK(reuse < 0 || p.target == reuse);
    for (int s = 0; s < slots; ++s) {
      if (p.evict & (1u << s)) {
        CHECK(!b.resident[s].pinned && old[s].count && s != reuse);
        old[s] = {};
        ++evictions;
      }
      if (s != p.target) CHECK(p.next[s].count == (old[s].count ? b.resident[s].used_blocks : 0));
    }
    CHECK(relocate_runs(old, p.next, cap, [&](int src, int dst, bool head) {
      state[dst] = state[src];
      if (head) std::swap(heads[dst], heads[src]);
      if (src < dst) ++right;
      else ++left;
    }));
    for (int s = 0; s < slots; ++s) if (old[s].count) {
      CHECK(heads[p.next[s].first] == s+1);
      for (int j = 0; j < b.resident[s].used_blocks; ++j)
        CHECK(state[p.next[s].first+j] == (s+1)*10+j);
    }
  }
  CHECK(left && right && evictions && blocked);
  std::printf("100000 layouts: %d left, %d right, %d evictions, %d blocked\n", left, right, evictions, blocked);
}
