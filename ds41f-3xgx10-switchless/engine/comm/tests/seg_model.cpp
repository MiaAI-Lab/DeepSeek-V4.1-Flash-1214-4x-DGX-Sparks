// Exhaustive CPU check of the production post segments. Each directed K3 link must cover the
// destination's entire expected range exactly once. Test both forced rail modes and the crossover.
#include "comm/segments.h"

#include <cstdio>

namespace {
using namespace comm;

bool check(Op op, uint32_t n, uint32_t split_from, int sender, peers::Side side) {
  const int peer = peer_rank(sender, side);
  const auto plan = direct_segments(op, n, peer, side, split_from);
  const auto [a, b, rail] = plan;
  constexpr int next[] = {1, 2, 0}, prev[] = {2, 0, 1};
  const int dst = side == peers::kNext ? next[sender] : prev[sender];
  const uint32_t lo = op == kOpAllExchange ? 0 : dst * (n / 3);
  const uint32_t hi = op == kOpAllExchange ? n : (dst + 1) * (n / 3);
  if (peer != dst || a.offset != lo || a.bytes > hi - lo || a.bytes % 16) return false;
  if (hi - lo < split_from)
    return !plan.split() && rail == (side == peers::kNext ? 0 : 1) && a.bytes == hi - lo;
  // Boundary lies on the last whole cache line at or below the midpoint, relative to lo.
  if (!plan.split() || rail != 0 || a.bytes % 64 || a.bytes > (hi - lo) / 2 || (hi - lo) / 2 - a.bytes >= 64)
    return false;
  return b.offset == lo + a.bytes && b.bytes == hi - b.offset && b.bytes % 16 == 0;
}
}  // namespace

int main() {
  const uint32_t cap = 16u << 20;
  const uint32_t threshold = comm::Options{}.split_domains_from;
  size_t cases = 0;
  for (auto op : {comm::kOpAllExchange, comm::kOpReduceScatter}) {
    const uint32_t step = op == comm::kOpAllExchange ? 16 : 48;
    for (uint32_t n = step; n <= cap; n += step)
      for (uint32_t split_from : {0u, threshold, threshold + 1, cap + 1})
        for (int sender = 0; sender < 3; ++sender)
          for (auto side : {comm::peers::kNext, comm::peers::kPrev}) {
            if (!check(op, n, split_from, sender, side)) {
              std::fprintf(stderr, "bad K3 segment: op=%u bytes=%u split_from=%u sender=%d side=%d\n",
                           op, n, split_from, sender, side);
              return 1;
            }
            ++cases;
          }
  }
  std::printf("K3 direct segments: %zu cases passed (all-exchange and reduce-scatter, up to 16 MiB)\n", cases);
}
