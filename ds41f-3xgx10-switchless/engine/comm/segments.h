// Host-only K3 data placement shared by the RDMA proxy and tests/seg_model.cpp.
#pragma once

#include "comm/peers.h"
#include "comm/ring.h"

namespace comm {

static_assert(kRanks == 3 && kDomains == 2, "K3 has two direct peers and two rails per peer");

constexpr int peer_rank(int sender, peers::Side side) {
  return (sender + (side == peers::kNext ? 1 : kRanks - 1)) % kRanks;
}

struct Segment {
  uint32_t offset, bytes;  // identical offset in the send and receive buffers
};

struct DirectSegments {
  Segment a, b;
  int first_domain;  // a carries both flags on a single rail, otherwise a and b each carry one
  constexpr bool split() const { return b.bytes != 0; }
};

// Inputs have passed post_direct's size and op checks. Only the destination's part of a
// reduce-scatter travels. The split threshold applies to that part, not the entire post.
constexpr DirectSegments direct_segments(Op op, uint32_t n, int peer, peers::Side side, uint32_t split_from) {
  const bool rs = op == kOpReduceScatter;
  const uint32_t len = rs ? n / kRanks : n;
  const uint32_t off = rs ? peer * len : 0;
  if (len < split_from)
    return {{off, len}, {}, side == peers::kNext ? 0 : 1};
  // Round down the first piece to whole cache lines. For forced splits below 128 bytes
  // domain 0 publishes only its flag. The second piece is always nonempty.
  const uint32_t h = (len / 2) & ~63u;
  return {{off, h}, {off + h, len - h}, 0};
}

}  // namespace comm
