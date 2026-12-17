// Exhaustive state-space model check of the 3-slot (kSlots = 3) cross-rank ring protocol
// used by the decoupled multi-CTA Direct-MR MoE W2 + reduce-scatter pipeline:
//   - Persistent W2 CTAs (k_moe_down_p24a<DMR=true> on `st`) pull tiles from `work_ctr` with no
//     inter-band grid barrier: non-publisher CTAs can advance to write `send_buf[w_band % 3]`
//     while `sm_last_tile` of an earlier `p_band` is still waiting at the doorbell gate.
//   - Reduce-scatter consumer CTAs (k_rs_finish_bf16_all on `cs`) wait in `wait_all(c_band)`
//     (publishing `ch.ready = s0 + c_band`, i.e. ready count = c_band + 1), read `src(ch, c_band)`
//     (including local `send_buf[c_band % 3]`), and publish `rs_consumed = c_band + 1`.
//
//   c++ -std=c++17 -O2 -o /tmp/dmr_ring_model engine/comm/tests/dmr_ring_model.cpp && /tmp/dmr_ring_model
//
// Verifies across all reachable multi-rank, multi-CTA, and RDMA wire-delivery interleavings:
//   1. No local send_buf race (`send_race == 0`): no persistent W2 CTA writes `send_buf[g % 3]`
//      for g >= 3 before local `sum4_f32(g - 3)` has finished AND every peer has received `g - 3`
//      from this rank (so this rank's RDMA NIC is done reading `send_buf[(g - 3) % 3]`).
//      Band 2 also reuses the previous collective's send slot while a peer may still be entering W2.
//   2. No remote receive-slot / flag overwrite (`recv_overwrite == 0`): no rank delivers band
//      g >= 3 into peers' `slot(g % 3)` while any peer is still waiting on or reading `g - 3`.
//   3. Deadlock- and livelock-free convergence (`deadlock == 0`): every reachable state has an
//      enabled transition until all N bands complete on all ranks.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr int kSlots = 3;

struct Policy {
  const char* name;
  // `ready` is the number of bands whose wait_all() has completed locally (0..N, corresponding
  // to ch.ready >= s0 + ready - 1); `consumed` is local rs_consumed (0..N).
  bool (*can_write_send)(int g, int ready, int consumed);
  bool (*can_post)(int g, int ready, int consumed);
};

// 1. Stock v1.5 (unpatched): send_buf guard checks only local consumed >= g - 2; no doorbell guard.
bool stock_can_write(int g, int, int consumed) { return g < kSlots || consumed >= g - kSlots + 1; }
bool stock_can_post(int, int, int) { return true; }

// 2. Publisher-only guard (PR #37 alone): doorbell waits on ready >= g (ch.ready >= s_dmr - 1) and
//    consumed >= g - 1, while non-publisher W2 CTAs still gate send_buf[g % 3] only on consumed >= g - 2.
bool pub_only_can_write(int g, int, int consumed) { return g < kSlots || consumed >= g - kSlots + 1; }
bool pub_only_can_post(int g, int ready, int consumed) {
  if (g > 0 && ready < g) return false;
  if (g >= kSlots - 1 && consumed < g - kSlots + 2) return false;
  return true;
}

// 3. Stacked full guard (PR #37 + ch.ready send_buf reuse gate): non-publisher W2 CTAs also require
//    ready >= g - kSlots + 2 (ch.ready >= s_dmr - kSlots + 1, i.e. wait_all(s_dmr - 2) passed) before
//    overwriting send_buf[g % 3], proving every peer posted g - 2 and therefore already passed
//    wait_all(g - 3) (received g - 3 from this rank).
bool stacked_can_write(int g, int ready, int consumed) {
  if (g < kSlots - 1) return true;
  return consumed >= g - kSlots + 1 && ready >= g - kSlots + 2;
}
bool stacked_can_post(int g, int ready, int consumed) {
  if (g > 0 && ready < g) return false;
  if (g >= kSlots - 1 && consumed < g - kSlots + 2) return false;
  return true;
}

struct RankState {
  uint8_t w_band = 0;   // 0..N: bands [0, w_band) have begun/completed writing send_buf by persistent W2 CTAs
  uint8_t p_band = 0;   // 0..w_band: bands [0, p_band) have rung their RDMA doorbell via sm_last_tile
  uint8_t c_band = 0;   // 0..N: bands [0, c_band) fully consumed (rs_consumed == c_band)
  uint8_t c_phase = 0;  // 0 = waiting in wait_all(c_band); 1 = wait_all passed (ready == c_band + 1), reading src
  std::array<uint8_t, 4> arrived{};
};

struct SysState {
  std::array<RankState, 4> r{};

  uint64_t pack(int R) const {
    uint64_t h = 0;
    for (int i = 0; i < R; ++i) {
      uint64_t v = (r[i].w_band & 7u) | ((r[i].p_band & 7u) << 3) | ((r[i].c_band & 7u) << 6) |
                   ((r[i].c_phase & 1u) << 9);
      for (int s = 0; s < R; ++s) v |= uint64_t(r[i].arrived[s] & 7u) << (10 + 3 * s);
      h = (h << (10 + 3 * R)) | v;
    }
    return h;
  }
};

struct CheckResult {
  size_t states = 0;
  bool send_race = false;
  bool recv_overwrite = false;
  bool deadlock = false;
};

CheckResult explore(int R, int N, const Policy& pol, bool stop_on_first_bug) {
  CheckResult res{};
  SysState init{};
  std::vector<SysState> q{init};
  std::unordered_set<uint64_t> seen;
  seen.reserve(524288);
  seen.insert(init.pack(R));

  auto push = [&](const SysState& nxt) {
    const uint64_t k = nxt.pack(R);
    if (seen.insert(k).second) q.push_back(nxt);
  };

  for (size_t qi = 0; qi < q.size(); ++qi) {
    const SysState cur = q[qi];
    ++res.states;

    bool all_done = true;
    for (int i = 0; i < R; ++i)
      if (cur.r[i].p_band < N || cur.r[i].c_band < N) all_done = false;

    int transitions = 0;

    for (int i = 0; i < R; ++i) {
      const RankState& me = cur.r[i];
      const int consumed = me.c_band;
      const int ready = me.c_band + (me.c_phase == 1 ? 1 : 0);

      // 1a. Persistent W2 CTAs advance via work_ctr to write send_buf[w_band % 3].
      //     (Bounded by w_band - p_band <= kSlots since slot(p_band + kSlots) cannot post before p_band.)
      if (me.w_band < N && me.w_band - me.p_band < kSlots) {
        const int g = me.w_band;
        if (pol.can_write_send(g, ready, consumed)) {
          if (g == kSlots - 1) {
            // A peer still at entry can be waiting for our preceding all-gather.
            // That transfer reads the slot this band is about to overwrite.
            for (int peer = 0; peer < R; ++peer)
              if (peer != i && cur.r[peer].w_band == 0) res.send_race = true;
          }
          if (g >= kSlots) {
            // Local consumer must be done reading send_buf[(g - 3) % 3], AND every peer must have
            // received band g - 3 from rank i (so rank i's NIC is done reading send_buf[(g - 3) % 3]),
            // AND band g - 3 itself must have been posted!
            if (me.p_band <= g - kSlots || me.c_band <= g - kSlots) res.send_race = true;
            for (int peer = 0; peer < R; ++peer) {
              if (peer != i && cur.r[peer].arrived[i] <= g - kSlots) res.send_race = true;
            }
          }
          SysState nxt = cur;
          nxt.r[i].w_band = uint8_t(g + 1);
          push(nxt);
          ++transitions;
        }
      }

      // 1b. Publisher CTA (sm_last_tile of p_band) rings doorbell once p_band is written and post gate holds.
      if (me.p_band < me.w_band) {
        const int g = me.p_band;
        if (pol.can_post(g, ready, consumed)) {
          SysState nxt = cur;
          nxt.r[i].p_band = uint8_t(g + 1);
          nxt.r[i].arrived[i] = uint8_t(g + 1);
          push(nxt);
          ++transitions;
        }
      }

      // 2. RDMA wire/relay delivery of rank i's next in-flight posted band to any peer.
      for (int peer = 0; peer < R; ++peer) {
        if (peer == i) continue;
        const int b = cur.r[peer].arrived[i];
        if (b < me.p_band) {
          if (b >= kSlots && cur.r[peer].c_band <= b - kSlots) {
            res.recv_overwrite = true;
          }
          SysState nxt = cur;
          nxt.r[peer].arrived[i] = uint8_t(b + 1);
          push(nxt);
          ++transitions;
        }
      }

      // 3. Consumer step on rank i (k_rs_finish_bf16_all on `cs`).
      if (me.c_band < N) {
        const int bi = me.c_band;
        if (me.c_phase == 0) {
          bool wait_ok = true;
          for (int s = 0; s < R; ++s) {
            int latest_in_slot = -1;
            for (int x = bi % kSlots; x < me.arrived[s]; x += kSlots) latest_in_slot = x;
            if (latest_in_slot != bi) {
              wait_ok = false;
              break;
            }
          }
          if (wait_ok) {
            SysState nxt = cur;
            nxt.r[i].c_phase = 1;
            push(nxt);
            ++transitions;
          }
        } else {
          for (int s = 0; s < R; ++s) {
            if (me.arrived[s] > bi + kSlots) res.recv_overwrite = true;
          }
          SysState nxt = cur;
          nxt.r[i].c_band = uint8_t(bi + 1);
          nxt.r[i].c_phase = 0;
          push(nxt);
          ++transitions;
        }
      }
    }

    if (!all_done && transitions == 0) res.deadlock = true;
    if (stop_on_first_bug && (res.send_race || res.recv_overwrite || res.deadlock)) return res;
  }
  return res;
}

}  // namespace

int main() {
  const Policy stock{"stock-v1.5", stock_can_write, stock_can_post};
  const Policy pub_only{"publisher-only", pub_only_can_write, pub_only_can_post};
  const Policy stacked{"stacked-ch-ready", stacked_can_write, stacked_can_post};

  // 1. Stock v1.5 must trigger all three failure modes.
  {
    const CheckResult b = explore(2, 5, stock, false);
    if (!b.recv_overwrite || !b.send_race || !b.deadlock) {
      std::fprintf(stderr, "FAIL: stock mutant missed expected bugs (send=%d recv=%d deadlock=%d)\n",
                   b.send_race, b.recv_overwrite, b.deadlock);
      return 1;
    }
    std::printf("  mutant (%s, 2 ranks, 5 bands): recv_overwrite=%d send_race=%d deadlock=%d (%zu states)\n",
                stock.name, b.recv_overwrite, b.send_race, b.deadlock, b.states);
  }

  // 2. Publisher-only guard eliminates remote overwrite & deadlock, but non-publisher W2 CTAs
  //    can still overwrite send_buf[0] for band 3 while local NIC is still sending band 0.
  {
    const CheckResult p = explore(2, 5, pub_only, false);
    if (p.recv_overwrite || p.deadlock || !p.send_race) {
      std::fprintf(stderr, "FAIL: publisher-only check unexpected (send=%d recv=%d deadlock=%d)\n",
                   p.send_race, p.recv_overwrite, p.deadlock);
      return 1;
    }
    std::printf("  mutant (%s, 2 ranks, 5 bands): recv_overwrite=%d send_race=%d deadlock=%d (%zu states)\n",
                pub_only.name, p.recv_overwrite, p.send_race, p.deadlock, p.states);
  }

  // 3. Stacked full guard (publisher gate + ch.ready send_buf reuse gate) must hold across all states.
  size_t total_states = 0;
  for (const auto cfg : {std::pair<int, int>{2, 6}, std::pair<int, int>{3, 5}}) {
    const CheckResult r = explore(cfg.first, cfg.second, stacked, true);
    std::printf("  %d ranks, %d bands: %zu states; send_race=%d recv_overwrite=%d deadlock=%d\n",
                cfg.first, cfg.second, r.states, r.send_race, r.recv_overwrite, r.deadlock);
    if (r.send_race || r.recv_overwrite || r.deadlock) {
      std::fprintf(stderr, "FAIL: invariant violated on %d ranks, %d bands!\n", cfg.first, cfg.second);
      return 1;
    }
    total_states += r.states;
  }
  std::printf("dmr_ring_model: %zu states, 3 invariants hold; both mutants killed and every run terminates cleanly\n",
              total_states);
  return 0;
}
