#!/usr/bin/env python3
"""Model check of the Direct-MR W2 / reduce-scatter 3-slot ring protocol.

Models the persistent W2 producer (`k_moe_down_p24a<DMR=true>`) and the
reduce-scatter consumer (`k_rs_finish_bf16_all`) on R ranks with kSlots=3.
The producer writes a send slot, rings its doorbell after the guard passes,
and the consumer's `wait_all` observes arrivals in order.  Peer delivery and
consumer steps may be delayed arbitrarily.

Invariants checked:
  1. A producer never overwrites a send slot while the local consumer or a
     peer's receive path may still read its previous use (including band 2,
     whose slot was used by the collective before W2).
  2. No rank delivers band b into a peer's slot while that peer is still
     waiting for/reading band b-kSlots.
  3. Every reachable state has an enabled step until all bands complete
     (no deadlock/livelock).

Usage:
  python3 engine/comm/tests/dmr_flow_model.py
"""
from collections import deque
import sys

SLOTS = 3


def stock_write(g, ready, consumed):
    # Original v1.6: only local consumption of the previous slot, from band 3.
    return g < SLOTS or consumed >= g - SLOTS + 1


def stock_post(g, ready, consumed):
    return True


def fixed_write(g, ready, consumed):
    # Ch.ready proves every peer passed the preceding arrivals; local consumed
    # proves our consumer finished its previous read.  Includes band kSlots-1.
    if g < SLOTS - 1:
        return True
    return consumed >= g - SLOTS + 1 and ready >= g - SLOTS + 2


def fixed_post(g, ready, consumed):
    # ring.h: all ranks' s-1 arrivals visible, local consumer through s-(kSlots-1).
    if g > 0 and ready < g:
        return False
    if g >= SLOTS - 1 and consumed < g - SLOTS + 2:
        return False
    return True


def encode(r, n, R):
    """Pack one rank state (w, p, c, phase, arrived[0..R]) into a tuple."""
    w, p, c, ph, arr = r
    return (w, p, c, ph) + tuple(arr)


def successors(state, R, N, can_write, can_post):
    """Yield (next_state, violations) for all enabled transitions."""
    ranks = state
    out = []

    for i in range(R):
        w, p, c, ph, arr = ranks[i]
        consumed = c
        ready = c + (1 if ph else 0)

        # 1a. W2 producer advances to the next band's send-buffer write.
        if w < N and w - p < SLOTS and can_write(w, ready, consumed):
            bad = []
            g = w
            if g == SLOTS - 1:
                for r in range(R):
                    if r != i and ranks[r][0] == 0:
                        bad.append(("first-wrap-peer-not-entered", i, r, g))
            if g >= SLOTS:
                if p <= g - SLOTS or consumed <= g - SLOTS:
                    bad.append(("local-slot-reuse", i, g))
                for r in range(R):
                    if r != i and ranks[r][4][i] <= g - SLOTS:
                        bad.append(("peer-recv-not-done", i, r, g))
            nr = list(ranks)
            rw, rp, rc, rph, ra = ranks[i]
            nr[i] = (g + 1, rp, rc, rph, ra)
            out.append((tuple(nr), bad))

        # 1b. Publisher rings the doorbell for its next posted band.
        if p < w and can_post(p, ready, consumed):
            nr = list(ranks)
            rw, rp, rc, rph, ra = ranks[i]
            na = list(ra)
            na[i] = p + 1
            nr[i] = (rw, p + 1, rc, rph, tuple(na))
            out.append((tuple(nr), []))

        # 2. Wire delivery of rank i's posted band to a peer (arbitrary delay).
        for peer in range(R):
            if peer == i:
                continue
            pw, pp, pc, pph, pa = ranks[peer]
            b = pa[i]
            if b < p:
                bad = []
                if b >= SLOTS and pc <= b - SLOTS:
                    bad.append(("peer-recv-overwrite", peer, b))
                na = list(pa)
                na[i] = b + 1
                nr = list(ranks)
                nr[peer] = (pw, pp, pc, pph, tuple(na))
                out.append((tuple(nr), bad))

        # 3. Consumer: wait_all passes, reads, then marks rs_consumed.
        if c < N:
            if ph == 0:
                ok = True
                for s in range(R):
                    # Latest arrived band in the slot of c must be exactly c.
                    latest = -1
                    x = c % SLOTS
                    while x < arr[s]:
                        latest = x
                        x += SLOTS
                    if latest != c:
                        ok = False
                        break
                if ok:
                    nr = list(ranks)
                    nr[i] = (w, p, c, 1, arr)
                    out.append((tuple(nr), []))
            else:
                bad = []
                for s in range(R):
                    if arr[s] > c + SLOTS:
                        bad.append(("consume-after-overwrite", i, s, c))
                nr = list(ranks)
                nr[i] = (w, p, c + 1, 0, arr)
                out.append((tuple(nr), bad))

    return out


def explore(R, N, can_write, can_post, stop_on_bug=True):
    init_rank = (0, 0, 0, 0, tuple(0 for _ in range(R)))
    start = tuple(init_rank for _ in range(R))
    seen = {start}
    q = deque([start])
    states = 0
    bugs = []
    while q:
        st = q.popleft()
        states += 1
        nxt = successors(st, R, N, can_write, can_post)
        progressed = bool(nxt)
        for ns, bad in nxt:
            if bad:
                bugs.extend(bad)
                if stop_on_bug:
                    return states, bugs
            if ns not in seen:
                seen.add(ns)
                q.append(ns)
        done = all(r[1] >= N and r[2] >= N for r in st)
        if not done and not progressed:
            bugs.append(("deadlock",))
            if stop_on_bug:
                return states, bugs
    return states, bugs


def main():
    # Negative control: stock code must expose the races and the watchdog wedge.
    n, bugs = explore(2, 5, stock_write, stock_post, stop_on_bug=False)
    kinds = {b[0] for b in bugs}
    needed = {"first-wrap-peer-not-entered", "peer-recv-not-done",
              "peer-recv-overwrite", "consume-after-overwrite", "deadlock"}
    if not needed <= kinds:
        print(f"FAIL: stock model did not show all bugs: {sorted(kinds)}", file=sys.stderr)
        return 1
    print(f"stock (2 ranks, 5 bands): {n} states, bugs={sorted(kinds)}")

    # Individual halves are insufficient: each guard covers a different failure.
    n, b1 = explore(2, 5, stock_write, fixed_post, stop_on_bug=False)
    if not ({x[0] for x in b1} & {"first-wrap-peer-not-entered", "local-slot-reuse", "peer-recv-not-done"}):
        print("FAIL: write guard alone expected to fail", file=sys.stderr)
        return 1
    print(f"write-only mutant: {n} states, {len(b1)} violations")

    n, b2 = explore(2, 5, fixed_write, stock_post, stop_on_bug=False)
    if not ({x[0] for x in b2} & {"peer-recv-overwrite", "deadlock"}):
        print("FAIL: post guard alone expected to fail", file=sys.stderr)
        return 1
    print(f"post-only mutant: {n} states, {len(b2)} violations")

    total = 0
    for R, N in ((2, 6), (3, 5)):
        n, bugs = explore(R, N, fixed_write, fixed_post, stop_on_bug=True)
        if bugs:
            print(f"FAIL: fixed guard violated on {R} ranks, {N} bands: {bugs[:3]}", file=sys.stderr)
            return 1
        total += n
        print(f"fixed ({R} ranks, {N} bands): {n} states, 0 violations")
    print(f"dmr_flow_model: OK ({total} fixed-policy states)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
