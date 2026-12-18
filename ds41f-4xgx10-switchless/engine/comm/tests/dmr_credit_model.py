#!/usr/bin/env python3
"""Model remote slot reuse in k_moe_down_p24a and k_rs_finish_bf16_all.

A post can reach its peer immediately. Before sender i posts band b, every
peer j must have consumed b - SLOTS. Check that the modeled dependencies
force this ordering across a full 20-band W2 invocation.

P = post, R = wait_all saw all contributions, C = all local reads finished.
A negative band belongs to the already completed preceding operation.
"""
from functools import lru_cache

RANKS = range(4)
SLOTS, BANDS = 3, 20


def unordered_reuses(wait_ready, wait_consumed):
    @lru_cache(None)
    def ancestors(phase, rank, b):
        if b < 0:
            return set()
        if phase == 'C':
            deps = [('R', rank, b), ('C', rank, b - 1)]
        elif phase == 'R':
            deps = [('P', r, b) for r in RANKS] + [('R', rank, b - 1)]
        else:
            # Grant even the original path in-order delivery by the proxy.
            # The existing local send-slot guard waits for C(b - SLOTS).
            deps = [('P', rank, b - 1), ('C', rank, b - SLOTS)]
            if wait_ready:
                deps.append(('R', rank, b - 1))
            if wait_consumed:
                deps.append(('C', rank, b - SLOTS + 1))
        return set(deps).union(*(ancestors(*dep) for dep in deps))

    missing = []
    for b in range(SLOTS, BANDS):
        for sender in RANKS:
            prior = ancestors('P', sender, b)
            for receiver in RANKS:
                if receiver != sender and ('C', receiver, b - SLOTS) not in prior:
                    missing.append((sender, receiver, b))
    return missing


if __name__ == '__main__':
    old = unordered_reuses(False, False)
    assert len(old) == len(RANKS) * (len(RANKS) - 1) * (BANDS - SLOTS)
    # Either missing dependency permits the first remote wrap to race.
    assert (1, 0, 3) in unordered_reuses(True, False)
    assert (1, 0, 3) in unordered_reuses(False, True)
    fixed = unordered_reuses(True, True)
    assert not fixed, fixed[:3]
    print('Remote slot reuses without an ordering path:', len(old), '->', len(fixed))
