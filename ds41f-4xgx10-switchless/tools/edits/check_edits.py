#!/usr/bin/env python3
"""CPU reference checks of the run-time refusal edits (docs/refusal-edits.md) on real weights.

  python3 -I check_edits.py --cache DIR [--ablit FILE] [--derisked FILE] [--ref-npz NPZ] [--layers 14,30]

DIR is a ckpt.Checkpoint tensor cache (derive_derisked.py --cache fills it with wo_b of both checkpoints); the
shared experts' w2 of the --layers is fetched into it from the stock checkpoint on HF when missing. Every check
prints PASS or FAIL and its numbers; the exit status is the number of failures.

TP=4 as the engine runs it: attn.wo_b [5120][8192] and ffn.shared_experts.w2 [5120][2304] are split by INPUT
columns (rank r: wo_b [2048 r, +2048), w2 [576 r, +576)); each rank's output is a partial sum (bf16 for wo_b,
fp32 for the MoE) that the all-reduce adds in fp32 in rank order. Linear corrections can be applied per partial.
"""
import argparse, os, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, dsedit  # noqa: E402
from ckpt import bf16, f32  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RANKS = 4
FAILS = []


def check(name, ok, msg):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}", flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def rank_sum(parts):
    """fp32 sum in rank order of fp32/bf16 partials [ranks][R][N], as the all-reduce."""
    acc = np.zeros(parts[0].shape, np.float32)
    for p in parts:
        acc = (acc + np.asarray(p, np.float32)).astype(np.float32)
    return acc.astype(np.float64)


def acts(rng, R, K, scale=1.0):
    """act-quantised activations (the engine's wo_b / w2 inputs): dequantised values [R][K]."""
    x = rng.standard_normal((R, K)) * scale * np.exp(rng.standard_normal((R, 1)) * 0.5)
    return ckpt.act_quant(x)[2]


def proj(y, Q, s):
    """y - s Q (Q^T y), rows of y."""
    return y - s * (y @ Q) @ Q.T


def test_ablit_wob(st, e, L, rng):
    W = ckpt.dequant(*st.fp8(f"layers.{L}.attn.wo_b"))
    Q, s = f32(e.Q), float(e.scale[L, 0])
    for kind, x in (("gaussian", rng.standard_normal((8, 8192))), ("act-quantised", acts(rng, 8, 8192))):
        y = x @ W.T
        yw = x @ (W - s * Q @ (Q.T @ W)).T  # the release's weight-space edit (before FP8 requantisation)
        yr = proj(y, Q, s)
        check(f"ablit L{L} wo_b {kind}: run-time == weight-space (fp64)", rel(yr, yw) < 1e-12,
              f"rel err {rel(yr, yw):.2e}; edit size |yw - y|/|y| {rel(yw, y):.3f}; |Q^T yw|/|Q^T y| "
              f"{np.linalg.norm(yw @ Q) / np.linalg.norm(y @ Q):.3f} (|1 - s| = {abs(1 - s):.3f})")
    # TP=4: bf16 partials, the edit on each, the rank-order fp32 sum, bf16
    x = acts(rng, 16, 8192)
    y = x @ W.T
    yw = x @ (W - s * Q @ (Q.T @ W)).T
    parts = [bf16(x[:, 2048 * r:2048 * r + 2048] @ W[:, 2048 * r:2048 * r + 2048].T) for r in range(RANKS)]
    stock = bf16(rank_sum(parts))
    edited = bf16(rank_sum([bf16(f32(proj(p, Q, s))) for p in parts]))
    noise0, noise1 = rel(stock, y), rel(edited, yw)
    dlt = rel(edited - stock, yw - y)  # the edit as the engine makes it, against the exact edit
    check(f"ablit L{L} wo_b TP=4 partials", noise1 < 3 * noise0 and dlt < 0.25,
          f"edited vs weight-space {noise1:.2e}, stock engine vs exact {noise0:.2e} (ratio {noise1 / noise0:.2f}); "
          f"edit size {rel(yw, y):.3f}, engine's edit vs exact edit {dlt:.3f} (bf16 rounding of both outputs)")
    # the full-output form (prefill: once on the summed bf16 output of the rank's rows)
    full = bf16(f32(proj(stock, Q, s)))
    check(f"ablit L{L} wo_b on the summed output (prefill)", rel(full, yw) < 3 * noise0 + 1e-3,
          f"vs weight-space {rel(full, yw):.2e}")


def test_ablit_w2(st, e, L, rng):
    W2 = ckpt.dequant(*st.fp8(f"layers.{L}.ffn.shared_experts.w2"))
    assert W2.shape == (5120, 2304)
    Q, s = f32(e.Q), float(e.scale[L, 1])
    h = acts(rng, 16, 2304, 0.05)  # the shared expert's FP8 activation (w2's input)
    y = h @ W2.T
    yw = h @ (W2 - s * Q @ (Q.T @ W2)).T
    # decode: y_r (fp32 partial, routed experts' outputs would be added to it too) -= s Q (P_r^T h_r)
    parts, parts0 = [], []
    for r in range(RANKS):
        c = slice(576 * r, 576 * r + 576)
        P = f32(W2[:, c].T @ Q)  # [576][k], fp32 on the device
        yr = f32(h[:, c] @ W2[:, c].T)
        parts0.append(yr)
        parts.append(f32(yr - s * (h[:, c] @ P) @ Q.T))
    dec, stock = rank_sum(parts), rank_sum(parts0)
    check(f"ablit L{L} shared w2 decode (P_r = W2_r^T Q on h)", rel(dec, yw) < 1e-5,
          f"vs weight-space {rel(dec, yw):.2e} (stock fp32 sum vs exact {rel(stock, y):.2e}); edit size {rel(yw, y):.3f}")
    # prefill: shout_r bf16 -> bf16(shout_r - s Q (Q^T shout_r)), then the combine adds it in fp32
    sh = [bf16(f32(h[:, 576 * r:576 * r + 576] @ W2[:, 576 * r:576 * r + 576].T)) for r in range(RANKS)]
    pf0 = rank_sum(sh)
    pf = rank_sum([bf16(f32(proj(p, Q, s))) for p in sh])
    n0, n1 = rel(pf0, y), rel(pf, yw)
    check(f"ablit L{L} shared w2 prefill (on bf16 shout)", n1 < 3 * n0, f"vs weight-space {n1:.2e}, stock {n0:.2e}")


def test_derisked(st, bfk, e, L, rng):
    W = ckpt.dequant(*st.fp8(f"layers.{L}.attn.wo_b"))
    Wb = ckpt.dequant(*bfk.fp8(f"layers.{L}.attn.wo_b"))
    u, v, sg = f32(e.U[L]), f32(e.V[L]), float(e.sigma[L])
    x = acts(rng, 16, 8192)
    y, yb = x @ W.T, x @ Wb.T
    corr = sg * np.outer(x @ v, u)
    ratio = rel(y + corr, yb) * np.linalg.norm(yb) / np.linalg.norm(yb - y)
    # TP=4 decode: rank r adds sigma u (v_r^T x_r) to its bf16 partial
    parts0 = [bf16(x[:, 2048 * r:2048 * r + 2048] @ W[:, 2048 * r:2048 * r + 2048].T) for r in range(RANKS)]
    c_r = [sg * np.outer(x[:, 2048 * r:2048 * r + 2048] @ v[2048 * r:2048 * r + 2048], u) for r in range(RANKS)]
    lin = rel(sum(c_r), corr)
    dec = bf16(rank_sum([bf16(f32(p + c)) for p, c in zip(parts0, c_r)]))
    stock = bf16(rank_sum(parts0))
    ex = y + corr
    n0, n1 = rel(stock, y), rel(dec, ex)
    # prefill TOA form: slices 0..2 as partials, slice 3 fused into the sum (gemm_fp8_sum4_p), its correction after
    fused = bf16(rank_sum(parts0))  # the fused epilogue rounds the 4-way sum once
    pre = [bf16(f32(p + c)) for p, c in zip(parts0[:3], c_r[:3])]
    sub = bf16(rank_sum(pre + [parts0[3]]))
    sub = bf16(f32(sub + c_r[3]))
    n2 = rel(sub, ex)
    ok = ratio < 0.5 and lin < 1e-12 and n1 < 3 * n0 and n2 < 3 * n0
    check(f"derisked L{L}", ok,
          f"|y+corr - y_bf|/|y_bf - y| {ratio:.3f}; sum of rank slices vs full {lin:.1e}; TP=4 partials vs exact "
          f"{n1:.2e}, prefill fused-slice form {n2:.2e}, stock noise {n0:.2e}; edit size |y_bf - y|/|y| {rel(yb, y):.3f}")
    return ratio


def test_files(ea, ed, rng):
    with tempfile.TemporaryDirectory() as d:
        Q = np.linalg.qr(rng.standard_normal((5120, 3)))[0].astype(np.float32)
        sc = np.zeros((40, 2), np.float32)
        sc[3:9, 0], sc[5, 1] = 1.25, 0.5
        p1 = os.path.join(d, "a.dsedit")
        dg = dsedit.write(p1, 1, 40, {"variant": "t"}, Q=Q, scale=sc)
        r1 = dsedit.read(p1)
        ok1 = (np.array_equal(r1.Q, Q) and np.array_equal(r1.scale, sc) and r1.digest == dg ==
               dsedit.fnv1a64(open(p1, "rb").read()) and dsedit.sites(r1) == 7 and r1.meta == {"variant": "t"})
        b = bytearray(open(p1, "rb").read())
        b[-3] ^= 1
        open(p1, "wb").write(b)
        try:
            dsedit.read(p1)
            caught = False
        except ValueError:
            caught = True
        sg = np.zeros(40, np.float32)
        U = np.zeros((40, 5120), np.float32)
        V = np.zeros((40, 8192), np.float32)
        for L in (2, 7):
            sg[L] = 3.5
            U[L] = rng.standard_normal(5120)
            U[L] /= np.linalg.norm(U[L])
            V[L] = rng.standard_normal(8192)
            V[L] /= np.linalg.norm(V[L])
        p2 = os.path.join(d, "b.dsedit")
        dsedit.write(p2, 2, 40, {"variant": "u"}, sigma=sg, U=U, V=V)
        r2 = dsedit.read(p2)
        ok2 = np.array_equal(r2.U, U) and np.array_equal(r2.V, V) and np.array_equal(r2.sigma, sg) and dsedit.sites(r2) == 2
        hdr = open(p2, "rb").read(64)
        ok3 = hdr[:8] == b"DSEDIT01" and os.path.getsize(p2) % 8 == 0
    check("file round trips", ok1 and ok2 and ok3 and caught,
          f"kind1 {ok1}, kind2 {ok2}, header {ok3}, corrupt payload detected {caught}")
    if ea is not None:
        check("ablit site count", dsedit.sites(ea) == 80, f"{dsedit.sites(ea)} (expected 80: 40 wo_b + 40 shared w2)")
    if ed is not None:
        check("derisked site count", dsedit.sites(ed) == 24, f"{dsedit.sites(ed)} (expected 24: wo_b of layers 14..37)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ablit", default=os.path.join(HERE, "data", "ablit-mrfakename-3c7192a4.dsedit"))
    ap.add_argument("--derisked", default=os.path.join(HERE, "data", "derisked-blackfrost-492de513.dsedit"))
    ap.add_argument("--ref-npz", help="an independent per-layer rank-1 derivation to compare the derisked file with")
    ap.add_argument("--layers", default="14,30", help="layers for the ablit checks")
    ap.add_argument("--derisked-layers", default="all", help="'all' or a list")
    a = ap.parse_args()
    rng = np.random.default_rng(1214)
    for p in (a.ablit, a.derisked):
        if not os.path.exists(p):
            sys.exit(f"{p}: missing (tools/edits/fetch.sh fetches the published files from Hugging Face)")
    ea = dsedit.read(a.ablit)
    ed = dsedit.read(a.derisked)
    print(f"ablit    {a.ablit}: fnv1a64 {ea.digest:016x}, Q^TQ-I {ea.q_err:.1e}")
    print(f"derisked {a.derisked}: fnv1a64 {ed.digest:016x}")
    test_files(ea, ed, rng)
    st = ckpt.Checkpoint(ckpt.STOCK, a.cache, "stock")
    bfk = ckpt.Checkpoint(ckpt.BLACKFROST, a.cache, "bf")
    for L in [int(x) for x in a.layers.split(",")]:
        test_ablit_wob(st, ea, L, rng)
        test_ablit_w2(st, ea, L, rng)
    layers = [L for L in range(40) if ed.sigma[L]] if a.derisked_layers == "all" else \
        [int(x) for x in a.derisked_layers.split(",")]
    rs = [test_derisked(st, bfk, ed, L, rng) for L in layers]
    print(f"derisked: activation-space residual / edit, layers {layers[0]}..{layers[-1]}: {min(rs):.3f}..{max(rs):.3f}")
    if a.ref_npz:
        z = np.load(a.ref_npz, allow_pickle=False)
        el = [int(L) for L in z["edited_layers"]]
        same = el == [L for L in range(40) if ed.sigma[L]]
        cu = min(abs(float(f32(z["U"][L]) @ f32(ed.U[L]))) for L in el)
        cv = min(abs(float(f32(z["V"][L]) @ f32(ed.V[L]))) for L in el)
        ds = max(abs(float(z["sigma"][L]) / float(ed.sigma[L]) - 1) for L in el)
        check("derisked vs the reference derivation", same and cu > 0.9999 and cv > 0.9999 and ds < 1e-3,
              f"layers equal {same}, min |cos u| {cu:.6f}, min |cos v| {cv:.6f}, max sigma rel diff {ds:.1e}")
    print(f"{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(len(FAILS))


if __name__ == "__main__":
    main()
