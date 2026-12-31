#!/usr/bin/env python3
"""Blackfrost's DERISKED edit of DeepSeek-V4.1-Flash-1214 -> a DSEDIT kind-2 file (per-layer rank 1 on attn.wo_b).

Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 differs from the stock checkpoint only in
layers.14..37.attn.wo_b (weight and e8m0 scales). Each layer's change D = deq(W_bf) - deq(W_stock) is rank 1 up
to FP8 rounding: W_bf ~= W + sigma u v^T (u: 5120, output side; v: 8192, wo_b's input side); one basis shared by
the layers does not fit. This tool reads the wo_b tensors of all 40 layers from both checkpoints (HTTP range reads
on Hugging Face, or local directories), finds the edited layers by byte comparison, takes each one's top singular
triple (randomized SVD, fixed seed) and checks that the rank-1 residual is at the FP8 floor: the error of
requantising W + sigma u v^T under Blackfrost's scales. The engine then applies y += sigma u (v^T x).

Revisions: stock deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f4..., Blackfrost @ 492de513... (main). The recipe's
scripts/config.sh pins HF_REVISION=aa4197369d1c97db667bf5ae2f0cdd40b8489311 for DERISKED=1; HF rejects it as an
invalid revision.

  python3 -I derive_derisked.py --cache DIR [--stock-dir D] [--bf-dir D] [--scratch T_DIR] --out FILE
--scratch imports tensors fetched earlier in the layout t/{stock,bf}.N.{weight,scale}.bin(+.json).
"""
import argparse, concurrent.futures as cf, os, shutil, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, dsedit  # noqa: E402

REV_NOTE = ("scripts/config.sh pins HF_REVISION=aa4197369d1c97db667bf5ae2f0cdd40b8489311 for DERISKED=1, "
            "which Hugging Face rejects as an invalid revision; Blackfrost's main is "
            "492de51351f7e1c579df7a09a947a4c27e98e1e3")
FLOOR_MARGIN = 1.10  # rank-1 residual / FP8 floor must stay below this


def import_scratch(tdir, cache):
    n = 0
    for tag in ("stock", "bf"):
        for L in range(40):
            for kind in ("weight", "scale"):
                src = os.path.join(tdir, f"{tag}.{L}.{kind}.bin")
                if not os.path.exists(src):
                    continue
                dst = os.path.join(cache, f"{tag}.layers.{L}.attn.wo_b.{kind}.bin")
                if not os.path.exists(dst):
                    shutil.copyfile(src, dst)
                    shutil.copyfile(src + ".json", dst + ".json")
                n += 1
    return n


def rsvd(M, k=4, p=16, it=4, seed=0):
    rng = np.random.default_rng(seed)
    Y = M @ rng.standard_normal((M.shape[1], k + p))
    for _ in range(it):
        Y, _ = np.linalg.qr(Y)
        Y = M @ (M.T @ Y)
    Qb, _ = np.linalg.qr(Y)
    u, s, vt = np.linalg.svd(Qb.T @ M, full_matrices=False)
    return (Qb @ u)[:, :k], s[:k], vt[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="tensor cache directory (created)")
    ap.add_argument("--stock-dir", help="local stock checkpoint (else HF)")
    ap.add_argument("--bf-dir", help="local Blackfrost checkpoint (else HF)")
    ap.add_argument("--scratch", help="import t/{stock,bf}.N.{weight,scale}.bin into the cache first")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    if a.scratch:
        print(f"imported {import_scratch(a.scratch, a.cache)} tensors from {a.scratch}")
    st = ckpt.Checkpoint(a.stock_dir or ckpt.STOCK, a.cache, "stock")
    bf = ckpt.Checkpoint(a.bf_dir or ckpt.BLACKFROST, a.cache, "bf")
    keys = [f"layers.{L}.attn.wo_b.{k}" for L in range(40) for k in ("weight", "scale")]
    with cf.ThreadPoolExecutor(6) as ex:  # fetch (or find in the cache) everything first
        list(ex.map(lambda t: t[0].raw(t[1]), [(c, k) for c in (st, bf) for k in keys]))
    edited, same = [], []
    for L in range(40):
        p = f"layers.{L}.attn.wo_b"
        diff = any(st.raw(f"{p}.{k}")[0] != bf.raw(f"{p}.{k}")[0] for k in ("weight", "scale"))
        (edited if diff else same).append(L)
    print("edited", edited)
    print("byte-identical", same)
    sigma = np.zeros(40, np.float32)
    U = np.zeros((40, 5120), np.float32)
    V = np.zeros((40, 8192), np.float32)
    per = {}
    for L in edited:
        t0 = time.time()
        w0, s0 = st.fp8(f"layers.{L}.attn.wo_b")
        w1, s1 = bf.fp8(f"layers.{L}.attn.wo_b")
        assert w0.shape == (5120, 8192) and s0.shape == (160, 256), (w0.shape, s0.shape)
        W = ckpt.dequant(w0, s0)
        D = ckpt.dequant(w1, s1) - W
        nD = np.linalg.norm(D)
        u, sv, vt = rsvd(D)
        u1, v1, s_1 = u[:, 0], vt[0], sv[0]
        j = int(np.argmax(np.abs(u1)))  # sign convention: u's largest-|.| entry positive
        if u1[j] < 0:
            u1, v1 = -u1, -v1
        F = s_1 * np.outer(u1, v1)
        res = np.linalg.norm(D - F) / nD
        Y = W + F
        floor = np.linalg.norm(ckpt.dequant(ckpt.requant(Y, s1), s1) - Y) / nD
        scale_up = int(np.sum(s1 > s0))
        scale_dn = int(np.sum(s1 < s0))
        per[L] = dict(sigma=float(s_1), sv1_over_sv2=float(s_1 / sv[1]), rel_D=float(nD / np.linalg.norm(W)),
                      res=float(res), floor=float(floor), ratio=float(res / floor), scale_blocks_up=scale_up,
                      scale_blocks_down=scale_dn)
        print(f"L{L:02d} sigma={s_1:.5f} sv1/sv2={s_1 / sv[1]:.1f} |D|/|W|={nD / np.linalg.norm(W):.4f} "
              f"res/|D|={res:.4f} floor/|D|={floor:.4f} ratio={res / floor:.3f} scales +{scale_up}/-{scale_dn} "
              f"({time.time() - t0:.0f}s)", flush=True)
        sigma[L], U[L], V[L] = s_1, u1, v1
    bad = [L for L in edited if per[L]["ratio"] > FLOOR_MARGIN]
    if bad:
        sys.exit(f"layers {bad}: rank-1 residual above {FLOOR_MARGIN} x the FP8 floor")
    # unit norms in f32
    for L in edited:
        U[L] /= np.linalg.norm(U[L].astype(np.float64))
        V[L] /= np.linalg.norm(V[L].astype(np.float64))
    meta = {
        "variant": "derisked",
        "source": ckpt.BLACKFROST[0],
        "revision": ckpt.BLACKFROST[1],
        "files": {},
        "base": f"{ckpt.STOCK[0]}@{ckpt.STOCK[1]}",
        "tool": "tools/edits/derive_derisked.py",
        "license": "MIT",
        "target": "attn.wo_b",
        "edited_layers": edited,
        "form": "W' = W + sigma u v^T; y += sigma u (v^T x); sign: u's largest-|.| entry positive",
        "per_layer": {str(L): {k: round(v, 6) if isinstance(v, float) else v for k, v in per[L].items()} for L in edited},
        "note": REV_NOTE,
    }
    # the tensors' bytes, by sha256, for provenance
    import hashlib
    for L in edited:
        for c, tag in ((st, "stock"), (bf, "bf")):
            for k in ("weight", "scale"):
                key = f"layers.{L}.attn.wo_b.{k}"
                meta["files"][f"{tag}:{key}"] = hashlib.sha256(c.raw(key)[0]).hexdigest()
    digest = dsedit.write(a.out, dsedit.KIND_RANK1, 40, meta, sigma=sigma, U=U, V=V)
    e = dsedit.read(a.out)
    r = [per[L]["ratio"] for L in edited]
    print(f"wrote {a.out}: {os.path.getsize(a.out)} bytes, fnv1a64 {digest:016x}, sha256 {ckpt.sha256_file(a.out)}, "
          f"sites {dsedit.sites(e)}, residual/floor {min(r):.3f}..{max(r):.3f}")


if __name__ == "__main__":
    main()
