#!/usr/bin/env python3
"""mrfakename's abliteration (DeepSeek-V4.1-Flash-1214-abliterated, abliteration-edit.npz) -> a DSEDIT kind-1 file.

The npz holds the refusal subspace basis Q (5120 x k, a chat and a think direction) and the per-layer strengths
scales[layer, (attn, mlp)]; the release's weight edit is W' = W - s Q Q^T W on layers.N.attn.wo_b ('attn') and
layers.N.ffn.shared_experts.w2 ('mlp', per the model card), N = 0..39. At run time: y -= s Q (Q^T y) on those
projections' outputs. Q must be orthonormal; if it is not (within 1e-5) it is replaced by an orthonormal basis of
its span (QR), which leaves the projector Q (Q^T Q)^-1 Q^T unchanged.

  python3 -I convert_ablit.py [--npz PATH] [--dl DIR] --out FILE
Without --npz the file is fetched from HF at the pinned revision and its sha256 checked against HF's LFS hash.
"""
import argparse, io, os, sys, zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, dsedit  # noqa: E402

NPZ = "abliteration-edit.npz"
KNOWN_SHA = "a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4"


def load_npz(path):
    # allow_pickle stays off: the string arrays are fixed-width unicode, plain npy
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", help="a local abliteration-edit.npz (else fetched from HF)")
    ap.add_argument("--dl", default=".", help="directory for the download")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = ckpt.MRFAKENAME
    path = a.npz
    lfs = ckpt.hf_lfs_sha256(repo, NPZ)
    if not path:
        os.makedirs(a.dl, exist_ok=True)
        path = os.path.join(a.dl, NPZ)
        ckpt.curl(ckpt.hf_url(repo, NPZ), out=path)
    sha = ckpt.sha256_file(path)
    print(f"{path}: sha256 {sha}; HF LFS {lfs}")
    if lfs and sha != lfs:
        sys.exit(f"sha256 mismatch with HF's LFS hash at {repo[1]}")
    if sha != KNOWN_SHA:
        print(f"note: sha256 differs from the one this tool was written against ({KNOWN_SHA})")
    z = load_npz(path)
    for k, v in z.items():
        print(f"  {k}: {v.shape} {v.dtype}" + (f" {v.tolist()}" if v.dtype.kind in "U" else ""))
    Q = z["Q"].astype(np.float64)
    scales = z["scales"].astype(np.float64)
    comps = [str(c) for c in z["comps"]]
    if comps != ["attn", "mlp"]:
        sys.exit(f"comps {comps}: expected ['attn', 'mlp'] (attn.wo_b, ffn.shared_experts.w2)")
    dim, k = Q.shape
    if dim != 5120 or not 1 <= k <= 8 or scales.shape != (40, 2):
        sys.exit(f"unexpected shapes Q {Q.shape} scales {scales.shape}")
    err = float(np.abs(Q.T @ Q - np.eye(k)).max())
    print(f"  Q^T Q - I: max |.| {err:.3e}")
    orth = "as published"
    if err > 1e-5:
        Qo, R = np.linalg.qr(Q)
        Q = Qo
        orth = f"replaced by QR basis of its span (published Q^TQ-I {err:.3e})"
    # the f32 rounding of an orthonormal Q: re-check what the engine will see
    Q32 = Q.astype(np.float32)
    err32 = float(np.abs(Q32.astype(np.float64).T @ Q32.astype(np.float64) - np.eye(k)).max())
    meta = {
        "variant": "ablit",
        "source": repo[0],
        "revision": repo[1],
        "files": {NPZ: sha},
        "base": f"{ckpt.STOCK[0]}@{ckpt.STOCK[1]}",
        "tool": "tools/edits/convert_ablit.py",
        "license": "MIT",
        "targets": ["attn.wo_b", "ffn.shared_experts.w2"],
        "families": [str(f) for f in z.get("families", [])],
        "params": str(z["params"]) if "params" in z else "",
        "q_orthonormal": orth,
        "q_err_f32": err32,
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
    }
    digest = dsedit.write(a.out, dsedit.KIND_PROJ, 40, meta, Q=Q32, scale=scales.astype(np.float32))
    e = dsedit.read(a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out)} bytes, fnv1a64 {digest:016x}, sha256 {ckpt.sha256_file(a.out)}, "
          f"sites {dsedit.sites(e)}, Q^TQ-I (f32) {err32:.2e}")


if __name__ == "__main__":
    main()
