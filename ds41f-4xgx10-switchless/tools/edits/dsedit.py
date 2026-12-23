#!/usr/bin/env python3
"""DSEDIT v1: the run-time refusal-edit files dsgb10_rank loads (--edit-ablit, --edit-derisked).

Little-endian. A 64-byte header, UTF-8 JSON metadata padded to 8 bytes, then the payload:

  0  char magic[8] = b"DSEDIT01"
  8  u32  kind         1 = subspace projection, 2 = per-layer rank-1
 12  u32  dim          5120
 16  u32  in_dim       kind 2: 8192 (attn.wo_b input); kind 1: 0
 20  u32  layers       40
 24  u32  k            kind 1: basis columns (1..8); kind 2: 1
 28  u32  meta_len     JSON bytes after the header (padding to 8 not counted)
 32  u64  payload_len
 40  u64  payload_fnv  FNV-1a 64 of the payload
 48  u8   reserved[16] = 0

kind 1: f32 Q[dim][k] (orthonormal columns), f32 scale[layers][2] ([L][0] attn.wo_b, [L][1] ffn.shared_experts.w2);
        y -= s * Q (Q^T y) on that projection's output.
kind 2: f32 sigma[layers], f32 U[layers][dim], f32 V[layers][in_dim]; y += sigma u (v^T x) on attn.wo_b (x its input).
The engine's digest of a file is FNV-1a 64 of all its bytes.

  python3 dsedit.py info FILE
"""
import json, struct, sys

import numpy as np

MAGIC = b"DSEDIT01"
HDR = struct.Struct("<8sIIIIIIQQ16s")
assert HDR.size == 64
KIND_PROJ, KIND_RANK1 = 1, 2
FNV_BASIS, FNV_PRIME = 0xCBF29CE484222325, 0x100000001B3


def fnv1a64(b, h=FNV_BASIS):
    """FNV-1a 64 over bytes (~1 s per MB in pure Python; the files are a few MB at most)."""
    mask = (1 << 64) - 1
    for x in memoryview(b).cast("B"):
        h = ((h ^ x) * FNV_PRIME) & mask
    return h


_fnv = fnv1a64


def write(path, kind, layers, meta, Q=None, scale=None, sigma=None, U=None, V=None):
    dim = 5120
    if kind == KIND_PROJ:
        Q = np.ascontiguousarray(Q, np.float32)
        scale = np.ascontiguousarray(scale, np.float32)
        dim, k = Q.shape
        assert 1 <= k <= 8 and scale.shape == (layers, 2)
        in_dim = 0
        payload = Q.tobytes() + scale.tobytes()
        assert len(payload) == 4 * (dim * k + 2 * layers)
    elif kind == KIND_RANK1:
        sigma = np.ascontiguousarray(sigma, np.float32)
        U = np.ascontiguousarray(U, np.float32)
        V = np.ascontiguousarray(V, np.float32)
        assert sigma.shape == (layers,) and U.shape[0] == layers and V.shape[0] == layers
        dim, in_dim, k = U.shape[1], V.shape[1], 1
        payload = sigma.tobytes() + U.tobytes() + V.tobytes()
        assert len(payload) == 4 * (layers + layers * dim + layers * in_dim)
    else:
        raise ValueError(kind)
    mj = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    pad = (-len(mj)) % 8
    hdr = HDR.pack(MAGIC, kind, dim, in_dim, layers, k, len(mj), len(payload), _fnv(payload), bytes(16))
    data = hdr + mj + bytes(pad) + payload
    with open(path, "wb") as f:
        f.write(data)
    return _fnv(data)


class EditFile:
    pass


def read(path, check=True):
    data = open(path, "rb").read()
    if len(data) < 64:
        raise ValueError(f"{path}: short file")
    magic, kind, dim, in_dim, layers, k, meta_len, plen, pfnv, res = HDR.unpack_from(data)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    if res != bytes(16):
        raise ValueError(f"{path}: reserved bytes not zero")
    off = 64 + meta_len + ((-meta_len) % 8)
    if off + plen != len(data):
        raise ValueError(f"{path}: size {len(data)} != {off} + {plen}")
    payload = data[off:]
    if check and _fnv(payload) != pfnv:
        raise ValueError(f"{path}: payload FNV mismatch")
    e = EditFile()
    e.kind, e.dim, e.in_dim, e.layers, e.k = kind, dim, in_dim, layers, k
    e.meta = json.loads(data[64:64 + meta_len].decode())
    e.payload_fnv = pfnv
    e.digest = _fnv(data) if check else None
    f = np.frombuffer(payload, np.float32)
    if kind == KIND_PROJ:
        if in_dim != 0 or not 1 <= k <= 8 or plen != 4 * (dim * k + 2 * layers):
            raise ValueError(f"{path}: bad kind-1 header")
        e.Q = f[:dim * k].reshape(dim, k)
        e.scale = f[dim * k:].reshape(layers, 2)
        if check:
            err = np.abs(e.Q.astype(np.float64).T @ e.Q - np.eye(k)).max()
            if err > 1e-5:
                raise ValueError(f"{path}: Q not orthonormal ({err:.2e})")
            e.q_err = float(err)
    elif kind == KIND_RANK1:
        if k != 1 or plen != 4 * (layers + layers * dim + layers * in_dim):
            raise ValueError(f"{path}: bad kind-2 header")
        e.sigma = f[:layers]
        e.U = f[layers:layers + layers * dim].reshape(layers, dim)
        e.V = f[layers + layers * dim:].reshape(layers, in_dim)
        if check:
            for L in range(layers):
                if e.sigma[L] != 0:
                    for nm, x in (("U", e.U[L]), ("V", e.V[L])):
                        n = np.linalg.norm(x.astype(np.float64))
                        if abs(n - 1) > 1e-5:
                            raise ValueError(f"{path}: {nm}[{L}] norm {n}")
                elif np.any(e.U[L]) or np.any(e.V[L]):
                    raise ValueError(f"{path}: layer {L} has sigma 0 but nonzero vectors")
    else:
        raise ValueError(f"{path}: unknown kind {kind}")
    return e


def sites(e):
    """Edited (layer, projection) sites: what the engine's debug check expects per row and step."""
    if e.kind == KIND_PROJ:
        return int(np.count_nonzero(e.scale[:, 0]) + np.count_nonzero(e.scale[:, 1]))
    return int(np.count_nonzero(e.sigma))


def info(path):
    e = read(path)
    print(f"file      {path}")
    print(f"digest    fnv1a64 {e.digest:016x}  (payload {e.payload_fnv:016x})")
    print(f"kind      {e.kind} ({'projection' if e.kind == 1 else 'rank-1'})  dim {e.dim}  in_dim {e.in_dim}  "
          f"layers {e.layers}  k {e.k}")
    print("meta      " + json.dumps(e.meta, sort_keys=True, indent=1).replace("\n", "\n          "))
    print(f"sites     {sites(e)}")
    if e.kind == KIND_PROJ:
        print(f"Q^TQ-I    {e.q_err:.2e}")
        for L in range(e.layers):
            print(f"  L{L:02d}  attn.wo_b s={e.scale[L, 0]:.4g}  shared_experts.w2 s={e.scale[L, 1]:.4g}")
    else:
        for L in range(e.layers):
            if e.sigma[L]:
                print(f"  L{L:02d}  sigma={e.sigma[L]:.6g}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "info":
        info(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)
