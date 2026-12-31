"""Tensor reads from a safetensors checkpoint, local or on Hugging Face (HTTP range reads with curl), and the
checkpoint's FP8 format (e4m3fn values, e8m0 scales per 32 x 32 block). Python 3 + numpy only."""
import hashlib, json, os, struct, subprocess

import numpy as np

UA = "Mozilla/5.0 (generic)"
STOCK = ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe")
BLACKFROST = ("Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8", "492de51351f7e1c579df7a09a947a4c27e98e1e3")
MRFAKENAME = ("mrfakename/DeepSeek-V4.1-Flash-1214-abliterated", "3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7")


def hf_url(repo, name):
    return f"https://huggingface.co/{repo[0]}/resolve/{repo[1]}/{name}"


def curl(url, a=None, b=None, out=None):
    cmd = ["curl", "-sfL", "--retry", "5", "-A", UA]
    if a is not None:
        cmd += ["-r", f"{a}-{b}"]
    cmd += [url] + (["-o", out] if out else [])
    r = subprocess.run(cmd, check=True, capture_output=not out)
    return None if out else r.stdout


def hf_lfs_sha256(repo, name):
    """The LFS sha256 HF reports for a file (x-linked-etag), or None."""
    r = subprocess.run(["curl", "-sfI", "-A", UA, hf_url(repo, name)], check=True, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.lower().startswith("x-linked-etag:"):
            return line.split(":", 1)[1].strip().strip('"')
    return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Checkpoint:
    """layers.* tensors of a sharded safetensors checkpoint: `src` is a local directory or an (repo, revision)."""

    def __init__(self, src, cache=None, tag="ckpt"):
        self.src, self.cache, self.tag = src, cache, tag
        self._hdr = {}
        self.index = json.loads(self._read("model.safetensors.index.json"))["weight_map"]

    def _read(self, name, a=None, b=None):
        if isinstance(self.src, str):
            with open(os.path.join(self.src, name), "rb") as f:
                if a is None:
                    return f.read()
                f.seek(a)
                return f.read(b - a + 1)
        return curl(hf_url(self.src, name), a, b)

    def header(self, shard):
        if shard not in self._hdr:
            n = struct.unpack("<Q", self._read(shard, 0, 7))[0]
            self._hdr[shard] = (8 + n, json.loads(self._read(shard, 8, 8 + n - 1)))
        return self._hdr[shard]

    def raw(self, key):
        """(bytes, dtype, shape) of a tensor; cached as <cache>/<tag>.<key>.bin when a cache is given."""
        cp = os.path.join(self.cache, f"{self.tag}.{key}.bin") if self.cache else None
        if cp and os.path.exists(cp) and os.path.exists(cp + ".json"):
            m = json.load(open(cp + ".json"))
            b = open(cp, "rb").read()
            if len(b) == int(np.prod(m["shape"])):
                return b, m["dtype"], m["shape"]
        shard = self.index[key]
        base, h = self.header(shard)
        m = h[key]
        a, e = m["data_offsets"]
        b = self._read(shard, base + a, base + e - 1)
        assert len(b) == e - a, key
        if cp:
            os.makedirs(self.cache, exist_ok=True)
            open(cp, "wb").write(b)
            json.dump({"dtype": m["dtype"], "shape": m["shape"]}, open(cp + ".json", "w"))
        return b, m["dtype"], m["shape"]

    def fp8(self, prefix):
        """(e4m3 codes [N][K] uint8, e8m0 scales [N/32][K/32] uint8) of `prefix`.weight / .scale."""
        w, dw, sw = self.raw(prefix + ".weight")
        s, ds, ss = self.raw(prefix + ".scale")
        assert dw == "F8_E4M3" and ds == "F8_E8M0", (prefix, dw, ds)
        return np.frombuffer(w, np.uint8).reshape(sw), np.frombuffer(s, np.uint8).reshape(ss)


def e4m3_lut():
    v = np.zeros(256, np.float64)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 15 and m == 7:
            v[b] = np.nan
        elif e == 0:
            v[b] = s * (m / 8) * 2.0 ** -6
        else:
            v[b] = s * (1 + m / 8) * 2.0 ** (e - 7)
    return v


LUT = e4m3_lut()
POS = LUT[:127]  # the positive finite codes 0..126, ascending
assert np.all(np.diff(POS) > 0)


def e8m0(b):
    b = np.asarray(b).astype(np.float64)
    assert not np.any(b == 255)
    return 2.0 ** (b - 127)


def block_scale(shape, s):
    br, bc = shape[0] // s.shape[0], shape[1] // s.shape[1]
    return np.repeat(np.repeat(e8m0(s), br, 0), bc, 1)


def dequant(w, s):
    x = LUT[w]
    assert not np.isnan(x).any()
    return x * block_scale(w.shape, s)


def quant_codes(y):
    """|y| (already divided by its scale) -> e4m3fn codes, round to nearest even, saturating at 448."""
    a = np.minimum(np.abs(y), 448.0)
    hi = np.clip(np.searchsorted(POS, a), 1, 126)
    lo = hi - 1
    dl, dh = a - POS[lo], POS[hi] - a
    code = np.where(dh < dl, hi, np.where(dl < dh, lo, np.where(hi % 2 == 0, hi, lo)))
    code = np.where(a <= 0, 0, code).astype(np.uint8) | np.where(y < 0, 0x80, 0).astype(np.uint8)
    return np.where(code == 0x80, 0, code).astype(np.uint8)


def requant(x, s):
    """float64 -> e4m3fn codes under given e8m0 block scales (round to nearest even; -0 -> +0)."""
    return quant_codes(x / block_scale(x.shape, s))


def act_quant(x):
    """The engine's activation quantisation (kernels/common.cuh act_scale_byte / quant_e4m3) of rows x [..][K]
    in per-32 blocks: scale 2^ceil(log2(max(amax, 1e-4) / 448)) -> (codes uint8, scale bytes uint8, dequantised)."""
    x = np.asarray(x, np.float64)
    sh = x.shape
    xb = x.reshape(-1, sh[-1] // 32, 32)
    amax = np.maximum(np.abs(xb).max(-1), 1e-4).astype(np.float32) / np.float32(448.0)
    bits = amax.view(np.uint32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)
    sc = 2.0 ** (e.astype(np.float64) - 127)
    codes = quant_codes(xb / sc[..., None])
    deq = LUT[codes] * sc[..., None]
    return codes.reshape(sh), e.astype(np.uint8).reshape(sh[:-1] + (sh[-1] // 32,)), deq.reshape(sh)


def bf16(x):
    """Round float64/32 to bf16 (nearest even), returned as float64."""
    f = np.asarray(x, np.float32)
    u = f.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


def f32(x):
    return np.asarray(x, np.float32).astype(np.float64)
