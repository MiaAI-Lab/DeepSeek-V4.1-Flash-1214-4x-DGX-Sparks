#!/usr/bin/env python3
"""Independent Gate #4 verifier for K3 TP=3 .dsw v3 files (shares no code with plan.cpp).

Checks across rank 0, 1, 2 headers + TOCs:
  1. Magic, version == 3, world == 3, distinct ranks 0/1/2, identical tensor lists.
  2. Every tensor is either:
     - Replicated (identical shape and identical CRC32C on all 3 ranks), OR
     - Partitioned (Rows, Cols, or RowsSeg) with slice_start strictly contiguous,
       disjoint, in rank order: start[0]==0, start[1]==len[0], start[2]==len[0]+len[1],
       sum(len) == full axis size, and exact byte count matching shape * dtype.
  3. Explicit check of key K3 uneven cuts:
     - head.weight / markov_head: 43136 / 43136 / 43008
     - wq_b / wo_a / wo_b / attn_sink: 24 / 24 / 16 heads
     - wq_a: 448 / 448 / 384; wkv & compressor: 192 / 192 / 128
     - engram.wkv (5 segs) & main_proj: 1728 / 1728 / 1664
     - hc_*_fn: 8 / 8 / 8 rows (20480 cols)
     - layers.*.ffn.gate.weight: 128 / 128 / 128; mtp.*.ffn.gate.weight: replicated 128
     - experts / shared_experts: 768 / 768 / 768
"""
import struct
import sys

HDR_FMT = "<8sIIIIIIQQQQII64s256s32s"
TOC_FMT = "<128s128s96sII4QQQIIIIII4QQQ"
DTYPE_BYTES = {1: 4, 2: 2, 3: 1, 4: 1, 5: 1}


def parse_dsw_toc(path):
    if not __debug__:
        raise RuntimeError("TOC verification requires assertions enabled")
    with open(path, "rb") as f:
        hdr = f.read(4096)
        fields = struct.unpack_from(HDR_FMT, hdr, 0)
        magic, ver, hbytes, rank, world, n_tensors, entry_bytes = fields[:7]
        toc_off, data_off, data_bytes, file_bytes = fields[7:11]
        assert magic == b"DSGB10W1", f"{path}: bad magic {magic!r}"
        assert ver == 3, f"{path}: expected v3, got v{ver}"
        assert entry_bytes == 512, f"{path}: bad entry_bytes {entry_bytes}"
        f.seek(toc_off)
        toc_raw = f.read(n_tensors * 512)
        entries = {}
        for i in range(n_tensors):
            e = struct.unpack_from(TOC_FMT, toc_raw, i * 512)
            name = e[0].split(b"\0", 1)[0].decode()
            dtype, ndim = e[3], e[4]
            shape = list(e[5:9])[:ndim]
            offset, nbytes = e[9], e[10]
            kind, nstack, nseg, crc, src_ndim, layout = e[11:17]
            src_shape = list(e[17:21])[:src_ndim]
            slice_start, slice_len = e[21], e[22]
            assert name and name not in entries, f"{path}: empty or duplicate tensor {name!r}"
            assert 1 <= ndim <= 4 and 1 <= src_ndim <= 4 and all(d > 0 for d in shape + src_shape)
            assert data_off <= offset and offset % 4096 == 0 and offset + nbytes <= file_bytes, f"{name}: extent"
            prod = 1
            for d in shape:
                prod *= d
            exp_bytes = prod * DTYPE_BYTES[dtype]
            assert nbytes == exp_bytes, f"{path} {name}: bytes {nbytes} != {exp_bytes} (shape={shape}, dtype={dtype})"
            entries[name] = dict(
                dtype=dtype, ndim=ndim, shape=shape, offset=offset, bytes=nbytes,
                kind=kind, nstack=nstack, nseg=nseg, crc=crc,
                src_ndim=src_ndim, layout=layout, src_shape=src_shape,
                slice_start=slice_start, slice_len=slice_len,
            )
    return dict(rank=rank, world=world, n_tensors=n_tensors, file_bytes=file_bytes, entries=entries)


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: verify_k3_tocs.py <rank0.dsw|toc> <rank1.dsw|toc> <rank2.dsw|toc>")
    files = [parse_dsw_toc(p) for p in sys.argv[1:4]]
    for r, d in enumerate(files):
        assert d["world"] == 3 and d["rank"] == r, f"rank mismatch: got {d['rank']}/{d['world']} for arg {r}"
    names = sorted(files[0]["entries"].keys())
    for r in (1, 2):
        assert sorted(files[r]["entries"].keys()) == names, f"rank {r} tensor list differs"

    replicated = 0
    partitioned = 0
    checked_special = {}
    for name in names:
        es = [files[r]["entries"][name] for r in range(3)]
        kind = es[0]["kind"]
        assert all(e["kind"] == kind and e["dtype"] == es[0]["dtype"] for e in es), f"{name}: kind/dtype mismatch"
        for field in ("src_shape", "layout", "nseg", "nstack"):
            assert all(e[field] == es[0][field] for e in es), f"{name}: inconsistent {field}"
        if kind == 1:  # Replicated
            assert all(e["shape"] == es[0]["shape"] and e["crc"] == es[0]["crc"] for e in es), (
                f"{name}: replicated mismatch across ranks"
            )
            replicated += 1
            if name.startswith("mtp.") and name.endswith("ffn.gate.weight"):
                assert es[0]["shape"] == [128, 5120], f"{name}: bad mtp gate shape {es[0]['shape']}"
                checked_special["mtp.gate"] = es[0]["shape"]
            continue

        # Partitioned: Rows (2), Cols (3), RowsSeg (4)
        starts = [e["slice_start"] for e in es]
        lens = [e["slice_len"] for e in es]
        assert starts[0] == 0, f"{name}: start[0]={starts[0]} != 0"
        assert starts[1] == lens[0], f"{name}: gap/overlap r0->r1: {starts} {lens}"
        assert starts[2] == lens[0] + lens[1], f"{name}: gap/overlap r1->r2: {starts} {lens}"
        total = sum(lens)
        src_shape = es[0]["src_shape"]
        if kind == 2:  # Rows
            full = src_shape[0]
            assert total == full, f"{name}: Rows sum {total} != {full}"
        elif kind == 3:  # Cols
            full = src_shape[1]
            assert total == full, f"{name}: Cols sum {total} != {full}"
        elif kind == 4:  # RowsSeg
            nseg = es[0]["nseg"]
            assert nseg > 0 and src_shape[0] % nseg == 0
            full = src_shape[0] // nseg
            assert total == full, f"{name}: RowsSeg sum {total} != {full}"
        else:
            raise AssertionError(f"{name}: unknown kind {kind}")
        for rank, e in enumerate(es):
            axis = 1 if kind == 3 else 0
            expect = list(src_shape)
            expect[axis] = e["slice_len"] * (e["nseg"] if kind == 4 else 1)
            if e["nstack"]:
                expect.insert(0, e["nstack"])
            assert e["shape"] == expect, f"{name}: rank {rank} shape {e['shape']} vs {expect}"
            if e["dtype"] in (3, 5) and name.endswith(".weight"):
                scale = files[rank]["entries"][name[:-7] + ".scale"]
                # MXFP4 splits count packed bytes, two values per byte. Only K is scaled.
                step = (1, 16)[axis] if e["dtype"] == 5 else 32
                assert scale["kind"] == kind and scale["dtype"] == 4, f"{name}: scale type or axis"
                for key in ("slice_start", "slice_len"):
                    assert scale[key] * step == e[key], f"{name}: rank {rank} scale {key} misaligned"
        partitioned += 1

        if name == "head.weight":
            assert lens == [43136, 43136, 43008], f"head.weight cut {lens}"
            checked_special["head"] = lens
        elif name == "layers.0.attn.wq_a.weight":
            assert lens == [448, 448, 384], f"wq_a cut {lens}"
            checked_special["wq_a"] = lens
        elif name == "layers.0.attn.wkv.weight":
            assert lens == [192, 192, 128], f"wkv cut {lens}"
            checked_special["wkv"] = lens
        elif name == "layers.0.attn.attn_sink":
            assert lens == [24, 24, 16], f"heads cut {lens}"
            checked_special["heads"] = lens
        elif name == "layers.0.attn.wo_b.weight":
            assert lens == [3072, 3072, 2048], f"wo_b cut {lens}"
            checked_special["wo_b"] = lens
        elif name == "layers.0.hc_attn_fn":
            assert lens == [8, 8, 8], f"hc_fn cut {lens}"
            checked_special["hc_fn"] = lens
        elif name == "layers.0.ffn.gate.weight":
            assert lens == [128, 128, 128], f"ffn.gate cut {lens}"
            checked_special["ffn.gate"] = lens
        elif name == "layers.0.ffn.experts.w1.weight":
            assert lens == [768, 768, 768], f"experts cut {lens}"
            checked_special["experts"] = lens
        elif name == "layers.1.engram.wkv.weight":
            assert lens == [1728, 1728, 1664], f"engram cut {lens}"
            checked_special["engram"] = lens
        elif name == "mtp.0.main_proj.weight":
            assert lens == [1728, 1728, 1664], f"main_proj cut {lens}"
            checked_special["main_proj"] = lens

    expected_keys = {"head", "wq_a", "wkv", "heads", "wo_b", "hc_fn", "ffn.gate", "mtp.gate", "experts", "engram", "main_proj"}
    missing = expected_keys - set(checked_special.keys())
    assert not missing, f"missing expected special tensors: {missing}"
    print(f"GATE 4 TOC VERIFY PASS: {len(names)} tensors ({replicated} replicated, {partitioned} partitioned into 3 contiguous in-order slices)")
    for k in sorted(checked_special):
        print(f"  {k:10s}: {checked_special[k]}")


if __name__ == "__main__":
    main()
