# Refusal-edit files (DSEDIT)

The engine serves one set of stock weights (deepseek-ai/DeepSeek-V4.1-Flash-1214 @ `8108c1f4`) and applies, per
request, a low-rank correction to a few projections' outputs ([docs/refusal-edits.md](../../docs/refusal-edits.md)).
This directory holds the tools that make the corrections (small files in the engine's format) from the published
releases, and CPU checks of the run-time math. Python 3 + numpy; `curl` for Hugging Face range reads.

The files themselves are not in git: they are published at
[`nicksdjohnson/DeepSeek-V4.1-Flash-1214-refusal-edits`](https://huggingface.co/nicksdjohnson/DeepSeek-V4.1-Flash-1214-refusal-edits),
pinned by revision in `data/HF_SOURCE` and by SHA-256 in `data/SHA256SUMS`. `./fetch.sh` downloads them into `data/`
(git-ignored) and checks them; `start.sh` runs it on first use when `EDIT_ABLIT_FILE` / `EDIT_DERISKED_FILE` name them.

| variant | file | from | edit |
|---|---|---|---|
| `ablit` | `data/ablit-mrfakename-3c7192a4.dsedit` (42,104 B) | [mrfakename/DeepSeek-V4.1-Flash-1214-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) @ `3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7`, `abliteration-edit.npz` (sha256 `a9260cd2…8e76f4`, = HF's LFS hash) | `y -= s·Q(Qᵀy)` on `layers.N.attn.wo_b` and `layers.N.ffn.shared_experts.w2`, N = 0..39; Q 5120×2 (chat, think), orthonormal as published (QᵀQ−I 7.4e-10); s = 1.6 everywhere |
| `derisked` | `data/derisked-blackfrost-492de513.dsedit` (2,144,288 B) | [Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) @ `492de51351f7e1c579df7a09a947a4c27e98e1e3` against the stock checkpoint | `y += σ·u(vᵀx)` on `layers.N.attn.wo_b`, N = 14..37 (x: wo_b's input); one rank-1 term per layer |

The base model and both releases are MIT (the edit files too). `data/SHA256SUMS` and `data/FNV1A64` (the engine's
digest: FNV-1a 64 of the whole file) list the files; each file's JSON metadata records its source, revision, tool and input hashes.

Blackfrost changed only `layers.14..37.attn.wo_b` (values and 8–748 e8m0 scale blocks per layer, all raised); the
other 16 layers are byte-identical. Each layer's change D = W_bf − W is rank 1 to FP8 rounding: σ₁/σ₂ = 18–23, and
the rank-1 residual ‖D − σuvᵀ‖/‖D‖ = 0.234–0.290 is 1.029–1.041× the floor of requantising W + σuvᵀ under
Blackfrost's scales (what the tool checks; it fails above 1.10×). A basis shared by the layers does not fit. Signs:
u's largest-|·| entry is positive.

Note: the recipe's `scripts/config.sh` pins `HF_REVISION=aa4197369d1c97db667bf5ae2f0cdd40b8489311` for
`DERISKED=1`; Hugging Face rejects it as an invalid revision. Blackfrost's main is `492de513`.

## Format (DSEDIT v1, little-endian)

64-byte header: `magic "DSEDIT01"`, u32 `kind` (1 projection, 2 rank-1), u32 `dim` 5120, u32 `in_dim` (kind 2: 8192,
else 0), u32 `layers` 40, u32 `k` (kind 1: basis columns 1..8, kind 2: 1), u32 `meta_len`, u64 `payload_len`, u64
`payload_fnv` (FNV-1a 64 of the payload), 16 zero bytes. Then `meta_len` bytes of JSON, zero-padded to 8, then
the payload, which ends the file:

- kind 1: f32 `Q[dim][k]` (row-major, orthonormal columns), f32 `scale[layers][2]` (`[L][0]` attn.wo_b, `[L][1]`
  ffn.shared_experts.w2; 0: not edited).
- kind 2: f32 `sigma[layers]` (0: not edited), f32 `U[layers][dim]`, f32 `V[layers][in_dim]` (unit vectors).

`python3 dsedit.py info FILE` prints a file; `dsedit.sites()` is the per-row count of edited sites the engine's
debug check expects (ablit 80, derisked 24).

## Regenerating

```bash
D=/some/scratch/dir    # downloads; run Python that reads them with -I
python3 -I convert_ablit.py --dl $D --out data/ablit-mrfakename-3c7192a4.dsedit
# wo_b weight+scale of 40 layers from both checkpoints by range reads (~2 x 1.7 GB), cached in $D/cache;
# --stock-dir / --bf-dir read local checkpoints instead
python3 -I derive_derisked.py --cache $D/cache --out data/derisked-blackfrost-492de513.dsedit
sha256sum -c data/SHA256SUMS
```

`convert_ablit.py` reproduces the published file byte for byte. `derive_derisked.py` uses a fixed seed; the vectors
can differ from the published ones in their last f32 bits with another BLAS (re-run `check_edits.py`).

## CPU checks

```bash
python3 -I check_edits.py --cache $D/cache [--ref-npz OTHER_DERIVATION.npz]   # ~1 min; exit status = failures
```

On real stock weights (layers 14 and 30 for ablit; the 24 edited layers for derisked), with act-quantised inputs
(e4m3, per-32 ue8m0 scales, as the engine's), the engine's TP=4 arithmetic (input-column splits, bf16 or fp32
partials, fp32 rank-order sums) against the weight-space edits. Last run (2026-12-23, workstation CPU, all PASS):

- ablit, wo_b: run-time vs weight-space edit 8e-16 (fp64); per-rank on bf16 partials: 2.9e-3 against the stock
  engine's own bf16 error of 2.4e-3 (1.22×), the edit being 2–4 % of the output; once on the summed output
  (prefill) 2.9e-3. Qᵀy shrinks to 0.600× (|1 − s|).
- ablit, shared w2: decode form y_r −= s·Q(P_rᵀh_r), P_r = W2_rᵀQ: 5.3e-8 vs weight-space (fp32 noise 4.3e-8);
  prefill form on bf16 shout: 2.3e-3 (stock 1.7e-3).
- derisked: ‖Wx + σu(vᵀx) − W_bf x‖ / ‖W_bf x − Wx‖ = 0.19–0.42 (FP8 requantisation noise in Blackfrost's
  weights); the four rank slices' vᵣᵀxᵣ sum to vᵀx (1e-16); TP=4 partials 2.85e-3 and the prefill fused-slice form
  3.1e-3 against stock 2.4e-3.
- file round trips, corruption detection, site counts 80 / 24; the derisked file matches an independent
  derivation (|cos| 1.000000 for every u and v).
