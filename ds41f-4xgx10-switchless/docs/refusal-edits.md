# Selectable refusal edits

One set of stock weights (deepseek-ai/DeepSeek-V4.1-Flash-1214 @ `8108c1f4`) serves three variants, chosen per
request:

| variant | what | edit |
|---|---|---|
| `stock` | the checkpoint as published | none |
| `ablit` | [mrfakename's abliteration](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) @ `3c7192a4` (`abliteration-edit.npz`) | `W' = W − s·QQᵀW` on `layers.N.attn.wo_b` and `layers.N.ffn.shared_experts.w2`, N = 0..39, Q 5120×2 orthonormal (a chat and a think refusal direction), s = 1.6 everywhere |
| `derisked` | [Blackfrost's DERISKED](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) @ `492de513` | `W' = W + σ_N·u_N·v_Nᵀ` on `layers.N.attn.wo_b`, N = 14..37, one rank-1 term per layer (derived from the two checkpoints) |

Each is applied at run time as a low-rank correction to the outputs of the projections it edits, and only on the
rows of the requests that chose it. Stock rows are never written: their bits are the unedited engine's, also in a
step that holds rows of several variants. The files, their provenance and the tools that make and check them are in
[tools/edits/](../tools/edits/README.md); the base model and both releases are MIT.

## The math

- **ablit**, on a projection's output y: `y ← y − s·Q(Qᵀy)`. This is `W'x` exactly (Q orthonormal; the file
  loader refuses a Q whose QᵀQ is not I to 1e-4). The weight-space checkpoint requantised W' to FP8 (with
  stochastic rounding); the run-time form has no requantisation, so it is the edit's exact value on the stock
  weights the engine reads.
- **derisked**, with x the projection's input: `y ← y + σ·u·(vᵀx)`. Each edited layer's change is rank 1 to FP8
  rounding (σ₁/σ₂ = 18–23; the residual of the rank-1 fit is 1.03–1.04× the floor of requantising `W + σuvᵀ`
  under Blackfrost's scales; one basis shared by the layers does not fit). So the run-time form differs from
  Blackfrost's checkpoint by its FP8 requantisation noise: 0.19–0.42 of the edit, in activation space.

Both are linear in what a rank holds, which is what lets the engine apply them without a new collective:

- `wo_b` is split by **input** columns (rank r: columns [2048 r, 2048 r + 2048) at TP=4), so each rank's output
  is a partial that the all-reduce sums. ablit applied to each partial sums to the ablit of the sum
  (`Σ_r (y_r − sQQᵀy_r) = y − sQQᵀy`); derisked's term splits the same way (`Σ_r σu(v_rᵀx_r) = σu(vᵀx)`), each rank
  using its own input slice x_r and the matching slice v_r. Each rank's correction is the weight-space edit of its
  own slice, `W'_r = W_r − sQQᵀW_r` or `W_r + σuv_rᵀ`.
- `shared_experts.w2` is split by input columns too (rank r: intermediate columns [576 r, +576)), but its output
  is summed with the routed experts' inside the MoE kernels. In decode the correction is made from the shared
  expert's own FP8 activations h_r (w2's input, which the up kernel leaves in its workspace):
  `y_r ← y_r − s·Q(P_rᵀh_r)` with `P_r = W2_rᵀQ` (576×2, fp32, computed at load from this rank's dequantised w2).
  In prefill (and wide decode steps through `moe_prefill`) the shared expert's bf16 output is a buffer of its
  own (`shout`), corrected in place before the combine adds it.
- Prefill computes wo_b for a rank's rows with every rank's weight slice (an all-to-all of the inputs), so there
  the ablit projection applies once to the summed output of the rank's rows, and the derisked term per input
  slice k on that slice's partial (or, for the slice summed in a GEMM's epilogue, on the sum).

All corrections are fp32 sums in a fixed order. `tools/edits/check_edits.py` checks every form above against the
weight-space edit on the real dequantised weights (the TP=4 bf16 partials, the shared expert from h with
`P = W2ᵀQ`, the prefill forms): the run-time forms equal the weight-space edit to rounding (fp64: 1e-15;
through the engine's bf16 partials 2.9e-3 against the stock engine's own 2.4e-3).

## Where it applies

The kernels are [engine/kernels/edit.cu](../engine/kernels/edit.cu) (`edit_rows_bf16`: projection and rank-1 on bf16
rows; `edit_shared_h`: the shared expert from h, on the fp32 MoE partial). One CTA per row; a row whose variant has
nothing to do there returns at once. The model's side is [engine/model/edit_step.cu](../engine/model/edit_step.cu)
(tables, rows, debug check) and [engine/model/edits.cpp](../engine/model/edits.cpp) (the file format, `W2ᵀQ`). Hooks,
one line each:

| path | wo_b | shared_experts.w2 |
|---|---|---|
| decode / verify / batch steps, all row counts (`model.cu` `attention`, `ffn`) | `edit_attn_step`: this rank's partial `part`, from its input slice `oq`/`os`, before the all-reduce, whatever the GEMV variant | `edit_shared_step` after `moe` / `moe_routed` (h from `dsk::moe_shared_h`), per group in the exact 8/16-row groups (before the next group reuses the workspace), after `moe_rows` (`moe_rows_shared_h`, the exact wide path); wide `moe_prefill`: `MoePCfg::edit` |
| prefill chunks, CED replay (`prefill.cu`) | `pf_edit_wob` after every wo_b partial GEMM (the TOA slice loops, the fused last slice, the all-to-all path, `local_wob_rs_p`, the AB_FFN deferred slices); `pf_edit_attn_out` on the summed attention output (`boundary_p` for the attention boundary; AB_FFN's half boundaries) | `MoePCfg::edit` / `moe_shared_slice(…, edit)`: `kernels/prefill.cu`, after the shared expert's w2 GEMM, before anything adds `shout` |

Paths without hooks never see an edited row: `prefill_paired` (the 2×cap CED chunk) is split by `prefill()` into
two plain chunks for an edited session; the two-session segmented prefill (`DSGB10_PF_SEGMENT=2`) pairs stock
sessions only (serve.cpp `pair_eligible`); both die if an edit reaches them anyway.

Not edited, by design: DSpark (its layers are `mtp.*`, its input is the main model's hidden state, which carries
the edit; drafts are verified, so only acceptance can move), the certified head and the sampler (after the
layers), Engram (token ids only), the routed experts (neither release edits them).

## Selecting rows

- Every command rank 0 sends carries the variant of the session in each slot (`Cmd::slot_edit`, filled in
  `serve.cpp issue()` from the server's sessions; every rank applies it first, `cmd.cpp apply_ops` →
  `Model::set_slot_edits`). A slot's KV is one session's, so its rows are that session's variant.
- Graph steps read it per row on the device: `StepIn::edit_var[kMaxSess]` (one per session of the step, written by
  every StepIn builder: `next_in`, `launch_batch`, `launch_spec_batch`, `launch_verify_batch`), and row r's
  variant is `edit_var[sess[r]]`, as its sampling is `samp[sess[r]]`. Rows the device lays out (verify steps) are
  covered because `sess[]` is what the device writes for them. Nothing is re-captured: one graph serves every mix.
- Eager prefill calls take their slot's variant (`pf_var`, set at the call's start).
- With no edit file loaded nothing is launched or captured: the graphs are v1.9's. With files loaded, a step
  launches one small kernel per edited site (ablit: 80 per step, derisked: 24) that returns at once for stock
  rows (PDL: it releases the next kernel first, then waits). Its cost is a hardware measurement
  ([refusal-edits-hardware-test.md](refusal-edits-hardware-test.md)).

## Requests, sessions and the cache

- The variant travels in `SUBMIT`'s flags (bits 8..11); `HELLO_ENGINE`'s optional features word says which are
  loaded ([protocol.md](protocol.md#variants-selectable-refusal-edits)). dsfront maps model names to variants
  (`<MODEL_NAME>`: `--default-variant`; any name ending in `-stock`, `-ablit`, `-derisked`), lists the loaded ones in
  `/v1/models` and answers 400 for one not loaded; the engine refuses it as well.
- KV differs between variants from the first edited layer on, so nothing is shared across variants: dsfront's
  session table matches only sessions of the request's variant (and saves it in `--table-file`), and rank 0 drops
  a session whose variant is not the request's and never forks from a base of another variant (`Session::edit`).
  Kept sessions record their variant (index magic `DSGB10S3`), and the run id that keys kept state includes the
  edit files, so a kept session never comes back under another file.

## Loading

`dsgb10_rank --edit-ablit FILE --edit-derisked FILE` (`{rank}` and `~/` as the other paths) on every rank, after the
weights are bound and before any graph is captured. Each rank checks its files (magic, shapes against the model,
payload checksum, Q orthonormal, u and v unit), computes `W2ᵀQ` from its own w2, and all-gathers the files' digest:
rank 0 refuses to start if any rank's differs. The recipe: `EDIT_ABLIT_FILE`, `EDIT_DERISKED_FILE` and
`DEFAULT_VARIANT` in `scripts/config.sh` (`./start.sh` copies the files to every rank's `~/dsgb10/edits/`; they need
`DERISKED=0`).

## Checking

`DSGB10_EDIT_CHECK=1` counts every correction: in graph steps per row (each launch adds 1 to the rows it corrects;
`forward_body` records each row's variant), checked after `wait(n)` against the variant's edited sites (ablit 80,
derisked 24, stock 0); in prefill per (layer, site), checked after the chunk against the layers the chunk ran.
A mismatch stops the rank with the step, row, variant and counts. With ablit loaded it also checks the values that
the decode shared-expert correction reads: after every decode MoE call of a graph step it computes the shared
expert's w2 input again with the prefill GEMM (`moe_shared_h_check`) and compares it, row by row, with the
activations at the workspace offsets `moe_shared_h` / `moe_rows_shared_h` give (relative L2 difference; the two
round differently, so a correct read differs by FP8 rounding: at most 0.072 over 1.2 million (row, layer) pairs on
the hardware run; a read one workspace slot off, built on purpose as a control, differs by 1 and stops the first
step; the tolerance is 0.25). The log line at powers of two reports the largest difference. It synchronises; it is for
the hardware runs.

## Known limits

- Tested on the four Sparks at TP=4 (23 Dec 2026; the runbook has the results). The TP=8 build compiles but has
  not run.
- With the files loaded, stock rows still pass through ablit's 80 launches per step, which return at once. On the
  Sparks this was within the noise (C=16: 263.8 against 264.0 tok/s without files), so the fallback of a second
  graph set for steps with edited rows is not needed. An edited variant's own decode costs 2–5 %, and its prefill
  above 16,384 positions costs 3–6 %.
- `DSGB10_OEA` (lossy batch re-routing, off by default) couples rows of a batch, as it does without edits.
- The TP=3 configuration (`ds41f-3xgx10-switchless`) and altar1 are not changed.
