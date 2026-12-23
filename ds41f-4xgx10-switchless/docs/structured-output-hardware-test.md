# Constrained decoding: the hardware runbook

Everything about constrained decoding ([structured-output.md](structured-output.md)) that needs the four Sparks.
None of it has been run: the device code compiles for `sm_121a` and that is all. Run the steps in order; each command
exits non-zero on failure and prints a summary. Stop at the first failure and keep the logs
(`~/dsgb10/logs/rank.*.log`, the `grammar:` lines in rank 0's).

Paths are from the repository root. The API is assumed at `http://127.0.0.1:8888` (`B` below); set `API_KEY` if the
server wants one. The scripts need `python3` with `jsonschema` (`pip install jsonschema`).

```bash
export B=http://127.0.0.1:8888
```

## 0. Record the baseline on the stock build (before building this branch)

Step 2 checks that unconstrained requests give exactly the tokens of the build without this change, v1.9
(`2d7a274`), so that build's streams must be recorded first, with the settings you will use afterwards (`GRAMMAR`
does not exist there and is ignored).

```bash
git stash -u 2>/dev/null; git checkout 2d7a274
```

```bash
REBUILD=1 ./start-switchless.sh
```

```bash
python3 tools/grammar/hwcheck.py --base $B record --out /tmp/base-v1.9.json
```

`tools/grammar/hwcheck.py` does not exist at `2d7a274`: copy it from this branch first
(`git show <branch>:tools/grammar/hwcheck.py > /tmp/hwcheck.py` and run that copy).

## 1. Build this branch

The build fetches xgrammar v0.2.8 from GitHub at configure time (offline: `-DDSGB10_XGRAMMAR_DIR=<checkout>`), and
compiling it adds a few minutes on first build.

```bash
./stop.sh; git checkout <branch>
```

```bash
REBUILD=1 ./start-switchless.sh
```

Check in rank 0's log: a `grammar: tokenizer ... vocabulary hash ...` line on every rank with the **same hash**, and
`serve: constrained decoding on`. A hash mismatch stops the start by design (a rank has another `tokenizer.json`).

The host tests, on any one Spark (they need no GPU):

```bash
cmake -S ds41f-4xgx10-switchless/engine/grammar -B /tmp/build-grammar && cmake --build /tmp/build-grammar -j 8
```

```bash
DSGB10_TOKENIZER=$HOME/models/hf/DeepSeek-V4.1-Flash-1214/tokenizer.json ctest --test-dir /tmp/build-grammar --output-on-failure
```

The last line of `grammar_tests` prints the compile time of a 30-property schema: the requirement is under 50 ms on
the Grace cores.

## 2. Unconstrained requests are bit-identical to v1.9

```bash
python3 tools/grammar/hwcheck.py --base $B record --out /tmp/new.json
```

```bash
python3 tools/grammar/hwcheck.py compare /tmp/base-v1.9.json /tmp/new.json
```

It covers temperature 0 and temperature 1 with fixed seeds (with and without top-p), thinking on and off, at C=1 and
C=16. If the stock build itself is not reproducible at C=16 under your settings (record it twice to find out), compare
C=1 only and say so. Throughput: run your usual `tools/bench/speed_bench.sh` on both builds; the requirement is at
most 1% lower at C=1 and C=16.

## 3. The sampler's kernels against the CPU reference

Stop the service first (the test takes the ring).

```bash
./stop.sh
```

```bash
ds41f-4xgx10-switchless/engine/comm/run4.sh ds41f-4xgx10-switchless/engine/build/model/mask_tests --cases 2000
```

Every rank prints one line; it must end `PASSED`, with `0 WRONG`, `0 flagged`, `0 disallowed tokens`, ranks `agree`.
`ambiguous` rows are draws the reference itself marks as within 1e-5 of another outcome, where a different `libm`
may legitimately choose otherwise; expect a handful at most out of 16,000 rows. If there are many, look at them
before trusting the rest.

The certified head has no standalone kernel test (it needs the head's weights). It is covered by the engine's own
check, with the mask-aware comparison, during steps 4 to 6:

```bash
GRAMMAR=1 ENGINE_EXTRA_ARGS="--setenv DSGB10_GRAMMAR_CHECK=1 --setenv DSGB10_CERT_CHECK=1 --setenv DSGB10_GRAMMAR_LOG=1" ./start-switchless.sh
```

Merge your usual `ENGINE_EXTRA_ARGS` into that. With `DSGB10_GRAMMAR_CHECK=1` the engine aborts (all ranks) the
moment a sampler or the certified head runs a constrained row without its mask, a step is waited for without masks,
or the ranks' mask hashes differ. With `DSGB10_CERT_CHECK=1` each request's end logs
`cert: ... mismatches N`: **N must be 0** (the certified head picks the exact head's token under a mask, on real
logits).

## 4. The schema suite (every reply valid; the ranks' masks agree)

With the check build from step 3 running:

```bash
python3 tools/grammar/hwcheck.py --base $B schemas
```

42 schemas (nesting to depth 5, arrays with `minItems`/`maxItems`, `enum`/`const`, `anyOf`/`oneOf`, `$ref`/`$defs`
including a recursive one, `additionalProperties`, Unicode and escaped keys, bounded numbers and integers, `required`,
a long string, `pattern` and formats), each at temperature 0 and 1, thinking off and on, streaming and not, through
the OpenAI route, plus once through the Anthropic route, plus `json_object`. Every reply that ends `stop` must
validate. Schemas xgrammar refuses are listed with their HTTP 400 message and do not fail the run, as long as at
least 30 are accepted. A thinking reply without reasoning fails (the grammar cut the reasoning).

## 5. Tools

```bash
python3 tools/grammar/hwcheck.py --base $B tools
```

```bash
python3 tools/validate/toolcheck.py && python3 tools/validate/anthropiccheck.py
```

`required`, named, `parallel_tool_calls` true and false, thinking on and off, streaming and not; `auto` with strict
tools; a round trip with a tool result; Anthropic `any` / `tool` / `disable_parallel_tool_use`. The two existing
scripts must pass unchanged.

## 6. Concurrency, cancels, pause and resume

```bash
python3 tools/grammar/hwcheck.py --base $B concurrency --rounds 6
```

Each round is 16 streams at once: JSON schema, unconstrained, schema with thinking, forced tool; two of the 16 are
cancelled mid-stream. With 16 slots and requests arriving while others decode, runs are paused for prefill and
resumed, which exercises the matcher across commands. To force time slices and sessions losing their slot, repeat
with fewer slots:

```bash
SLOTS=4 BIG_SLOTS=4 ENGINE_EXTRA_ARGS="--setenv DSGB10_GRAMMAR_CHECK=1" ./start-switchless.sh && python3 tools/grammar/hwcheck.py --base $B concurrency --rounds 6
```

Kept-session reuse: `python3 tools/validate/prompt_reuse.py` must still pass, and a second identical constrained
request must report cached prompt tokens (`usage.prompt_tokens_details.cached_tokens`) and still validate.

## 7. Drafts and the certified head change no token

Record constrained streams with everything on, then with drafts and certification off, and compare. Use the normal
build settings (no check flags) for the first recording.

```bash
./start-switchless.sh && python3 tools/grammar/hwcheck.py --base $B record --constrained --out /tmp/c-on.json
```

```bash
ENGINE_EXTRA_ARGS="--no-spec --setenv DSGB10_CERT=0 --setenv DSGB10_COPY=0" COPY_DRAFTS=0 ./start-switchless.sh && python3 tools/grammar/hwcheck.py --base $B record --constrained --out /tmp/c-off.json
```

```bash
python3 tools/grammar/hwcheck.py compare /tmp/c-on.json /tmp/c-off.json
```

If your `ENGINE_EXTRA_ARGS` or `common.sh` set `DSGB10_CERT=1` after these, check rank 0's log for
`cert: rank 0: certified head on`: it must be absent in the second run. Also record with
`--setenv DSGB10_GRAMMAR_FORCE=0` and `=2` and compare each with `/tmp/c-on.json`: jump-forward must not change a
token in either mode.

## 8. Long context

```bash
python3 tools/grammar/hwcheck.py --base $B longctx --tokens 200000
```

A constrained reply after a ~200K-token prompt. Then read the `grammar:` line: the fill-time histogram and
`sampler waits` say whether the fill budget held while the long prefill shared the step.

## 9. Speed

```bash
./start-switchless.sh && python3 tools/grammar/hwcheck.py --base $B speed --n 5
```

It reports whole-request tok/s (prefill and HTTP included), unconstrained JSON against the same prompt under a
schema, at C=1 and C=16, and fails if C=1 constrained is under 85% of unconstrained. The design target is
≥ 128 tok/s at C=1, temperature 0, thinking off; measure it with sparkDash or `tools/bench/bench.py` as the README's
figures are.

Start with `ENGINE_EXTRA_ARGS="--setenv DSGB10_GRAMMAR_LOG=1"` and read rank 0's `grammar:` line after the run:

- `fills ... ms mean, ... max` and `fill ms hist` (edges 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100 ms): the host's
  time per step to fill masks. It must sit well under a step's forward pass;
- `sampler waits X of Y steps (Z us mean)`: steps whose sampler started before the masks were published, and how long
  it spun. X should be near 0;
- `forced N`: tokens offered by jump-forward.

Draft acceptance on constrained streams is in each request's log line (drafts verified / accepted). Compare it for
`DSGB10_GRAMMAR_FORCE=0`, `1` (default) and `2`. Expectation from the unit tests: `1` offers almost nothing on this
vocabulary, `2` offers the forced text of keys and tool markup. If `2` is faster and step 7 showed it changes no
token, it is the setting to ship; if neither helps, set `0`.

If mixed batches slow down: `DSGB10_GRAMMAR_THREADS` (default 3) sizes the fill pool; the threads are not pinned.

## 10. The existing validation

```bash
python3 tools/validate/validate.py $B --model DeepSeek-V4.1-Flash-1214 && python3 tools/validate/prompt_reuse.py && python3 tools/validate/needle.py
```

## What to send back

The summaries of steps 2 to 10, rank 0's `grammar:` and `cert:` lines, the step 9 numbers for the three force modes,
and any abort message from `DSGB10_GRAMMAR_CHECK`.
