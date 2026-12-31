# Structured output and forced tool calls (constrained decoding)

The engine can hold a reply to a grammar: a JSON schema, any JSON object, a forced tool call, a regex or an EBNF
grammar. The constraint is a mask applied inside the sampler on every rank. It is lossless (the reply is drawn from
the model's own distribution restricted to what the grammar allows), and it keeps speculative drafting and the
certified head on.

**Status.** Everything here was written without access to the four Sparks. The host side (grammar subsystem, matcher,
walk, cache, protocol, front-end) is tested on CPU; the device side (sampler, certified head, graphs) compiles for
`sm_121a` under CUDA 13.0 and has **not run**. [structured-output-hardware-test.md](structured-output-hardware-test.md)
is the runbook that closes that gap; nothing below about speed is measured.

## What a client can ask for

OpenAI `POST /v1/chat/completions`:

| Request | Reply |
|---|---|
| `response_format: {"type": "json_schema", "json_schema": {"name", "schema", "strict"}}` | a JSON document that validates against `schema`. `strict: false` is enforced the same |
| `response_format: {"type": "json_object"}` | any JSON object |
| `response_format: {"type": "regex", "regex": "..."}`, `{"type": "grammar", "grammar": "<EBNF>"}` | text matching it (extensions; xgrammar's regex and EBNF dialects) |
| `tool_choice: "required"` | one or more calls to the request's `tools`, each call's arguments valid for that tool's `parameters` |
| `tool_choice: {"type": "function", "function": {"name": X}}` | a call to X |
| `parallel_tool_calls: false` with either | exactly one call |
| `tool_choice: "auto"` with a tool marked `strict: true` | free text is unconstrained; once the reply opens a DSML call block, the tool names and arguments are held to the tools' schemas |
| `response_format` JSON together with `tools` on `auto` | either the JSON document or a call block |
| `tool_choice: "none"` (with or without tools) and no `response_format` | free text that cannot open a call: a regex of any text, under which `｜DSML｜`, like every special token, is never sampled. The tools stay in the prompt, so the prefix is the one `auto` reuses. Sent only to an engine that takes grammars, never refused; on another the reply is free and the parser drops a call, as before |
| `response_format: {"type": "text"}`, or none; `tool_choice: "auto"` without strict tools | unconstrained, as before, bit for bit |

Anthropic `POST /v1/messages`: `tool_choice: {"type": "any"}` is `required`, `{"type": "tool", "name": X}` is the
named form, `disable_parallel_tool_use: true` is `parallel_tool_calls: false`, and `output_config.format` of type
`json_schema` is the JSON-schema form ([anthropic.md](anthropic.md)).

Streaming is unchanged: tokens go out as they are produced.

**Thinking.** With thinking on, the reasoning between `<think>` and `</think>` is unconstrained and the grammar
starts at the first token after `</think>`. The grammar never forces `</think>`: the model ends its reasoning when it
does. With thinking off the grammar applies from the first generated token.

**The schema is also in the prompt.** `response_format` is pasted into the system message as DeepSeek's encoding
intends (a system message is made if the request has none), so the model knows the shape it is being held to. This
path existed in `encoding.rs` but was unreachable before.

**Ends and errors.**

| What happened | What the client sees |
|---|---|
| The grammar completed and the model stopped | `finish_reason: "stop"` (or `"tool_calls"`) |
| `max_tokens` came first | `finish_reason: "length"`: the text is a valid prefix, not a complete document |
| xgrammar cannot compile the schema | HTTP 400 `invalid_request_error`, the message names what is unsupported (also for `stream: true`: nothing is sent before the engine's first frame) |
| The engine has no grammar support (`GRAMMAR=0`, or an older engine) | HTTP 400 `structured output not supported by this engine build`. A constraint is never silently dropped |
| The grammar reached a state that allows no token, or the matcher rejected a sampled token (neither can happen with a correct grammar and engine) | `finish_reason: "error"` (Anthropic: an `api_error`), logged on rank 0 with the reason. The tokens already sent are valid; the offending token is never sent |

A reply that ends with `stop` is always valid. There is no path that returns malformed output as a success.

**Limits.**
- JSON-schema support is xgrammar v0.2.8's. Keywords it cannot express are refused with HTTP 400 rather than ignored.
  That includes the keywords xgrammar accepts but does **not enforce** (probed against v0.2.8; the engine refuses
  them itself, by name, in response schemas and in tool parameter schemas): `not`, `if` / `then` / `else`, `allOf`
  with more than one schema, `uniqueItems: true`, `dependentRequired`, `dependentSchemas`, a `format` other than
  `date`, `time`, `date-time`, `email`, `uuid`, `ipv4`, `ipv6`, `hostname`, `uri`, `uri-reference`, `uri-template`,
  `duration`, `json-pointer`, `relative-json-pointer`, and `pattern` or `format` combined with `minLength` /
  `maxLength`. Tool schemas in the wild use some of these (`uniqueItems`, free-form `format`), so a forced tool
  choice over such a tool is a 400 until the keyword is removed.
- **Known gap:** `oneOf` whose branches overlap is enforced as `anyOf` (xgrammar cannot express "exactly one" and the
  engine cannot tell overlap from outside). A reply can then match two branches and fail a strict `oneOf` validator.
- The pinned xgrammar carries one fix, applied at configure time: JSON strings with `minLength` / `maxLength` were
  generated from a character class that admitted raw control characters (a tab inside a string: not JSON). Found by
  the mock end-to-end run; present upstream in v0.2.8 and v0.2.9.
- Whitespace between JSON tokens is free up to 32 characters in a row.
- Under a grammar no special token can be sampled (`<think>`, role markers, ...), not even inside a string. Tool-call
  grammars see `｜DSML｜` as text and exclude every ordinary token that would spell a `｜` in plain characters.
- Top logprobs of a constrained token list only allowed tokens (fewer than `top_logprobs` when the grammar allows fewer).
- Requests with `logprobs`, like before, do not take the certified head.
- A constrained request's tokens are not published early by `DSGB10_VERIFIED_PUBLISH`: they go out after the matcher
  has taken them.
- The TP=3 recipe has no grammar support (its engine is a separate tree); TP=8 builds from this tree and compiles,
  untested.

## Sampling under a mask

For a constrained row, in this order:

1. logits → temperature;
2. **mask**: tokens the grammar does not allow leave the candidate set;
3. top-k, then top-p, over the **allowed** tokens only;
4. the draw: greedy argmax (ties to the lowest id), or Gumbel-max / one uniform with the unmasked sampler's
   (seed, position) noise.

This is xgrammar's, vLLM's and SGLang's order (mask before truncation). The token is a draw from the model's
distribution restricted to the allowed set and renormalised. `logprobs` and `top_logprobs` are reported from that
constrained, renormalised distribution.

The mask is a **skip predicate**: a disallowed token is never read into the maximum, the partition sum, the Gumbel
argmax, the candidate bins or the exact recovery's selections, exactly as the certified head's pruned blocks are
skipped. No logit is overwritten, so the sampler's finiteness guards see the head's real output. A row that is not
constrained runs the arithmetic of before, instruction for instruction in the values it computes.

Two details follow from masking before truncation:
- `top_k` larger than the number of allowed tokens keeps them all. On the fast path that is exact as soon as every
  allowed token is among the ranks' candidates; otherwise the exact recovery handles it.
- A mask that allows nothing cannot be sampled. The host catches it first (below); if a row with an empty mask
  reaches the sampler it is flagged `kSampMaskEmpty` and the request ends with a grammar error, not a numerical one.

## Where things run

xgrammar runs **inside the engine, on every rank**. Each rank computes logits for its own slice of the vocabulary and
samples on the GPU inside the step's graph, so every rank needs the mask, and there is no per-step path from the
front-end. Every rank already sees identical committed tokens, so each rank's host runs its own matcher and the masks
are equal everywhere without travelling.

- **Front-end**: parses the request, builds a grammar spec, sends it in SUBMIT ([protocol.md](protocol.md)), maps
  finish reasons and errors.
- **Rank 0**: checks the spec's hash and compiles it once on arrival (the reader's thread; a rejected spec is answered
  with `GrammarInvalid` and never reaches the loop), gives the request a grammar id and broadcasts the spec with
  `kCmdGrammar`, once per request.
- **Every rank**: compiles the spec in the background (or takes it from its cache: LRU of 256 by the spec's SHA-256;
  an entry evicted while a request uses it lives on with that request) and makes the request's matcher at its first use.
- **Start-up**: every rank builds the grammars' view of the vocabulary from its own `tokenizer.json`; the ranks
  all-gather its hash and refuse to start if one differs.

### The mask ring and its bit layout

Per rank, pinned host memory the device reads in place (`grammar/mask.h`): 4 slots (one per `StepIn` slot; step `n`
uses slot `n % 4`), each a header and 64 rows × 4,040 words.

**Bit layout:** token `t` (a global id) is bit `t & 31` of word `t >> 5`; 1 = allowed. Rank `r`'s slice is words
`[1010 r, 1010 (r + 1))`, exact because 32,320 = 1,010 × 32. `k_sample` reads its rank's slice; the exact recovery,
which works on all-gathered logits, reads the full mask. The layout is xgrammar's, so the matcher fills rows in place.
`grammar_tests` asserts it.

`StepIn` gained three fields, independent of every other field: `mask_slot`, `mask_seq` and `any_masked`.
The per-row table (−1 unconstrained, else the row's mask) is in the slot's header (`MaskHdr::row`), not in `StepIn`,
where a per-step input would normally go. A verify step's row layout is chosen on the device after the host wrote
`StepIn`, so the table can only be written later, with the masks.

### Waiting for masks without re-capturing

Nothing is re-captured and no graph gained a node. The first kernel that reads a step's masks waits for them in
place: `k_cert_lo` on the certified path, `k_sample` always. The wait spins on the slot's `seq` (a release store by
the host, an acquire load on the device), as the Engram wait does, and happens **only if `any_masked`**. A step
without constrained rows loads one byte it already had in cache and reads no mask.

A separate wait node before the LM head, as the Engram wait has before its layers, was considered and rejected. A node
there would sit between the last all-reduce and the head's GEMV, which start each other early (programmatic dependent launch); an
extra kernel in between costs that overlap on every step, constrained or not. Waiting inside the first consumer costs
unconstrained steps nothing and leaves the host the whole forward pass plus the head.

With `DSGB10_GRAMMAR=0` every sampler gets a null mask context and the engine allocates no ring.

### The host's side of a step

The decode loops (`server/cmd.cpp`, hooks in `server/gram.h`) hold to three rules, on every rank alike:

1. **Commit** every token the request emits to its matcher, in order, before it is handed on. A token the matcher
   does not take is not emitted and ends the request (`kEndGrammar` → `GrammarError`).
2. While a command decodes a constrained request the model is **armed**, and then every step launched gets its masks
   published once its rows are known and the tokens before them are committed, before it is waited for. A step whose
   tokens will be dropped gets them too.
3. A command's first token is the last one emitted: the command carries how many tokens the request has emitted, and
   the matcher must stand exactly there.

A step launched ahead is filled when the step before it reports, i.e. during its own forward pass. Steps whose rows
the host knows before launch (the first token sampled by a prefill chunk, a short prompt run as one step, a resumed
run) are filled before they launch.

A request with a grammar is never paired or packed with other cold prompts (`pair_eligible` in `server/serve.cpp`):
v1.10's batched prefill head samples every segment's first token in one step, and the pack path sends those tokens
before a matcher could check them. Its prompt is prefilled on its own, as before v1.10; other requests are paired and
packed as ever. `run_prefill_pair` fails loudly if a constrained segment ever reaches it.

If a loop ever waits for an armed step it did not fill, `Model::wait` (and so `wait_done`) publishes "no row masked"
and logs an error rather than hang. That net covers waits for the step itself, not other host calls that block on
the stream behind it; the loops therefore fill the queued step before anything that can (window snapshots). The tokens of such a step are still checked by rule 1, so the request ends with a grammar error
instead of emitting anything invalid. With `DSGB10_GRAMMAR_CHECK=1` this is fatal instead.

### Matcher lifecycle

- **Admission**: the matcher starts `thinking` when the spec says the reply starts inside the reasoning, else
  `active`. The prompt never advances it.
- **Commit**: in `thinking`, `</think>` switches to `active`; in `active`, `accept_token`. A rejection is a
  consistency fault: fail closed.
- **Termination**: once the grammar is complete the mask allows only the request's stop ids; the stop token ends the
  request through the normal stop handling.
- **Dead end**: a state that allows no token is found when its mask is filled (every rank, the same step). Its row
  goes unmasked, and whatever it samples fails the commit. Rank 0's control-word cancel is not
  used for this, because every rank reaches the same verdict from the same state at the same token.
- **Pause, resume, time slices, a session losing its slot**: the matcher belongs to the request (by grammar id), not
  to a slot. It is dropped when the request finishes. Kept sessions never hold grammar state.

## The certified head under a mask

`DSGB10_CERT` computes a coarse head with per-token error bounds, takes the best *lower* bound over the ranks as a
threshold, and computes exact logits only for the 16-token blocks holding a token whose *upper* bound reaches it.
Unchanged, an allowed token could sit in a pruned block. Under a mask:

- the threshold is the best lower bound over the row's **allowed** tokens;
- a block is a contender only through an **allowed** token whose upper bound reaches the threshold; a block with no
  allowed token is never one;
- the sampler applies the mask inside the contender blocks;
- for certified top-p the pruned tail's mass bounds are summed over the pruned blocks' **allowed** tokens, so the
  nucleus is the allowed distribution's;
- a row whose certificate cannot be established takes the existing exact fallback with the mask applied;
- per-row eligibility (`cert_row_ok`) is unchanged.

**Why the token is the same.** Write `A` for the allowed set, `lo(t) ≤ l(t) ≤ hi(t)` for a token's bounds on its
exact logit, and `T = max over A of lo − slack`.

*Greedy.* The masked exact winner `w` is the allowed token of largest `l` (lowest id on ties). `hi(w) ≥ l(w) ≥ l(a)
≥ lo(a)` for every allowed `a`, so `hi(w) ≥ T` and `w`'s block is computed exactly. Any allowed token in a pruned
block has `hi < T ≤ max over A of l − slack`, so its exact logit is strictly below `l(w)`: it is neither the winner
nor tied with it. The sampler's argmax over allowed tokens in computed blocks is therefore `w`.

*Gumbel-max.* The same with `l(t)/T + g(t)` in place of `l(t)`: the noise depends only on (seed, position, token), so
it is the same number in the bounds and in the exact score.

*Top-p.* The existing certificate proves that the nucleus computed from the kept tokens, with the pruned mass known
only as an interval, is the exact nucleus, and that no pruned token can enter it. Every quantity in it is a sum or a
maximum over tokens; restricting each to `A` gives the same certificate for the distribution restricted to `A`, which
is the distribution §"Sampling under a mask" samples. Where the interval is too wide the row falls back to exact.

The slack and outward rounding are the existing kernels'. `sampler_ref_tests` fuzzes the claim on a CPU reference of
both paths (10⁶ cases, including masks whose allowed tokens are only in blocks the mask-blind certificate prunes:
0 mismatches; the mask-blind selection fails on those masks, as it must). On hardware, `DSGB10_CERT_CHECK=1` now
compares the two heads' maxima over allowed tokens on every step.

## Drafts under a mask

Drafts are proposed on the device and verified in the same step: the draft in row `j + 1` is accepted when it equals
row `j`'s sample, which is the non-speculative sampler's draw. The drafters stay grammar-blind. For each constrained
session the host walks the step's rows (`State::walk`):

- row 0 is masked from the committed state;
- for each draft the grammar takes, the next row is masked from the state after it;
- at the first draft the grammar rejects, the walk stops. That draft's row is masked, so its sample cannot equal the
  draft and verification cuts the chain there. The rows behind it are never committed and stay unmasked;
- the matcher is rolled back; only the commit advances it.

So every row whose sample can be committed was masked by exactly the state it is committed into, and the stream
equals the undrafted one token for token. `grammar_tests` checks this end to end on a simulated model; the mock
engine's `--drafts` mode does the same through the protocol.

Relaxed accept (`DSGB10_RELAX`, lossy by design) treats a draft the mask disallows as rejected, and its threshold
uses the masked maximum and partition sum.

### Jump-forward

Where the grammar allows exactly one token, the sampler must return it, so it can be offered as a draft: verified
like any draft, always accepted, bit-identical to not offering it. The batch speculative loop offers such chains
through the copy-draft windows (`CopyWin`), so it needs `COPY_DRAFTS=1` (the default).

**Finding, not measured on hardware:** with this byte-level BPE vocabulary a singleton mask is rare. Forced *text*
is almost never a forced *token*, because several tokens spell the start of any text (`<`, `<<`, `<<f`, ...). In the
unit tests the forced opening of a tool call yields a singleton chain of **0** tokens. So `DSGB10_GRAMMAR_FORCE=1`
(the default: singleton masks only) is expected to add little.

`DSGB10_GRAMMAR_FORCE=2` also offers the longest token that spells the start of xgrammar's jump-forward string (11
tokens for the same call opening). That token is a guess at the model's tokenization: committing it unverified would not be
lossless, because the model might have cut the same text into other tokens. Here it is only a draft: verification
accepts it if and only if it is the masked sample, so the stream is unchanged either way; a wrong guess costs rows.
It is off by default because it is unmeasured; the runbook measures all three settings.

Not done: the one-session speculative loop (`spec_loop`) does not offer forced chains (it launches ahead and has no
window mechanism); a single request gets them only while the copy loop has it in batch steps.

## Tool calls

DeepSeek-V4.1 writes calls in DSML. `required` and named choices compile to an xgrammar structural tag
(`frontend/src/grammar.rs`) using xgrammar's own `deepseek_v4_1_xml` parameter style: only the listed tools, each
parameter under its schema property (`string="true"` raw text, `string="false"` JSON), required parameters present,
one invoke with `parallel_tool_calls: false`. `auto` with strict tools uses a triggered tag on the calls opener.

xgrammar's style allows whitespace between parameters and around non-string values where the model's canonical
spelling has exactly one newline. The front-end's DSML parser was relaxed to read every spelling the grammar allows
(canonical input parses exactly as before). This is the one change to the parser.

## Configuration

| Setting | Default | Meaning |
|---|---|---|
| recipe `GRAMMAR` | `1` | `0`: no constrained decoding (`DSGB10_GRAMMAR=0`); such requests get HTTP 400 |
| engine `--tokenizer PATH` | `tokenizer.json` beside the binary | the checkpoint's tokenizer; the service installs it on every rank. Serving with grammar on and no tokenizer is a start-up error |
| `DSGB10_GRAMMAR` | `1` | `0`: off, no capability bit in HELLO, no mask ring |
| `DSGB10_GRAMMAR_THREADS` | `3` | the mask-fill pool (sessions are filled in parallel; the threads sleep when idle) |
| `DSGB10_GRAMMAR_FORCE` | `1` | jump-forward: `0` off, `1` singleton masks, `2` also tokenization guesses |
| `DSGB10_GRAMMAR_CHECK` | `0` | debug: per step, the sampler and the certified head record which rows they masked and the host compares that with what it published; the ranks' mask hashes ride the sampler's exchange and a mismatch fails the step closed; a step waited for without masks is fatal |
| `DSGB10_GRAMMAR_LOG` | `0` | print the `grammar:` counters at every constrained request's end (compiles, fill-time histogram, sampler waits, forced tokens) |

## Testing

Run in the development container (no GPU):

| What | How | Result |
|---|---|---|
| Grammar subsystem: bit layout and slices, spec and hash, cache (keying, eviction in use), matcher (commit, `</think>`, termination, faults), draft walk, forced chains, determinism across two engines, tool grammars, compile time, drafted = undrafted on a simulated model | `cmake -S engine/grammar -B build-grammar && cmake --build build-grammar -j && DSGB10_TOKENIZER=<checkpoint>/tokenizer.json ctest --test-dir build-grammar` | 1,807 checks pass; a 30-property depth-5 schema compiles in ~30 ms on x86 |
| Masked certification = masked exact, on the CPU reference | `build-grammar/sampler_ref_tests 1000000` | 10⁶ cases, 0 mismatches; negative control fails as it must |
| Front-end | `cd frontend && cargo test` | 108 + 2 pass |
| End to end through dsfront with a real matcher and no model | `tools/grammar/e2e_mock.py` | 135 checks pass (12 forced tool calls run to their end and validate; drafts on = drafts off) |
| The runbook's schema suite against the same mock | `tools/grammar/hwcheck.py schemas` | 42 schemas, 328 replies, 910 checks pass |
| Device code | `nvcc` 13.0, `-gencode arch=compute_121a,code=sm_121a`, every touched `.cu`, TP=4 and TP=8 | compiles; **not run** |

Needs the hardware: everything in [structured-output-hardware-test.md](structured-output-hardware-test.md).
