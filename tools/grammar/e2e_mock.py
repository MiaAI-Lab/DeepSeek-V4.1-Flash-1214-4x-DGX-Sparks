#!/usr/bin/env python3
"""End-to-end test of constrained decoding WITHOUT GPUs: dsfront against dsgb10_grammar_mock.

The mock (ds41f-4xgx10-switchless/engine/grammar/tools/mock_engine.cpp) speaks rank 0's protocol with the real
grammar subsystem (xgrammar, the matcher, the masks, the draft walk) and the CPU reference sampler; only its logits are
fake (noise), so a constrained reply is a VALID document with meaningless values. What this checks is everything
around the model: request mapping, the grammar section on the wire, compile errors as HTTP 400, validity of every
constrained reply, finish reasons, streaming, tool calls through the unchanged DSML parser, and that verifying drafts
does not change a token (--drafts 5 against --drafts 0).

  e2e_mock.py --mock build-grammar/dsgb10_grammar_mock --dsfront frontend/target/release/dsfront \\
              --tokenizer <checkpoint>/tokenizer.json

Exits non-zero on any failure and prints a summary. Needs: python3 with jsonschema.
"""
import argparse, json, os, subprocess, sys, tempfile, time, urllib.request, urllib.error

import jsonschema

FAILS = []
PASSES = 0
COMPLETE = [0]  # forced tool replies that ran to their end (the rest were cut by max_tokens)


def check(cond, what):
    global PASSES
    if cond:
        PASSES += 1
    else:
        FAILS.append(what)
        print("FAIL:", what, flush=True)


def post(base, path, body, stream=False, headers=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"content-type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode()
            return r.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def chat(base, **kw):
    code, raw = post(base, "/v1/chat/completions", kw)
    return code, (json.loads(raw) if raw.startswith("{") else raw)


def sse(raw):
    out = []
    for line in raw.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


SCHEMAS = {
    "flat": {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"}, "ok": {"type": "boolean"}},
             "required": ["name", "n", "ok"], "additionalProperties": False},
    "nested": {"type": "object", "properties": {"user": {"type": "object", "properties": {"id": {"type": "integer"}, "tags": {"type": "array", "items": {"enum": ["a", "b", "c"]}, "minItems": 1, "maxItems": 3}}, "required": ["id", "tags"]},
                                                 "v": {"anyOf": [{"type": "number"}, {"type": "null"}]}}, "required": ["user", "v"], "additionalProperties": False},
    "refs": {"type": "object", "$defs": {"pt": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"], "additionalProperties": False}},
             "properties": {"a": {"$ref": "#/$defs/pt"}, "b": {"$ref": "#/$defs/pt"}, "kind": {"const": "segment"}}, "required": ["a", "b", "kind"], "additionalProperties": False},
}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}},
    {"type": "function", "function": {"name": "search", "description": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
]
MSG = [{"role": "user", "content": "go"}]


def suite(base, tag):
    streams = {}
    for name, schema in SCHEMAS.items():
        for temp in (0, 1):
            rf = {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
            code, r = chat(base, messages=MSG, response_format=rf, temperature=temp, seed=11, max_tokens=600)
            check(code == 200, f"{tag} {name} T={temp}: HTTP {code} {str(r)[:200]}")
            if code != 200:
                continue
            ch = r["choices"][0]
            text = ch["message"]["content"]
            streams[(name, temp)] = text
            if ch["finish_reason"] == "stop":
                try:
                    jsonschema.validate(json.loads(text), schema)
                    check(True, "")
                except Exception as e:  # noqa: BLE001
                    check(False, f"{tag} {name} T={temp}: finish stop but invalid: {e!r}: {text[:200]!r}")
            else:
                check(ch["finish_reason"] in ("length", "error"), f"{tag} {name}: finish {ch['finish_reason']}")
            # the same request streamed gives the same text
            code, raw = post(base, "/v1/chat/completions", dict(messages=MSG, response_format=rf, temperature=temp, seed=11, max_tokens=600, stream=True))
            got = "".join(c["choices"][0]["delta"].get("content") or "" for c in sse(raw) if c.get("choices"))
            check(code == 200 and got == text, f"{tag} {name} T={temp}: streamed text differs")
    code, r = chat(base, messages=MSG, response_format={"type": "json_object"}, temperature=0, seed=3, max_tokens=400)
    check(code == 200, f"{tag} json_object HTTP {code}")
    if code == 200 and r["choices"][0]["finish_reason"] == "stop":
        check(isinstance(json.loads(r["choices"][0]["message"]["content"]), dict), f"{tag} json_object is not an object")
    # a cut reply is `length`, never a malformed `stop`
    code, r = chat(base, messages=MSG, response_format={"type": "json_schema", "json_schema": {"name": "n", "schema": SCHEMAS["nested"]}}, temperature=0, seed=1, max_tokens=3)
    check(code == 200 and r["choices"][0]["finish_reason"] == "length", f"{tag} max_tokens cut: {str(r)[:200]}")
    # a schema the compiler rejects: 400 with a message that names it, also when streaming
    bad = {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": "object", "properties": {"a": {"type": "wibble"}}}}}
    for stream in (False, True):
        code, raw = post(base, "/v1/chat/completions", dict(messages=MSG, response_format=bad, stream=stream))
        check(code == 400 and "invalid_request_error" in raw and "wibble" in raw, f"{tag} bad schema stream={stream}: {code} {raw[:200]}")
    # forced tool calls
    for choice, names, par in (("required", {"get_weather", "search"}, True), ("required", {"get_weather", "search"}, False),
                               ({"type": "function", "function": {"name": "search"}}, {"search"}, False)):
        for temp in (0, 1):
            code, r = chat(base, messages=MSG, tools=TOOLS, tool_choice=choice, parallel_tool_calls=par, temperature=temp, seed=21, max_tokens=800)
            what = f"{tag} tool_choice={choice if isinstance(choice, str) else 'named'} parallel={par} T={temp}"
            check(code == 200, f"{what}: HTTP {code} {str(r)[:200]}")
            if code != 200:
                continue
            ch = r["choices"][0]
            streams[(json.dumps(choice), par, temp)] = json.dumps([c["function"] for c in ch["message"].get("tool_calls") or []])  # (not the calls' random ids)
            if ch["finish_reason"] in ("length", "error"):
                check(True, "")
                continue
            COMPLETE[0] += 1
            calls = ch["message"].get("tool_calls") or []
            check(ch["finish_reason"] == "tool_calls" and len(calls) >= 1, f"{what}: finish {ch['finish_reason']}, {len(calls)} calls: {str(ch)[:300]}")
            check(par or len(calls) == 1, f"{what}: {len(calls)} calls with parallel_tool_calls false")
            for c in calls:
                fn = c["function"]
                check(fn["name"] in names, f"{what}: called {fn['name']}")
                params = next(t for t in TOOLS if t["function"]["name"] == fn["name"])["function"]["parameters"] if fn["name"] in {t["function"]["name"] for t in TOOLS} else {}
                try:
                    jsonschema.validate(json.loads(fn["arguments"]), params)
                    check(True, "")
                except Exception as e:  # noqa: BLE001
                    check(False, f"{what}: arguments invalid: {e!r}: {fn['arguments'][:200]!r}")
    # Anthropic: any / tool
    for tc in ({"type": "any"}, {"type": "tool", "name": "search"}):
        atools = [{"name": t["function"]["name"], "description": "d", "input_schema": t["function"]["parameters"]} for t in TOOLS]
        code, raw = post(base, "/v1/messages", dict(model="m", max_tokens=800, messages=MSG, tools=atools, tool_choice=tc, temperature=0), headers={"anthropic-version": "2023-06-01"})
        check(code == 200, f"{tag} anthropic {tc}: HTTP {code} {raw[:200]}")
        if code == 200:
            r = json.loads(raw)
            uses = [b for b in r["content"] if b["type"] == "tool_use"]
            if r["stop_reason"] == "tool_use":
                check(len(uses) >= 1 and (tc["type"] != "tool" or all(u["name"] == "search" for u in uses)), f"{tag} anthropic {tc}: {raw[:300]}")
                for u in uses:
                    try:
                        jsonschema.validate(u["input"], next(t for t in atools if t["name"] == u["name"])["input_schema"])
                        check(True, "")
                    except Exception as e:  # noqa: BLE001
                        check(False, f"{tag} anthropic {tc}: input invalid: {e!r}")
            else:
                check(r["stop_reason"] == "max_tokens", f"{tag} anthropic {tc}: stop_reason {r['stop_reason']}")
    # tool_choice "none": the no-calls grammar (free text, no special token) goes through the real compile and matcher
    for temp in (0, 1):
        code, r = chat(base, messages=MSG, tools=TOOLS, tool_choice="none", temperature=temp, seed=9, max_tokens=60)
        what = f"{tag} tool_choice=none T={temp}"
        check(code == 200, f"{what}: HTTP {code} {str(r)[:200]}")
        if code == 200:
            ch = r["choices"][0]
            check(ch["finish_reason"] in ("stop", "length") and not ch["message"].get("tool_calls"), f"{what}: {str(ch)[:300]}")
            check("\uff5cDSML\uff5c" not in (ch["message"].get("content") or ""), f"{what}: a DSML marker in the text")
    with urllib.request.urlopen(base + "/metrics", timeout=30) as m:
        masked = [l for l in m.read().decode().splitlines() if l.startswith("tensorfold:tool_calls_masked_requests_total ")]
    check(masked and int(masked[0].split()[1]) >= 2, f"{tag} tool_choice=none was not sent with the no-calls grammar: {masked}")
    # unconstrained requests still work
    code, r = chat(base, messages=MSG, temperature=0, seed=5, max_tokens=20)
    check(code == 200 and r["choices"][0]["finish_reason"] in ("stop", "length"), f"{tag} unconstrained: {code}")
    return streams


def run(args, drafts, port, no_grammar=False):
    d = tempfile.mkdtemp(prefix="dsgb10-e2e-")
    sock = os.path.join(d, "engine.sock")
    mock = subprocess.Popen([args.mock, "--tokenizer", args.tokenizer, "--socket", sock, "--drafts", str(drafts)] + (["--no-grammar"] if no_grammar else []),
                            stdout=open(os.path.join(d, "mock.log"), "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if os.path.exists(sock):
            break
        time.sleep(0.1)
    front = subprocess.Popen([args.dsfront, "serve", "--listen", f"127.0.0.1:{port}", "--engine-socket", sock, "--tokenizer", args.tokenizer, "--no-loop-guard"],
                             stdout=open(os.path.join(d, "front.log"), "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(300):
        try:
            urllib.request.urlopen(base + "/v1/models", timeout=1)
            break
        except Exception:  # noqa: BLE001
            time.sleep(0.1)
    return base, (mock, front), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", required=True)
    ap.add_argument("--dsfront", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--port", type=int, default=18931)
    args = ap.parse_args()
    out = {}
    for i, drafts in enumerate((0, 5)):
        base, procs, d = run(args, drafts, args.port + i)
        try:
            out[drafts] = suite(base, f"drafts={drafts}")
        finally:
            for p in procs:
                p.terminate()
        print(f"drafts={drafts}: logs in {d}", flush=True)
    # drafts are lossless, at the mock's level: verifying drafts changes no token
    for k in out[0]:
        check(out[5].get(k) == out[0][k], f"drafts=5 differs from drafts=0 on {k}")
    # an engine without the capability bit: 400, never a silently unconstrained reply
    base, procs, d = run(args, 0, args.port + 2, no_grammar=True)
    try:
        code, raw = post(base, "/v1/chat/completions", dict(messages=MSG, response_format={"type": "json_object"}))
        check(code == 400 and "structured output not supported by this engine build" in raw, f"no capability bit: {code} {raw[:200]}")
        code, r = chat(base, messages=MSG, temperature=0, max_tokens=8)
        check(code == 200, f"no capability bit, unconstrained: {code}")
        code, r = chat(base, messages=MSG, tools=TOOLS, tool_choice="none", temperature=0, seed=5, max_tokens=20)
        check(code == 200, f"no capability bit, tool_choice none (sent without a grammar): {code} {str(r)[:200]}")
    finally:
        for p in procs:
            p.terminate()
    check(COMPLETE[0] >= 6, f"only {COMPLETE[0]} forced tool replies ran to their end: the tool checks tested little")
    print(f"\n{PASSES} checks passed, {len(FAILS)} failed ({COMPLETE[0]} forced tool replies complete)")
    for f in FAILS:
        print("  FAIL:", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
