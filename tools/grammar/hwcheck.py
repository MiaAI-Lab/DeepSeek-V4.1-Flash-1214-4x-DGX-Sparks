#!/usr/bin/env python3
"""Hardware checks of constrained decoding against a running server (docs/structured-output-hardware-test.md).

  hwcheck.py record   --out FILE [--constrained]   token streams of a fixed prompt set (T=0 and T=1 with seeds, C=1 and C=16)
  hwcheck.py compare  A B                          two recordings must be identical, stream for stream
  hwcheck.py schemas                               the schema suite: every reply validates, or ends length / error
  hwcheck.py tools                                 forced tool calls (OpenAI and Anthropic), arguments validate, round trip
  hwcheck.py concurrency                           16 streams mixing constrained, unconstrained and thinking; cancels
  hwcheck.py longctx  [--tokens 200000]            a constrained reply after a long prompt
  hwcheck.py speed    [--n 5]                      tok/s constrained vs unconstrained at C=1 and C=16

Common: --base http://127.0.0.1:18890 (the API), API_KEY in the environment when the server wants one.
Every subcommand prints a summary and exits non-zero on failure. Stdlib plus `jsonschema` (schemas, tools,
concurrency).

record/compare carry two checks: with `record` on the stock build and on this build (same settings, no
--constrained) `compare` shows that unconstrained requests are bit-identical; with `record --constrained` on
this build with drafts and the certified head on, and again with them off, it shows that drafts and
certification change no token. Streams are compared as text and as logprob-free token counts: the API does not
expose token ids, and with a fixed seed equal text of equal token count is what a client can observe.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, sys, time, urllib.request, urllib.error

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
BASE = "http://127.0.0.1:18890"
FAILS, PASSES = [], 0


def check(cond, what):
    global PASSES
    if cond:
        PASSES += 1
    else:
        FAILS.append(what)
        print("FAIL:", what, flush=True)
    return cond


def finish(name):
    print(f"\n{name}: {PASSES} checks passed, {len(FAILS)} failed")
    for f in FAILS[:40]:
        print("  FAIL:", f)
    sys.exit(1 if FAILS else 0)


def post(path, body, timeout=1800, headers=None):
    h = {"content-type": "application/json"}
    if os.environ.get("API_KEY"):
        h["authorization"] = "Bearer " + os.environ["API_KEY"]
    h.update(headers or {})
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=h)
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def chat(stream=False, **kw):
    kw.setdefault("model", "m")
    if not stream:
        code, raw = post("/v1/chat/completions", kw)
        return code, (json.loads(raw) if raw.startswith("{") else raw)
    kw["stream"] = True
    kw["stream_options"] = {"include_usage": True}
    code, raw = post("/v1/chat/completions", kw)
    text, reasoning, finish_reason, usage, calls = "", "", None, None, {}
    for line in raw.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        usage = d.get("usage") or usage
        for c in d.get("choices") or []:
            delta = c.get("delta") or {}
            text += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
            for tc in delta.get("tool_calls") or []:
                e = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                e["name"] += fn.get("name") or ""
                e["arguments"] += fn.get("arguments") or ""
            finish_reason = c.get("finish_reason") or finish_reason
    return code, {"choices": [{"message": {"content": text, "reasoning_content": reasoning,
                                           "tool_calls": [{"function": calls[k]} for k in sorted(calls)] or None},
                               "finish_reason": finish_reason}], "usage": usage}


def think(on):
    return {"chat_template_kwargs": {"thinking": bool(on)}}


# ---- the schema suite ---------------------------------------------------------------------------------------------
def schemas():
    S = {}
    obj = lambda props, req=None, extra=False, **kw: {"type": "object", "properties": props, "required": req if req is not None else list(props), "additionalProperties": extra, **kw}
    S["flat3"] = obj({"name": {"type": "string"}, "age": {"type": "integer"}, "ok": {"type": "boolean"}})
    S["string_only"] = obj({"s": {"type": "string"}})
    S["null_field"] = obj({"n": {"type": "null"}, "s": {"type": "string"}})
    S["number_bounds"] = obj({"x": {"type": "number", "minimum": 0, "maximum": 100}})
    S["integer_bounds"] = obj({"i": {"type": "integer", "minimum": -5, "maximum": 5}})
    S["integer_excl"] = obj({"i": {"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 10}})
    S["enum_str"] = obj({"color": {"enum": ["red", "green", "blue"]}})
    S["enum_mixed"] = obj({"v": {"enum": ["a", 1, True, None]}})
    S["const"] = obj({"kind": {"const": "event"}, "id": {"type": "integer"}})
    S["nested2"] = obj({"a": obj({"b": obj({"c": {"type": "string"}})})})
    S["nested5"] = obj({"l1": obj({"l2": obj({"l3": obj({"l4": obj({"l5": {"type": "integer"}})})})})})
    S["array_str"] = obj({"tags": {"type": "array", "items": {"type": "string"}}})
    S["array_min_max"] = obj({"xs": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 4}})
    S["array_exact"] = obj({"pair": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}})
    S["array_objects"] = obj({"rows": {"type": "array", "items": obj({"k": {"type": "string"}, "v": {"type": "number"}}), "minItems": 1, "maxItems": 5}})
    S["array_of_arrays"] = obj({"m": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}, "minItems": 2, "maxItems": 3}})
    S["prefix_items"] = obj({"t": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": False, "minItems": 2}})
    S["anyof_types"] = obj({"v": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}})
    S["anyof_objects"] = obj({"shape": {"anyOf": [obj({"kind": {"const": "circle"}, "r": {"type": "number"}}), obj({"kind": {"const": "rect"}, "w": {"type": "number"}, "h": {"type": "number"}})]}})
    S["oneof"] = obj({"v": {"oneOf": [{"type": "boolean"}, {"type": "array", "items": {"type": "boolean"}, "maxItems": 3}]}})
    S["type_array"] = obj({"v": {"type": ["string", "null"]}})
    S["ref_defs"] = {**obj({"a": {"$ref": "#/$defs/pt"}, "b": {"$ref": "#/$defs/pt"}}), "$defs": {"pt": obj({"x": {"type": "number"}, "y": {"type": "number"}})}}
    S["ref_recursive"] = {**obj({"root": {"$ref": "#/$defs/node"}}), "$defs": {"node": obj({"v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 2}})}}
    S["optional_props"] = obj({"a": {"type": "string"}, "b": {"type": "integer"}, "c": {"type": "boolean"}}, req=["a"])
    S["no_required"] = obj({"a": {"type": "string"}, "b": {"type": "integer"}}, req=[])
    S["additional_true"] = obj({"a": {"type": "string"}}, extra=True)
    S["additional_schema"] = obj({"a": {"type": "string"}}, extra={"type": "integer"})
    S["unicode_keys"] = obj({"naïve": {"type": "string"}, "日本語": {"type": "string"}, "emoji_🙂": {"type": "boolean"}})
    S["escaped_keys"] = obj({"a\"b": {"type": "string"}, "c\\d": {"type": "integer"}, "tab\tkey": {"type": "boolean"}})
    S["string_len"] = obj({"code": {"type": "string", "minLength": 3, "maxLength": 8}})
    S["string_pattern"] = obj({"id": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{4}$"}})
    S["string_date"] = obj({"when": {"type": "string", "format": "date"}})
    S["string_datetime"] = obj({"at": {"type": "string", "format": "date-time"}})
    S["string_uuid"] = obj({"id": {"type": "string", "format": "uuid"}})
    S["long_string"] = obj({"essay": {"type": "string", "minLength": 400}})
    S["many_props_30"] = obj({f"p{i:02d}": {"type": ["string", "integer", "boolean"][i % 3]} for i in range(30)})
    S["bool_matrix"] = obj({"m": {"type": "array", "items": {"type": "array", "items": {"type": "boolean"}, "minItems": 3, "maxItems": 3}, "minItems": 3, "maxItems": 3}})
    S["top_array"] = {"type": "array", "items": obj({"n": {"type": "integer"}}), "minItems": 1, "maxItems": 3}
    S["top_string_enum"] = {"enum": ["yes", "no", "maybe"]}
    S["top_number"] = {"type": "number"}
    S["allof"] = {"allOf": [obj({"a": {"type": "string"}}, extra=True), obj({"b": {"type": "integer"}}, extra=True)]}
    S["mixed_deep"] = obj({"user": obj({"id": {"type": "integer"}, "emails": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
                                        "prefs": obj({"theme": {"enum": ["light", "dark"]}, "ratio": {"type": "number", "minimum": 0, "maximum": 1}})}),
                           "events": {"type": "array", "items": {"anyOf": [obj({"t": {"const": "click"}, "x": {"type": "integer"}, "y": {"type": "integer"}}), obj({"t": {"const": "key"}, "k": {"type": "string", "maxLength": 1}})]}, "maxItems": 4}})
    return S


def cmd_schemas(a):
    import jsonschema
    S = schemas()
    print(f"{len(S)} schemas", flush=True)
    unsupported, cut, total = [], 0, 0
    for name, schema in S.items():
        rf = {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
        msg = [{"role": "user", "content": f"Reply with a JSON document for the schema named {name}. Make the values realistic; include non-ASCII text and escapes (quotes, newlines) in strings where the schema allows."}]
        first = True
        for temp in (0, 1):
            for th in (False, True):
                for stream in (False, True):
                    code, r = chat(stream=stream, messages=msg, response_format=rf, temperature=temp, seed=7, max_tokens=a.max_tokens, **think(th))
                    what = f"{name} T={temp} thinking={th} stream={stream}"
                    if code == 400 and first:  # a keyword xgrammar does not support: said so, by name
                        unsupported.append((name, str(r)[:160]))
                        check("invalid_request_error" in str(r), f"{what}: 400 without invalid_request_error: {str(r)[:200]}")
                        break
                    first = False
                    total += 1
                    if not check(code == 200, f"{what}: HTTP {code} {str(r)[:200]}"):
                        continue
                    ch = r["choices"][0]
                    if ch["finish_reason"] == "stop":
                        try:
                            jsonschema.validate(json.loads(ch["message"]["content"]), schema)
                            check(True, "")
                        except Exception as e:  # noqa: BLE001
                            check(False, f"{what}: finish stop but the reply does not validate: {e!r}: {ch['message']['content'][:300]!r}")
                    else:
                        cut += 1
                        check(ch["finish_reason"] in ("length", "error"), f"{what}: finish_reason {ch['finish_reason']}")
                    if th:
                        check(bool(ch["message"].get("reasoning_content")), f"{what}: thinking on but no reasoning (the grammar must not cut the reasoning)")
                else:
                    continue
                break
            else:
                continue
            break
        # Anthropic: the same schema through output_config.format
        code, raw = post("/v1/messages", {"model": "m", "max_tokens": a.max_tokens, "messages": msg, "temperature": 0,
                                          "output_config": {"format": {"type": "json_schema", "schema": schema}}}, headers={"anthropic-version": "2023-06-01"})
        if name not in [u[0] for u in unsupported] and check(code == 200, f"{name} anthropic: HTTP {code} {raw[:200]}"):
            r = json.loads(raw)
            text = "".join(b.get("text", "") for b in r["content"] if b["type"] == "text")
            if r["stop_reason"] == "end_turn":
                try:
                    jsonschema.validate(json.loads(text), schema)
                    check(True, "")
                except Exception as e:  # noqa: BLE001
                    check(False, f"{name} anthropic: does not validate: {e!r}: {text[:300]!r}")
    for th in (False, True):
        for stream in (False, True):
            code, r = chat(stream=stream, messages=[{"role": "user", "content": "Reply with a JSON object describing a book."}], response_format={"type": "json_object"}, temperature=0, max_tokens=a.max_tokens, **think(th))
            if check(code == 200, f"json_object thinking={th}: HTTP {code}") and r["choices"][0]["finish_reason"] == "stop":
                try:
                    check(isinstance(json.loads(r["choices"][0]["message"]["content"]), dict), f"json_object thinking={th}: not an object")
                except Exception as e:  # noqa: BLE001
                    check(False, f"json_object thinking={th} stream={stream}: not JSON: {e!r}")
    print(f"{total} constrained replies, {cut} ended length/error; {len(unsupported)} schemas refused with HTTP 400:")
    for n, m in unsupported:
        print(f"  {n}: {m}")
    check(len(S) - len(unsupported) >= 30, f"only {len(S) - len(unsupported)} schemas were accepted")
    check(cut * 10 <= max(total, 1), f"{cut} of {total} replies were cut (max_tokens {a.max_tokens}): too many to call the suite a pass")
    finish("schemas")


# ---- tools ----------------------------------------------------------------------------------------------------------
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 7}, "units": {"enum": ["c", "f"]}}, "required": ["city", "days"]}}},
    {"type": "function", "function": {"name": "search_web", "description": "Search the web.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "filters": {"type": "object", "properties": {"site": {"type": "string"}, "recent": {"type": "boolean"}}, "required": ["recent"]}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "noop", "description": "Does nothing.", "parameters": {"type": "object", "properties": {}}}},
]


def cmd_tools(a):
    import jsonschema
    params = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
    msg = [{"role": "user", "content": "What is the weather in Paris for the next 3 days, and find me a news article about it?"}]

    def validate(what, calls, names, one):
        check(len(calls) >= 1, f"{what}: no tool call")
        check(not one or len(calls) == 1, f"{what}: {len(calls)} calls where exactly one is allowed")
        for c in calls:
            fn = c["function"]
            if check(fn["name"] in names, f"{what}: called {fn['name']!r}, allowed {sorted(names)}"):
                try:
                    jsonschema.validate(json.loads(fn["arguments"]), params[fn["name"]])
                    check(True, "")
                except Exception as e:  # noqa: BLE001
                    check(False, f"{what}: arguments do not validate: {e!r}: {fn['arguments'][:300]!r}")

    for choice, names in (("required", set(params)), ({"type": "function", "function": {"name": "search_web"}}, {"search_web"}), ({"type": "function", "function": {"name": "noop"}}, {"noop"})):
        for par in (True, False):
            for temp in (0, 1):
                for th in (False, True):
                    for stream in (False, True):
                        what = f"tool_choice={choice if isinstance(choice, str) else choice['function']['name']} parallel={par} T={temp} thinking={th} stream={stream}"
                        code, r = chat(stream=stream, messages=msg, tools=TOOLS, tool_choice=choice, parallel_tool_calls=par, temperature=temp, seed=3, max_tokens=1500, **think(th))
                        if not check(code == 200, f"{what}: HTTP {code} {str(r)[:200]}"):
                            continue
                        ch = r["choices"][0]
                        if ch["finish_reason"] in ("length", "error"):
                            continue
                        check(ch["finish_reason"] == "tool_calls", f"{what}: finish_reason {ch['finish_reason']}: {str(ch)[:300]}")
                        validate(what, ch["message"].get("tool_calls") or [], names, not par)
    # auto with a strict tool: free text is free, a call's arguments are the schema's
    strict = [dict(t, function=dict(t["function"], strict=True)) for t in TOOLS]
    for temp in (0, 1):
        code, r = chat(messages=msg, tools=strict, tool_choice="auto", temperature=temp, seed=5, max_tokens=1500, **think(False))
        if check(code == 200, f"auto+strict T={temp}: HTTP {code} {str(r)[:200]}") and r["choices"][0]["finish_reason"] == "tool_calls":
            validate(f"auto+strict T={temp}", r["choices"][0]["message"]["tool_calls"], set(params), False)
    code, r = chat(messages=[{"role": "user", "content": "Say hello, do not call any tool."}], tools=strict, tool_choice="auto", temperature=0, max_tokens=200, **think(False))
    check(code == 200 and r["choices"][0]["finish_reason"] in ("stop", "tool_calls", "length"), f"auto+strict plain reply: {code}")
    # the round trip: the call's result goes back, the model answers in text. It asks for the weather only: with
    # the two-tool prompt above, forcing one call leaves the model wanting the other, and tool_choice "none" then
    # (as in v1.9) turns that second call into an empty reply -- a test artefact, not the feature under test.
    rt_msg = [{"role": "user", "content": "What is the weather in Paris for the next 3 days?"}]
    code, r = chat(messages=rt_msg, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "get_weather"}}, parallel_tool_calls=False, temperature=0, max_tokens=800, **think(False))
    if check(code == 200 and r["choices"][0]["finish_reason"] == "tool_calls", f"round trip, the call: {code} {str(r)[:200]}"):
        call = r["choices"][0]["message"]["tool_calls"][0]
        hist = rt_msg + [{"role": "assistant", "content": r["choices"][0]["message"].get("content") or "", "tool_calls": r["choices"][0]["message"]["tool_calls"]},
                      {"role": "tool", "tool_call_id": call.get("id", "call_0"), "content": json.dumps({"forecast": "sunny", "high_c": 24})}]
        code, r2 = chat(messages=hist, tools=TOOLS, tool_choice="none", temperature=0, max_tokens=300, **think(False))
        check(code == 200 and r2["choices"][0]["finish_reason"] in ("stop", "length") and (r2["choices"][0]["message"].get("content") or "").strip(), f"round trip, the answer: {code} {str(r2)[:300]}")
    # Anthropic
    atools = [{"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]} for t in TOOLS]
    for tc, names in (({"type": "any"}, set(params)), ({"type": "tool", "name": "get_weather"}, {"get_weather"}), ({"type": "any", "disable_parallel_tool_use": True}, set(params))):
        for stream in (False,):
            code, raw = post("/v1/messages", {"model": "m", "max_tokens": 1500, "messages": msg, "tools": atools, "tool_choice": tc, "temperature": 0}, headers={"anthropic-version": "2023-06-01"})
            what = f"anthropic tool_choice={tc}"
            if not check(code == 200, f"{what}: HTTP {code} {raw[:200]}"):
                continue
            r = json.loads(raw)
            if r["stop_reason"] == "max_tokens":
                continue
            uses = [b for b in r["content"] if b["type"] == "tool_use"]
            check(r["stop_reason"] == "tool_use" and uses, f"{what}: stop_reason {r['stop_reason']}")
            check(not tc.get("disable_parallel_tool_use") or len(uses) == 1, f"{what}: {len(uses)} calls")
            for u in uses:
                if check(u["name"] in names, f"{what}: called {u['name']}"):
                    try:
                        jsonschema.validate(u["input"], params[u["name"]])
                        check(True, "")
                    except Exception as e:  # noqa: BLE001
                        check(False, f"{what}: input does not validate: {e!r}")
    finish("tools")


# ---- record / compare ----------------------------------------------------------------------------------------------
PROMPTS = [
    "Write a limerick about a GPU.", "Explain TCP slow start in three sentences.", "List five prime numbers and say why each is prime.",
    "Translate 'the quick brown fox' into French, German and Spanish.", "Write a Python function that reverses a linked list.",
    "What is the capital of Australia? Answer in one word.", "Summarise the plot of Hamlet in two sentences.", "Give me a recipe for pancakes.",
]


def cmd_record(a):
    S = schemas()
    names = ["flat3", "nested5", "array_objects", "anyof_objects", "ref_defs", "mixed_deep", "many_props_30", "enum_str"]
    jobs = []
    for i, p in enumerate(PROMPTS):
        for temp, seed in ((0, 1), (1, 1000 + i), (1, 2000 + i)):
            body = dict(messages=[{"role": "user", "content": p}], temperature=temp, seed=seed, max_tokens=a.max_tokens, **think(i % 4 == 3))
            if temp:
                body["top_p"] = 1.0 if seed < 2000 else 0.9
            if a.constrained:
                n = names[i % len(names)]
                body["response_format"] = {"type": "json_schema", "json_schema": {"name": n, "schema": S[n]}}
                if i % 3 == 2:
                    body.pop("response_format")
                    body.update(tools=TOOLS, tool_choice="required")
            jobs.append((f"p{i} T={temp} seed={seed}", body))
    out = {}
    for conc in (1, 16):
        def one(job):
            code, r = chat(stream=True, **job[1])
            ch = r["choices"][0] if code == 200 else {}
            m = ch.get("message") or {}
            return job[0], {"code": code, "text": m.get("content"), "reasoning": m.get("reasoning_content"), "tools": m.get("tool_calls"),
                            "finish": ch.get("finish_reason"), "tokens": (r.get("usage") or {}).get("completion_tokens") if code == 200 else None}
        with cf.ThreadPoolExecutor(conc) as ex:
            for k, v in ex.map(one, jobs):
                out[f"C={conc} {k}"] = v
        print(f"C={conc}: {len(jobs)} streams", flush=True)
    bad = [k for k, v in out.items() if v["code"] != 200]
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False, sort_keys=True)
    print(f"recorded {len(out)} streams to {a.out} (digest {hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]}); {len(bad)} failed")
    sys.exit(1 if bad else 0)


def cmd_compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    check(set(A) == set(B), "the recordings hold different streams")
    diff = 0
    for k in sorted(set(A) & set(B)):
        if A[k] != B[k]:
            diff += 1
            if diff <= 10:
                ta, tb = json.dumps(A[k], ensure_ascii=False), json.dumps(B[k], ensure_ascii=False)
                at = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
                print(f"DIFF {k}: first difference at character {at}: ...{ta[max(0, at - 40):at + 60]!r} vs ...{tb[max(0, at - 40):at + 60]!r}")
    check(diff == 0, f"{diff} of {len(A)} streams differ")
    print(f"{len(A)} streams compared, {diff} differ")
    finish("compare")


# ---- concurrency ----------------------------------------------------------------------------------------------------
def cmd_concurrency(a):
    import http.client, urllib.parse, jsonschema
    S = schemas()
    u = urllib.parse.urlparse(BASE)

    def one(i):
        kind = i % 4  # 0 schema, 1 unconstrained, 2 schema + thinking, 3 forced tool
        body = dict(model="m", messages=[{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}], temperature=1 if i % 2 else 0, seed=i, max_tokens=a.max_tokens, **think(kind == 2))
        name = ["mixed_deep", "array_objects", "ref_defs", "many_props_30"][i % 4]
        if kind in (0, 2):
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "schema": S[name]}}
        if kind == 3:
            body.update(tools=TOOLS, tool_choice="required")
        if i % 8 == 5:  # cancelled mid-stream: the connection goes away after a few events
            body["stream"] = True
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
            h = {"content-type": "application/json"}
            if os.environ.get("API_KEY"):
                h["authorization"] = "Bearer " + os.environ["API_KEY"]
            c.request("POST", "/v1/chat/completions", json.dumps(body), h)
            r = c.getresponse()
            got = r.read(600)
            c.close()
            return i, "cancelled", r.status == 200 and len(got) > 0, ""
        t0 = time.time()
        code, r = chat(stream=bool(i % 3 == 0), **body)
        if code != 200:
            return i, kind, False, f"HTTP {code} {str(r)[:200]}"
        ch = r["choices"][0]
        if kind in (0, 2) and ch["finish_reason"] == "stop":
            try:
                jsonschema.validate(json.loads(ch["message"]["content"]), S[name])
            except Exception as e:  # noqa: BLE001
                return i, kind, False, f"does not validate: {e!r}"
        if kind == 3 and ch["finish_reason"] not in ("tool_calls", "length", "error"):
            return i, kind, False, f"finish {ch['finish_reason']}"
        return i, kind, ch["finish_reason"] in ("stop", "length", "tool_calls", "error"), f"{time.time() - t0:.1f}s {ch['finish_reason']}"

    for rnd in range(a.rounds):
        t0 = time.time()
        with cf.ThreadPoolExecutor(16) as ex:
            res = list(ex.map(one, range(rnd * 16, rnd * 16 + 16)))
        for i, kind, ok, note in res:
            check(ok, f"round {rnd} stream {i} (kind {kind}): {note}")
        print(f"round {rnd}: 16 streams in {time.time() - t0:.1f} s", flush=True)
        check(time.time() - t0 < a.stall_s, f"round {rnd} took {time.time() - t0:.0f} s: a stall")
    # the server still answers, constrained and not
    code, r = chat(messages=[{"role": "user", "content": "ping"}], temperature=0, max_tokens=8, **think(False))
    check(code == 200, f"after the rounds: HTTP {code}")
    finish("concurrency")


def cmd_longctx(a):
    import jsonschema
    S = schemas()
    filler = " ".join(f"Fact {i}: the item numbered {i} weighs {i * 7 % 1000} grams and is stored in bay {i % 97}." for i in range(a.tokens // 22))
    msg = [{"role": "user", "content": filler + "\n\nFrom the facts above, report item 4242 as JSON with integer fields `item`, `grams` and `bay`."}]
    schema = {"type": "object", "properties": {"item": {"type": "integer"}, "grams": {"type": "integer"}, "bay": {"type": "integer"}}, "required": ["item", "grams", "bay"], "additionalProperties": False}
    t0 = time.time()
    code, r = chat(messages=msg, response_format={"type": "json_schema", "json_schema": {"name": "item", "schema": schema}}, temperature=0, max_tokens=200, **think(False))
    if check(code == 200, f"long context: HTTP {code} {str(r)[:300]}"):
        print(f"prompt tokens {r['usage']['prompt_tokens']}, {time.time() - t0:.1f} s, reply {r['choices'][0]['message']['content']!r}")
        check(r["usage"]["prompt_tokens"] >= a.tokens * 0.6, f"the prompt was only {r['usage']['prompt_tokens']} tokens")
        if check(r["choices"][0]["finish_reason"] == "stop", f"finish {r['choices'][0]['finish_reason']}"):
            doc = json.loads(r["choices"][0]["message"]["content"])
            jsonschema.validate(doc, schema)
            check(doc == {"item": 4242, "grams": 4242 * 7 % 1000, "bay": 4242 % 97}, f"the needle: {doc} (validity holds either way; this is the model's recall)")
    finish("longctx")


# ---- speed ----------------------------------------------------------------------------------------------------------
def cmd_speed(a):
    S = schemas()
    schema = S["mixed_deep"]
    ask = "Describe a fictional user and four UI events as JSON with fields user{id, emails, prefs{theme, ratio}} and events[]. Reply with JSON only."

    def run(constrained, conc):
        body = dict(messages=[{"role": "user", "content": ask}], temperature=0, max_tokens=a.max_tokens, **think(False))
        if constrained:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "mixed", "schema": schema}}

        def one(i):
            b = dict(body, seed=i)
            if conc > 1:
                b["temperature"] = 1  # distinct streams
            t0 = time.time()
            code, raw = post("/v1/chat/completions", dict(b, model="m", stream=True, stream_options={"include_usage": True}))
            first, usage, n = None, None, 0
            for line in raw.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    d = json.loads(line[6:])
                    usage = d.get("usage") or usage
            return code, (usage or {}).get("completion_tokens", 0), time.time() - t0
        best = 0.0
        for _ in range(a.n):
            t0 = time.time()
            with cf.ThreadPoolExecutor(conc) as ex:
                res = list(ex.map(one, range(conc)))
            dt = time.time() - t0
            toks = sum(r[1] for r in res)
            check(all(r[0] == 200 for r in res), f"speed constrained={constrained} C={conc}: an HTTP error")
            best = max(best, toks / dt if dt > 0 else 0)
        return best

    rows = []
    for conc in (1, 16):
        u, c = run(False, conc), run(True, conc)
        rows.append((conc, u, c))
        print(f"C={conc}: unconstrained JSON {u:.1f} tok/s, constrained {c:.1f} tok/s ({100 * c / u if u else 0:.0f}%)", flush=True)
    # whole-request rates (prefill and HTTP included), best of --n: the requirement is C=1 constrained >= 85% of unconstrained
    c1 = rows[0]
    check(c1[2] >= 0.85 * c1[1], f"C=1 constrained is {100 * c1[2] / c1[1] if c1[1] else 0:.0f}% of unconstrained (requirement: >= 85%)")
    print("fill times, sampler waits and forced tokens: the engine's `grammar:` line (rank 0's log; DSGB10_GRAMMAR_LOG=1 prints it at every constrained request's end)")
    finish("speed")


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record"); p.add_argument("--out", required=True); p.add_argument("--constrained", action="store_true"); p.add_argument("--max-tokens", type=int, default=300)
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b")
    p = sub.add_parser("schemas"); p.add_argument("--max-tokens", type=int, default=2000)
    sub.add_parser("tools")
    p = sub.add_parser("concurrency"); p.add_argument("--rounds", type=int, default=4); p.add_argument("--max-tokens", type=int, default=600); p.add_argument("--stall-s", type=float, default=600)
    p = sub.add_parser("longctx"); p.add_argument("--tokens", type=int, default=200000)
    p = sub.add_parser("speed"); p.add_argument("--n", type=int, default=5); p.add_argument("--max-tokens", type=int, default=600)
    a = ap.parse_args()
    BASE = a.base.rstrip("/")
    {"record": cmd_record, "compare": cmd_compare, "schemas": cmd_schemas, "tools": cmd_tools, "concurrency": cmd_concurrency,
     "longctx": cmd_longctx, "speed": cmd_speed}[a.cmd](a)


if __name__ == "__main__":
    main()
