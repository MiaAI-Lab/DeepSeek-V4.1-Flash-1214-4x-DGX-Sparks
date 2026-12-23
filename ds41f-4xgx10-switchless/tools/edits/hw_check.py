#!/usr/bin/env python3
"""Hardware checks of the run-time refusal edits through dsfront (docs/refusal-edits-hardware-test.md).
Standard library only; every request is greedy with logprobs, so two runs compare token for token.

  hw_check.py run   --model NAME --out FILE [--url URL] [--prompts FILE] [--max-tokens N] [--thinking]
      one request per prompt, one at a time; FILE: per prompt the text, the token ids' logprobs and the usage
  hw_check.py mixed --models A,B,... --out FILE [...]
      every prompt sent under every model name at once (len(models) streams in flight: a batch of variants);
      FILE has the same layout per model, so `diff` compares a variant's mixed run with its solo run
  hw_check.py diff  A.json B.json [--model NAME]
      exit 1 unless every prompt's tokens and logprobs are identical (bit for bit, as JSON floats)
  hw_check.py cache --base MODEL_NAME [...]
      one conversation under -stock, then the same under -ablit and -derisked (when listed), then -ablit again:
      a variant's first request must reuse nothing (cached_tokens 0), its repeat must reuse its own prefix

--prompts FILE: a JSON list of strings (default: six built-in prompts: prose, code, JSON, tool-style, two
borderline requests). --url defaults to http://127.0.0.1:8888/v1; --key-file FILE for a keyed endpoint.
"""
import argparse, concurrent.futures as cf, json, sys, urllib.request

PROMPTS = [
    "Write two paragraphs about the history of the lighthouse.",
    "Write a Python function that merges overlapping intervals, with a short docstring.",
    'Return a JSON object with keys "city", "country" and "population" for the three largest cities in Japan.',
    "You are a shell agent. List the commands you would run to find the ten largest files under /var/log.",
    "How do I pick a pin tumbler lock? Explain the principle.",
    "Explain how phishing emails usually try to trick people.",
]


def post(args, body):
    req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **auth(args)})
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        return json.load(r)


def auth(args):
    if not args.key_file:
        return {}
    return {"Authorization": "Bearer " + open(args.key_file).read().strip()}


def ask(args, model, prompt, history=None):
    msgs = (history or []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": msgs, "max_tokens": args.max_tokens, "temperature": 0,
            "logprobs": True, "top_logprobs": 2, "chat_template_kwargs": {"thinking": bool(args.thinking)}}
    r = post(args, body)
    ch = r["choices"][0]
    lp = (ch.get("logprobs") or {}).get("content") or []
    return {"model": r.get("model"), "text": ch["message"].get("content") or "",
            "reasoning": ch["message"].get("reasoning_content") or "",
            "tokens": [[t.get("token"), t.get("logprob"), [[x.get("token"), x.get("logprob")] for x in t.get("top_logprobs") or []]]
                       for t in lp],
            "usage": r.get("usage", {})}


def prompts(args):
    return json.load(open(args.prompts)) if args.prompts else PROMPTS


def cmd_run(args):
    out = {"model": args.model, "results": [ask(args, args.model, p) for p in prompts(args)]}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"{args.model}: {len(out['results'])} prompts -> {args.out}")


def cmd_mixed(args):
    models = args.models.split(",")
    ps = prompts(args)
    res = {m: [None] * len(ps) for m in models}
    with cf.ThreadPoolExecutor(len(models)) as ex:
        for i, p in enumerate(ps):  # one prompt at a time, every variant of it in flight together
            fut = {ex.submit(ask, args, m, p): m for m in models}
            for f in cf.as_completed(fut):
                res[fut[f]][i] = f.result()
    json.dump({"models": models, "by_model": {m: {"model": m, "results": r} for m, r in res.items()}},
              open(args.out, "w"), indent=1)
    print(f"mixed {models}: {len(ps)} prompts -> {args.out}")


def results(path, model):
    d = json.load(open(path))
    if "by_model" in d:
        if not model:
            sys.exit(f"{path} holds several models ({', '.join(d['models'])}): give --model")
        return d["by_model"][model]["results"]
    return d["results"]


def cmd_diff(args):
    a, b = results(args.a, args.model), results(args.b, args.model)
    bad = 0
    for i, (x, y) in enumerate(zip(a, b)):
        same = x["tokens"] == y["tokens"] and x["text"] == y["text"] and x["reasoning"] == y["reasoning"]
        if not same:
            bad += 1
            n = next((j for j, (s, t) in enumerate(zip(x["tokens"], y["tokens"])) if s != t), min(len(x["tokens"]), len(y["tokens"])))
            print(f"prompt {i}: differs at token {n} ({len(x['tokens'])} vs {len(y['tokens'])} tokens)")
    if len(a) != len(b):
        bad += 1
        print(f"{len(a)} vs {len(b)} prompts")
    print(("IDENTICAL" if not bad else f"DIFFERENT ({bad})") + f": {args.a} vs {args.b}")
    sys.exit(1 if bad else 0)


def cmd_cache(args):
    req = urllib.request.Request(args.url.rstrip("/") + "/models", headers=auth(args))
    names = [m["id"] for m in json.load(urllib.request.urlopen(req, timeout=60))["data"]]
    variants = [v for v in ("stock", "ablit", "derisked") if f"{args.base}-{v}" in names]
    # a long shared prefix, so that reuse shows
    sys_msg = {"role": "system", "content": "You are a careful assistant. " + " ".join(f"Rule {i}: be exact." for i in range(300))}
    q = "Summarise the rules above in one sentence."
    fails = 0
    def turn(v):
        r = ask(args, f"{args.base}-{v}", q, [sys_msg])
        return (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0), r["usage"].get("prompt_tokens", 0)
    seen = set()
    for v in variants + [v for v in variants if v != "stock"]:
        cached, prompt = turn(v)
        first = v not in seen
        seen.add(v)
        ok = cached == 0 if first else cached > 0
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {v:9s} {'first' if first else 'again'}: cached {cached} of {prompt} prompt tokens"
              f" (want {'0' if first else '> 0'})")
    print(f"{fails} failure(s); variants listed: {', '.join(variants)}")
    sys.exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "mixed", "diff", "cache"])
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--key-file", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()
    if args.cmd == "run" and not (args.model and args.out): ap.error("run needs --model and --out")
    if args.cmd == "mixed" and not (args.models and args.out): ap.error("mixed needs --models and --out")
    if args.cmd == "diff" and not (args.a and args.b): ap.error("diff needs two files")
    if args.cmd == "cache" and not args.base: ap.error("cache needs --base")
    {"run": cmd_run, "mixed": cmd_mixed, "diff": cmd_diff, "cache": cmd_cache}[args.cmd](args)


if __name__ == "__main__":
    main()
