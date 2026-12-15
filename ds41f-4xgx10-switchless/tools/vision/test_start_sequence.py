"""Every start of the encoder, run for real, and what must hold in each (tools/vision/vision_encoder.py).

    python3 -m unittest discover -s tools/vision -p test_start_sequence.py -v

Needs Pillow only: no torch, no model, no GPU, no network beyond loopback. vision_encoder.py is started as
the launcher starts it (`python vision_encoder.py --model .. --host .. --port ..`), once per point of the
universe below, with PYTHONPATH pointing at a sitecustomize.py (STUB, written to a temporary directory)
that puts stand-ins in sys.modules for torch, safetensors and the checkpoint's two modules, and replaces
the clock. Everything of vision_encoder.py itself runs: its `__main__` block, warm(), load(), measure(),
encode(), handle(), the server and the unloader.

Each stand-in call (a weight file opened, an image measured, the ViT called, synchronize, empty_cache, the
unloader's 30 s sleep) first reports to this test over loopback and waits for its answer; the answer may
tell it to raise, and moves the process's clock. While the main thread waits there, the test tries to
connect to the encoder's port and to bind it, which is how "nothing is accepted before the warm-up has
ended" and "the port is bound first" are seen. The stand-in tensors keep the two numbers torch's allocator
keeps on the GPU: bytes in use, and bytes freed but still held until empty_cache.

The universe (ENUMERATED below; one value per line, with why it is there):
  VISION_PRELOAD unset      the launcher's case
                 1          docs/vision.md's docker line: weights loaded before the bind, fatal if that fails
  weights        ok
                 once       the first read fails, the next works (memory taken by the engine at start)
                 always     no checkpoint, no GPU
  measure        ok | raises   the image step before the ViT (CPU side)
  ViT            ok | raises   the encode itself (the first CUDA work)
  port           free
                 listening  an encoder already serves there
                 bound      an encoder is there and still in its own warm-up (bound, not listening).
                            Linux lets a second SO_REUSEADDR socket bind such a port and listen on it (the
                            first one's listen then fails), so there this start goes on and serves, and is
                            checked like one on a free port; elsewhere it ends at the bind (REBIND below)
  idle unload    off        --idle-unload-s 0, the launcher's case
                 before     the idle period ends before the first request
                 after      it ends after the first request; another image comes then
  first request  warm       the very bytes the warm-up encodes (a cache entry left by it would answer this)
                 other      another grid
A client that connects before the bind, during the warm-up and after the port listens is not a dimension:
a connection is tried at every step of every start. When the port is taken the process ends before it
serves, so the idle and request dimensions are one point there. The start is always slow (each step of it
takes 1000 s on the process's clock, ten idle periods): a fast start is the case where the idle clock's
reset cannot be seen.
"""
import base64
import io
import itertools
import json
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "vision_encoder.py")
BASE = "93d1e1196ba38188504d57c2253837c25e9bef24"  # main before the warm-up: the reference for "as on main"
IDLE_S = 100
REBIND = sys.platform == "linux"  # a port that is bound and not listening can be bound again
SLOW = 1000  # what each step of a start takes on the process's clock

STUB = r'''
import json, os, socket, sys, threading, time, types, weakref

_ctl = ("127.0.0.1", int(os.environ["STUB_CTL"]))
_real_time, _real_sleep = time.time, time.sleep
_clock = [0.0]
_gpu = {"allocated": 0, "cached": 0}
_live = weakref.WeakSet()


def _prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


class Tensor:
    def __init__(self, shape, tag, device="cpu"):
        self.shape, self.tag, self.device = tuple(shape), tag, device
        self.nbytes = 2 * _prod(self.shape)
        if device == "cuda":
            _gpu["allocated"] += self.nbytes
        _live.add(self)

    def __del__(self):
        if self.device == "cuda":  # as torch: freed memory stays with the allocator until empty_cache
            _gpu["allocated"] -= self.nbytes
            _gpu["cached"] += self.nbytes

    __hash__ = object.__hash__

    def __eq__(self, other):
        return Tensor(self.shape, "mask", self.device)

    def __setitem__(self, k, v):
        pass

    def numel(self):
        return _prod(self.shape)

    def to(self, *a):
        return self if "cuda" not in a or self.device == "cuda" else Tensor(self.shape, self.tag, "cuda")

    def view(self, dtype):
        return self

    def cpu(self):
        return Tensor(self.shape, self.tag, "cpu")

    def numpy(self):
        return self

    def tobytes(self):
        return bytes(self.nbytes)


def snapshot():
    g = getattr(sys.modules.get("__main__"), "__dict__", {})
    live = {}
    for t in list(_live):
        live[t.tag] = live.get(t.tag, 0) + 1
    return {"cache_len": len(g["_cache"]) if "_cache" in g else None, "cache_bytes": g.get("_cache_bytes"),
            "loaded": g.get("_model") is not None, "locked": g["_lock"].locked() if "_lock" in g else None,
            "idle_for": time.time() - g["_last"] if "_last" in g else None,
            "allocated": _gpu["allocated"], "cached": _gpu["cached"], "live": live}


def _thread():
    t = threading.current_thread()
    if t is threading.main_thread():
        return "main"
    return "unloader" if "unloader" in t.name else "handler"


def event(name, **kw):
    """Tell the test where the process is and do what it answers: go on, or raise."""
    s = socket.create_connection(_ctl)
    f = s.makefile("rw")
    f.write(json.dumps(dict(kw, name=name, thread=_thread(), snap=snapshot())) + "\n")
    f.flush()
    line = f.readline()
    s.close()
    r = json.loads(line) if line else {}
    _clock[0] += r.get("advance", 0)
    if r.get("raise"):
        raise {"OSError": OSError, "ValueError": ValueError, "RuntimeError": RuntimeError}[r["raise"]](
            "stand-in: %s fails" % name)


def _probe(srv):
    while True:
        c, _ = srv.accept()
        f = c.makefile("rw")
        _clock[0] += json.loads(f.readline()).get("advance", 0)
        f.write(json.dumps(snapshot()) + "\n")
        f.flush()
        c.close()


time.time = lambda: _real_time() + _clock[0]
time.sleep = lambda s: event("tick") if s == 30 else _real_sleep(s)  # 30: the unloader's period

torch = types.ModuleType("torch")
torch.bfloat16, torch.int16 = "bfloat16", "int16"
torch.inference_mode = lambda: (lambda f: f)


class _Device:
    def __init__(self, name):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _empty_cache():
    _gpu["cached"] = 0
    event("empty_cache")


torch.device = _Device
torch.set_default_dtype = torch.set_default_device = lambda x: None
torch.empty = lambda shape, dtype=None, device="cpu": Tensor(shape, "span", device)
torch.cuda = types.SimpleNamespace(synchronize=lambda: event("synchronize"), is_available=lambda: True,
                                   empty_cache=_empty_cache, memory_allocated=lambda: _gpu["allocated"])
torch.nn = types.ModuleType("torch.nn")
torch.nn.functional = types.ModuleType("torch.nn.functional")
torch.nn.functional.scaled_dot_product_attention = None

safetensors = types.ModuleType("safetensors")


class _File:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_tensor(self, k):
        return Tensor((64,), "weight")


def _safe_open(path, framework=None, device=None):
    event("load")
    return _File()


safetensors.safe_open = _safe_open

vision = types.ModuleType("vision")
vision.F = None


class _Net:
    def __init__(self, args):
        self.w = Tensor((64,), "weight", "cuda")

    def load_state_dict(self, sd, strict=False):
        assert strict and len(sd) == 1, sd

    def eval(self):
        pass


class ViT(_Net):
    def __call__(self, patches, h, w):
        event("encode")
        return Tensor((h * w, 8), "feats", "cuda")


class Aligner(_Net):
    def __call__(self, x, h, w):
        return Tensor(((h // 3) * (w // 3), 8), "feats", "cuda")


vision.ViT, vision.Aligner = ViT, Aligner

ip = types.ModuleType("image_processor")
ip.IMAGE_START, ip.IMAGE, ip.IMAGE_NEW_LINE, ip.IMAGE_END = 1, 2, 3, 4


def _load_image_bytes(record):
    import base64
    return base64.b64decode(record.get("data") or record.get("url", "").split(",", 1)[-1])


def _load_image(record, args):
    import io
    from PIL import Image
    w, h = Image.open(io.BytesIO(record["data"])).size
    event("measure", size=[w, h], png=record["data"][:4] == b"\x89PNG")
    lw, lh = max(13, w // 16), max(13, h // 16)  # 13 x 13: the smallest grid, as vision_min_pixels gives
    return Tensor((9 * lw * lh, 6), "patches", "cuda"), 3 * lh, 3 * lw, lh, lw


ip.load_image_bytes, ip.load_image = _load_image_bytes, _load_image
ip.image_token_types = lambda h, w: Tensor((h * (w + 1) + 2,), "types", "cuda")

sys.modules.update({"torch": torch, "torch.nn": torch.nn, "torch.nn.functional": torch.nn.functional,
                    "safetensors": safetensors, "vision": vision, "image_processor": ip})

_srv = socket.socket()
_srv.bind(("127.0.0.1", 0))
_srv.listen(8)
threading.Thread(target=_probe, args=(_srv,), daemon=True).start()
event("hello", probe=_srv.getsockname()[1])
'''


def png(size, colour):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "PNG")
    return buf.getvalue()


IMAGES = {"warm": png((64, 64), (127, 127, 127)),  # byte for byte what warm() makes
          "other": png((320, 208), (1, 2, 3)),
          "third": png((160, 160), (9, 9, 9))}
ROWS = {"warm": 13 * 14 + 2, "other": 13 * 21 + 2, "third": 13 * 14 + 2}

_ports = itertools.count(10000 + os.getpid() * 37 % 20000)  # below every ephemeral range
_ports_lock = threading.Lock()


def bindable(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def held_port():
    """A port nobody has, held as an encoder holds its own (SO_REUSEADDR), not yet listening."""
    with _ports_lock:
        for port in _ports:
            s = socket.socket()
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                if bindable(port):
                    s.bind(("127.0.0.1", port))
                    return s, port
            except OSError:
                pass
            s.close()


def connects(port):
    """What the launcher's readiness check does (scripts/common.sh): True, or how it failed."""
    try:
        socket.create_connection(("127.0.0.1", port), 0.25).close()
        return True
    except ConnectionRefusedError:  # nothing bound; on Linux also bound and not listening
        return "refused"
    except TimeoutError:  # macOS drops the SYN to a port that is bound and not listening
        return "timeout"


def enumerate_universe():
    points = []
    for preload, load, measure, vit, port in itertools.product(
            (False, True), ("ok", "once", "always"), ("ok", "raises"), ("ok", "raises"),
            ("free", "listening", "bound")):
        tails = itertools.product(("off", "before", "after"), ("warm", "other")) if port == "free" else [("off", "warm")]
        for idle, first in tails:
            points.append(dict(preload=preload, load=load, measure=measure, vit=vit, port=port,
                               idle=idle, first=first))
    return points


def name(pt):
    return " ".join("%s=%s" % (k, {True: "1", False: "0"}.get(v, v)) for k, v in pt.items())


def run(script, pt, stubs, model):
    """One start of `script` at one point; everything seen, for check()."""
    plan, events, ticks, state = pt, [], queue.Queue(), {"phase": "start", "loads": 0, "probe": None}
    occupant, port = held_port()
    if pt["port"] == "free":
        occupant = occupant.close()
    elif pt["port"] == "listening":
        occupant.listen(1)
    ctl = socket.socket()
    ctl.bind(("127.0.0.1", 0))
    ctl.listen(64)

    def serve():
        while True:
            try:
                conn, _ = ctl.accept()
            except OSError:
                return
            f = conn.makefile("rw")
            ev = json.loads(f.readline())
            ev["phase"] = state["phase"]
            reply = {}
            if ev["name"] == "hello":
                state["probe"] = ev["probe"]
            if ev["thread"] == "main":
                reply["advance"] = SLOW
                if pt["port"] == "free":
                    ev["connect"], ev["bound"] = connects(port), not bindable(port)
            if ev["name"] == "load":
                state["loads"] += 1
                if plan["load"] == "always" or (plan["load"] == "once" and state["loads"] == 1):
                    reply["raise"] = "OSError"
            if ev["name"] == "measure" and plan["measure"] == "raises":
                reply["raise"] = "ValueError"
            if ev["name"] == "encode" and plan["vit"] == "raises":
                reply["raise"] = "RuntimeError"
            events.append(ev)
            if ev["name"] == "tick":
                ticks.put((conn, f))  # the unloader sleeps until tick() below
                continue
            f.write(json.dumps(reply) + "\n")
            f.flush()
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    env = {k: v for k, v in os.environ.items() if k != "VISION_PRELOAD"}
    env.update(PYTHONPATH=stubs, STUB_CTL=str(ctl.getsockname()[1]), PYTHONDONTWRITEBYTECODE="1")
    if pt["preload"]:
        env["VISION_PRELOAD"] = "1"
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen([sys.executable, script, "--model", model, "--host", "127.0.0.1", "--port", str(port),
                             "--max-images", "100", "--max-rows", "40000", "--cache-mb", "1",
                             "--idle-unload-s", str(0 if pt["idle"] == "off" else IDLE_S)],
                            env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    res = {"pt": pt, "events": events, "ready": False, "s0": None, "ticks": [], "replies": [], "exit": None}

    def probe(advance=0):
        s = socket.create_connection(("127.0.0.1", state["probe"]), 10)
        f = s.makefile("rw")
        f.write(json.dumps({"advance": advance}) + "\n")
        f.flush()
        snap = json.loads(f.readline())
        s.close()
        return snap

    def tick(advance):
        """The clock moves on, the unloader wakes once and is back asleep: what it did."""
        try:
            conn, f = ticks.get(timeout=10)
            before = probe(advance)
            n = len(events)
            f.write("{}\n")
            f.flush()
            conn.close()
            again = ticks.get(timeout=10)
            ticks.put(again)
            after = probe()
        except (queue.Empty, OSError, ValueError):
            res["ticks"].append({"error": "the unloader did not come"})
            return
        res["ticks"].append({"was_loaded": before["loaded"], "unloaded": before["loaded"] and not after["loaded"],
                             "idle_for": before["idle_for"], "after": after,
                             "events": [e["name"] for e in events[n:] if e["thread"] == "unloader" and e["name"] != "tick"]})

    def request(which, phase):
        state["phase"] = phase
        body = json.dumps({"images": [{"data": base64.b64encode(IMAGES[which]).decode()}]}).encode()
        try:
            s = socket.create_connection(("127.0.0.1", port), 10)
            s.settimeout(10)
            f = s.makefile("rwb")
            f.write(struct.pack("<I", len(body)) + body)
            f.flush()
            hdr = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
            data = f.read(struct.unpack("<Q", f.read(8))[0])
            s.close()
        except (OSError, struct.error, ValueError) as e:
            res["replies"].append({"no_reply": type(e).__name__})
            return
        for im in hdr.get("images", []):
            im.pop("ms"), im.pop("hash")
        res["replies"].append({"hdr": hdr, "data": len(data), "image": which,
                               "events": [e["name"] for e in events if e["phase"] == phase and e["thread"] == "handler"]})

    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:  # the launcher's loop: is the pid there, does the port accept
            if proc.poll() is not None:
                break
            if pt["port"] != "listening" and connects(port) is True:  # (a listening occupant would answer)
                res["ready"] = True
                break
            time.sleep(0.005)
        if res["ready"]:
            res["s0"] = probe()
            if pt["idle"] == "before":
                state["phase"] = "idle"
                tick(IDLE_S - 1)
                tick(2)
            request(pt["first"], "first")
            if pt["idle"] == "after":
                state["phase"] = "idle"
                tick(IDLE_S - 1)
                tick(2)
                request("third", "next")
        res["exit"] = proc.poll()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        ctl.close()
        while not ticks.empty():
            ticks.get()[0].close()
        if occupant is not None:
            occupant.close()
    log.seek(0)
    text = log.read().decode(errors="replace")
    log.close()
    res["traceback"] = "Traceback" in text
    lines = [ln for ln in text.splitlines() if re.match(r"\d\d:\d\d:\d\d ", ln)]
    if res["exit"] is not None and text.strip():
        lines.append("00:00:00 " + text.strip().splitlines()[-1])
    res["out"] = [re.sub(r"\d+\.\d+|\d+(?= ms)", "N", ln[9:]).replace(":%d" % port, ":PORT") for ln in lines]
    return res


def start(res):
    """What a start shows up to the moment the port accepts."""
    s0 = dict(res["s0"], idle_for=None) if res["s0"] else None
    return (res["exit"], res["ready"], res["traceback"], s0,
            [(e["name"], e["thread"], e.get("connect") is True, e.get("bound"), e["snap"]["locked"])
             for e in res["events"] if e["phase"] == "start" and e["thread"] != "unloader"])


def reference(pt):
    """The point main's file is run at, for the first request to be compared with: the same, except that a
    read of the weights which fails once has, here, already failed in the warm-up."""
    spent = not pt["preload"] and pt["measure"] == "ok" and pt["load"] == "once"
    return dict(pt, load="ok" if spent else pt["load"])


def check(res, main):
    """The invariants, by number, that this run breaks: [(number, what)]. `main` is main at reference(pt)."""
    pt, ev, bad = res["pt"], res["events"], []
    out = "\n".join(res["out"])
    mains = [e for e in ev if e["thread"] == "main" and e["name"] != "hello"]
    work = [e["name"] for e in mains if e["name"] in ("load", "measure", "encode")]
    taken = pt["port"] == "listening" or (pt["port"] == "bound" and not REBIND)
    dies = taken or (pt["preload"] and pt["load"] != "ok")
    warm_runs = not dies
    warm_fails = warm_runs and (pt["measure"] == "raises" or pt["vit"] == "raises" or pt["load"] != "ok")
    loaded = not dies and (pt["preload"] or (pt["measure"] == "ok" and pt["load"] == "ok"))
    first = res["replies"][0] if res["replies"] else None
    can = pt["measure"] == "ok" and pt["vit"] == "ok"  # then a request succeeds once the weights can be read

    # 1. Nothing is accepted before the warm-up has ended, well or badly.
    for e in ev:
        if e["thread"] == "main" and e.get("connect") is True:
            bad.append((1, "a connection was accepted while the start was at '%s' (%s)" % (e["name"], e["connect"])))
            break
    if "warm-up" in out and "listening on" in out and out.index("listening on") < out.index("warm-up"):
        bad.append((1, "'listening' is logged before the warm-up's line"))

    # 2. A taken port ends the process at once: before any work without PRELOAD, and before any warm-up with it.
    if taken:
        allowed = ["load"] if pt["preload"] else []
        if res["exit"] in (None, 0) or work != allowed[:len(work)]:
            bad.append((2, "the port was taken: exit %s after %s" % (res["exit"], work or "no work")))
    for e in mains:  # and the bind comes before everything but PRELOAD's load
        if "bound" in e and e["bound"] != (not (pt["preload"] and e is mains[0] and e["name"] == "load")):
            bad.append((2, "at '%s' the port was %sbound" % (e["name"], "" if e["bound"] else "not ")))
            break

    # 9. What the launcher looks at: the pid is gone with a non-zero code and the port never accepted,
    #    or the pid stays and the port accepts.
    if dies:
        if res["exit"] in (None, 0) or res["ready"] or "listening on" in out or not res["traceback"]:
            bad.append((9, "should have ended with an error: exit %s, ready %s" % (res["exit"], res["ready"])))
        # 6. A start that ends before the warm-up (PRELOAD's load fails, the port is taken) is main's, step for step.
        if (start(res), res["out"]) != (start(main), main["out"]):
            bad.append((6, "not main's start: %s %s, on main %s %s" % (start(res), res["out"], start(main), main["out"])))
        return bad
    if res["exit"] is not None or not res["ready"] or "listening on" not in out or res["traceback"]:
        bad.append((9, "should be serving: exit %s, ready %s, log %s" % (res["exit"], res["ready"], res["out"][-2:])))
        return bad
    s0 = res["s0"]

    # 3. A failed warm-up is logged, does not stop the encoder, and the first request is main's.
    #    10. The log lines docs/vision.md gives, and the image it describes.
    if ("warm-up failed" in out) != warm_fails:
        bad.append((3, "warm-up %s, the log: %s" % ("fails" if warm_fails else "does not fail", res["out"])))
    if ("warm-up: 13x13 tokens (184 rows) in N s" in out) != (warm_runs and not warm_fails):
        bad.append((10, "the warm-up's line: %s" % res["out"]))
    sizes = [(e["size"], e["png"]) for e in mains if e["name"] == "measure"]
    if sizes != ([([64, 64], True)] if warm_runs else []):
        bad.append((10, "the warm-up measured %s" % sizes))
    if first is None or "hdr" not in first:
        bad.append((3, "the first request got no reply: %s" % first))
        return bad
    if first["hdr"] != main["replies"][0]["hdr"] or first["data"] != main["replies"][0]["data"]:
        bad.append((3, "the first reply %s, on main %s" % (first["hdr"], main["replies"][0]["hdr"])))
    if first["hdr"]["ok"] != (can and reference(pt)["load"] == "ok"):
        bad.append((3, "the first reply: %s" % first["hdr"]))
    if first["hdr"]["ok"] and (first["hdr"]["images"][0]["rows"], first["data"]) != (ROWS[pt["first"]], ROWS[pt["first"]] * 16):
        bad.append((3, "the first reply's rows: %s, %d B" % (first["hdr"], first["data"])))

    # 4. After the start the row cache is empty, and the warm-up's own image is not answered from it.
    if (s0["cache_len"], s0["cache_bytes"]) != (0, 0):
        bad.append((4, "the cache after the start: %d images, %d B" % (s0["cache_len"], s0["cache_bytes"])))
    if first["hdr"]["ok"] and (first["hdr"]["images"][0].get("cached") or "encode" not in first["events"]):
        bad.append((4, "the first request was answered from the cache: %s" % first["hdr"]))

    # 5. After a warm-up that worked, the weights are there and the first request reads none.
    if s0["loaded"] != loaded:
        bad.append((5, "weights loaded at the start: %s" % s0["loaded"]))
    unloaded_first = pt["idle"] == "before" and loaded
    if ("load" in first["events"]) != (pt["measure"] == "ok" and (not loaded or unloaded_first)):
        bad.append((5, "the first request's steps: %s" % first["events"]))

    # 7. The unloader starts when the start is over, unloads no earlier than the idle period after the port
    #    listens (or after the last reply), then does unload, and the next request reads the weights again.
    if mains and any(e["name"] == "tick" and e is not ev[-1] and ev.index(e) < ev.index(mains[-1]) for e in ev):
        bad.append((7, "the unloader ran before the start was over"))
    if pt["idle"] != "off":
        t = res["ticks"]
        was = loaded or (pt["idle"] == "after" and pt["measure"] == "ok" and reference(pt)["load"] == "ok")
        if len(t) != 2 or "error" in t[0] or "error" in t[1]:
            bad.append((7, "the unloader: %s" % t))
        else:
            if t[0]["unloaded"] or t[0]["events"]:
                bad.append((7, "unloaded %.0f s after it was last used, the period is %d s" % (t[0]["idle_for"], IDLE_S)))
            if (t[0]["was_loaded"], t[1]["unloaded"]) != (was, was):
                bad.append((7, "past the period: weights were there %s, unloaded %s" % (t[0]["was_loaded"], t[1]["unloaded"])))
            if t[1]["unloaded"] and (t[1]["after"]["allocated"], t[1]["after"]["cached"], t[1]["after"]["live"]) != (0, 0, {}):
                bad.append((7, "after the unload the GPU holds %s" % t[1]["after"]))
            nxt = first if pt["idle"] == "before" else (res["replies"][1] if len(res["replies"]) > 1 else {})
            if "hdr" not in nxt:
                bad.append((7, "the request after the unload got no reply"))
            elif pt["idle"] == "after":
                ok = can and (pt["load"] == "ok" or (pt["load"] == "once" and "load" in work + first["events"]))
                if nxt["hdr"]["ok"] != ok or ("load" in nxt["events"]) != (pt["measure"] == "ok"):
                    bad.append((7, "the request after the unload: %s, steps %s" % (nxt["hdr"], nxt["events"])))

    # 8. Nothing of the warm-up's image is kept: no tensor alive but the weights, and after a warm-up that
    #    worked not a byte the allocator still holds.
    if set(s0["live"]) - {"weight"} or (not s0["loaded"] and s0["allocated"]):
        bad.append((8, "alive after the start: %s, %d B in use" % (s0["live"], s0["allocated"])))
    if not warm_fails and s0["cached"]:
        bad.append((8, "%d B freed but still held by the allocator after the start" % s0["cached"]))

    # 11. The ViT and the image step run under the lock, in the warm-up as in a request.
    for e in ev:
        if e["name"] in ("measure", "encode") and not e["snap"]["locked"]:
            bad.append((11, "'%s' ran without the lock (%s thread)" % (e["name"], e["thread"])))
            break
    return bad


class StartSequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vision-start-")
        stubs, model, base = (os.path.join(cls.tmp, d) for d in ("stubs", "model", "base"))
        os.makedirs(stubs), os.makedirs(os.path.join(model, "inference")), os.makedirs(base)
        with open(os.path.join(stubs, "sitecustomize.py"), "w") as f:
            f.write(STUB)
        with open(os.path.join(model, "inference", "config.json"), "w") as f:
            json.dump({"vision_n_layers": 1}, f)
        with open(os.path.join(model, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": dict.fromkeys(
                ("vision.w", "aligner.w", "image_start", "image_newline", "image_end", "llm.w"), "model-0.safetensors")}, f)
        main_script = os.path.join(base, "vision_encoder.py")
        given = os.environ.get("START_BASE_FILE")  # main's vision_encoder.py, where there is no git
        if given:
            shutil.copy(given, main_script)
        else:
            src = subprocess.run(["git", "-C", HERE, "show", BASE + ":./vision_encoder.py"], capture_output=True)
            if src.returncode:
                raise unittest.SkipTest("main's vision_encoder.py (%s) is not in this clone" % BASE[:7])
            with open(main_script, "wb") as f:
                f.write(src.stdout)
        shutil.copy(os.path.join(HERE, "jpeg_recovery.py"), base)

        cls.universe = enumerate_universe()
        refs = {name(reference(pt)): reference(pt) for pt in cls.universe}
        cls.runs, cls.mains, cls.bad = [], {}, {}
        with ThreadPoolExecutor(int(os.environ.get("START_JOBS", "8"))) as pool:
            for k, r in zip(refs, pool.map(lambda pt: run(main_script, pt, stubs, model), refs.values())):
                cls.mains[k] = r
            for i in range(0, len(cls.universe), 16):
                for r in pool.map(lambda pt: run(SCRIPT, pt, stubs, model), cls.universe[i:i + 16]):
                    cls.runs.append(r)
                    try:
                        found = check(r, cls.mains[name(reference(r["pt"]))])
                    except Exception as e:  # noqa: BLE001  (a run so far from the expected that check() cannot read it)
                        found = [(0, "the run could not be checked: %r" % e)]
                    for n, what in found:
                        cls.bad.setdefault(n, []).append((name(r["pt"]), what))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def holds(self, *numbers):
        for n in numbers + (0,):
            cases = sorted(self.bad.get(n, []), key=lambda c: (len(c[0]), c))
            if cases:
                self.fail("INVARIANT %d broken in %d runs; the first: [%s] %s" % (n, len(cases), *cases[0]))

    def test_00_the_whole_universe_was_run(self):
        self.assertEqual(len(self.runs), len(self.universe))
        self.assertEqual(len(self.universe), 192)
        self.assertEqual(len({name(pt) for pt in self.universe}), 192, "no point twice")
        self.assertEqual(len(self.mains), 176, "and main at each point it is compared at")
        runs, n = self.runs, lambda f: sum(1 for r in self.runs if f(r))
        seen = {
            "serving": n(lambda r: r["ready"]),
            "ended at the start": n(lambda r: r["exit"] is not None),
            "warm-up failed and served": n(lambda r: r["ready"] and "warm-up failed" in "".join(r["out"])),
            "warm-up worked": n(lambda r: "warm-up: 13x13" in "".join(r["out"])),
            "connections tried during a start": sum(1 for r in runs for e in r["events"] if "connect" in e),
            "  of them refused": sum(1 for r in runs for e in r["events"] if e.get("connect") == "refused"),
            "  of them unanswered": sum(1 for r in runs for e in r["events"] if e.get("connect") == "timeout"),
            "first requests answered ok": n(lambda r: r["replies"] and r["replies"][0].get("hdr", {}).get("ok")),
            "first requests answered with an error": n(lambda r: r["replies"] and r["replies"][0].get("hdr", {}).get("ok") is False),
            "unloads": sum(1 for r in runs for t in r["ticks"] if t.get("unloaded")),
            "looks of the unloader that kept the weights": sum(1 for r in runs for t in r["ticks"] if t.get("was_loaded") and not t.get("unloaded")),
            "requests that read the weights again after an unload": n(lambda r: any(t.get("unloaded") for t in r["ticks"]) and "load" in r["replies"][-1].get("events", [])),
            "bytes left with the allocator by a failed warm-up, at most": max(r["s0"]["cached"] for r in runs if r["s0"]),
        }
        print("\n" + "\n".join("  %-62s %d" % kv for kv in seen.items()), file=sys.stderr)
        floors = {"serving": 96, "ended at the start": 80 if REBIND else 96, "warm-up failed and served": 84,
                  "warm-up worked": 12, "connections tried during a start": 400, "first requests answered ok": 18,
                  "first requests answered with an error": 78, "unloads": 28,
                  "looks of the unloader that kept the weights": 28,
                  "requests that read the weights again after an unload": 20}
        for k, floor in floors.items():
            self.assertGreaterEqual(seen[k], floor, k)

    def test_01_nothing_is_accepted_before_the_warm_up_has_ended(self):
        self.holds(1)

    def test_02_a_taken_port_ends_the_start_at_once_and_the_bind_comes_first(self):
        self.holds(2)

    def test_03_a_failed_warm_up_is_logged_and_the_first_request_is_mains(self):
        self.holds(3)

    def test_04_the_row_cache_is_empty_after_the_start(self):
        self.holds(4)

    def test_05_after_a_warm_up_the_first_request_reads_no_weights(self):
        self.holds(5)

    def test_06_a_start_that_ends_before_the_bind_is_mains(self):
        self.holds(6)

    def test_07_the_idle_period_starts_when_the_port_listens(self):
        self.holds(7)

    def test_08_nothing_of_the_warm_up_image_is_kept(self):
        self.holds(8)

    def test_09_the_pid_and_the_port_tell_the_launcher_the_truth(self):
        self.holds(9)

    def test_10_what_the_docs_say(self):
        self.holds(10)

    def test_11_the_warm_up_takes_the_lock(self):
        self.holds(11)


if __name__ == "__main__":
    unittest.main()
