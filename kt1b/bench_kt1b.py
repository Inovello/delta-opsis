#!/usr/bin/env python3
"""KT-1B benchmark against ONE running OpenAI-compatible server. Needs only Python 3.9+ and Pillow. Starts and stops nothing.

  python bench_kt1b.py --engine vllm --url http://127.0.0.1:8000/v1 --tag vllm_a --usd-per-hour 1.39 --max-minutes 14 --ids ab

Chat layout since Pod 1 (the three cures, POD1B-PLAN.md):
  1) corrected instruction: "pick the latest image that shows the spot" instead of "outside updated regions -> pick 0"
  2) every question ends with one line: x and y are 0-1000 of that image, never pixels
  3) a full screen always starts a FRESH chat (it becomes Image 0 and the question comes with it), and no chat goes on without end:
     speed phases = 1 full screen + 7 delta steps; flows = a fresh chat after 7 questions, exactly as measured locally (so 6 delta steps after a full-screen question)
Phases:
  gate0     1) full 3,600 image tokens  2) thinking off  3) the chat stays cached when a NEW image is appended (first send)  4) it survives an interleaved solo call.
            Any failure -> exit 3, nothing else runs (--force overrides for debugging). 5) picture ids (vLLM): not a gate; if they do not work, all pictures are sent as data
  fallback  full-screen steps: a fresh chat with the current screen and a click question. Runs FIRST
  delta     chats of 1 full screen + 7 steps: 240, 420, 420 in 3 crops ("420x3"), 720, 1000, 1500 tokens. With --ids ab, chats with and without picture ids take turns
  flows     accuracy: 20 click flows through 4 synthetic apps (pack/flows), 20 clicks each; arm `cured` = the layout above, `tall` = the same with crops at least 450 px high, `base` = Pod 1's old layout
  solo, control, state   as on Pod 1: second looks, text-only steps, warm answers vs cold replays (Strata needs a second server without caches: --phases state_cold)
The 4-tile full screens are gone for good: 11.7 points of accuracy for 82 ms.

Cache gate: --cache-gate share (default) = at least 95% of the previous prompt is reused. --cache-gate block = every whole block of it: cached >= (previous - 1) // BLOCK * BLOCK.
The -1 is vLLM's own rule: a prompt that ends exactly on a boundary is reused one unit less (Pod 1: all 9 such turns, none of the other 541).
Every image is new to the server (uniqueness is enforced; flows excepted, where screens belong together), so no picture cache can fake a fast step.
Malformed answers are recorded as malformed, HTTP errors stop the run. One exception, always marked in the row (`resent`) and left out of the times: a picture id the server
no longer knows is sent again as data. Raw rows: <out>/<tag>/raw.jsonl
On vLLM the server's own clock is read from /metrics after every request (never inside the timer) and stored in the row (`server`); full copies before and after each phase: metrics/
meta.json is written before the first request and again after every phase, so it exists after any error, Ctrl-C or a killed pod.
Exit codes: 0 done, 3 gate failed, 4 time/money limit, 1 anything else (what happened is in meta.json: "stopped", "error").
"""
import argparse
import atexit
import base64
import hashlib
import http.client
import io
import json
import math
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
FULL = (0, 0, 2560, 1440)
SHAPE = {200: (640, 320), 240: (640, 384), 420: (896, 480), 720: (1152, 640), 1000: (1280, 800), 1500: (1600, 960), 3600: (2560, 1440), 140: (448, 320)}
THINK_OFF = {"effort_off": {"reasoning_effort": "off"}, "effort_none": {"reasoning_effort": "none"}, "template": {"chat_template_kwargs": {"enable_thinking": False}}}
ENGINE = {  # (default way to switch thinking off, extra request fields)
    "strata": ("effort_off", {}), "sglang": ("effort_off", {}), "vllm": ("effort_none", {}),  # vLLM: "none", not "off" (Qwen4 recipe)
    "llamacpp": ("template", {"cache_prompt": True, "id_slot": 0}),
}
for t, (w, h) in SHAPE.items():
    assert w % 32 == 0 and h % 32 == 0 and w * h // 1024 == t


# the three cures: same wording as in diag_pod1/run_flows.py, where they were measured
RULE_OLD = "If the target is in an unchanged area outside all updated regions, pick 0. "
RULE_NEW = "If the target is not in the newest images, pick the latest earlier image that shows that spot as it looks now (for example a panel that opened a few steps ago); pick 0 only if no later image shows that spot. "
REMIND = "\nx and y always run from 0 to 1000 across that image (left to right, top to bottom); they are never pixels."
ASK = "Click target on CURRENT screen: {q}\nReply with ONLY `c <image_number> <x> <y>` (three integers, e.g. `c 0 420 180` or `c 1 510 300`)."
START = "This is the starting screen. No click yet: reply with exactly `ok`."
MAX_STEPS = 7  # delta steps after a chat's full screen


PHASES = {"gate0", "fallback", "delta", "flows", "solo", "control", "state", "state_cold"}  # bench_pod2.py adds its own phases and options through these two names
EXTRA_OPTIONS = lambda parser: None  # noqa: E731


class GateFail(Exception):
    pass


class Budget(Exception):
    pass


# ------------------------------------------------------------------ machine telemetry
class Gpu(threading.Thread):
    """Samples VRAM / power / clock every 250 ms so the peak of each phase is known."""

    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.proc = [], None

    def run(self):
        try:
            self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,power.draw,clocks.sm", "--format=csv,noheader,nounits", "-lms", "250"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
        except OSError:
            return
        atexit.register(self.proc.kill)  # also after a crash: never leave a monitor running
        for line in self.proc.stdout:
            try:
                self.rows.append((time.perf_counter(), *[float(x) for x in line.split(",")]))
            except ValueError:
                pass

    def peak(self, since):
        r = [x for x in self.rows if x[0] >= since]
        return {"vram_peak_mib": max(x[1] for x in r), "power_peak_w": max(x[2] for x in r), "clock_peak_mhz": max(x[3] for x in r)} if r else {}


def machine():
    q = "name,driver_version,memory.total,power.limit,pcie.link.gen.max,pcie.link.width.current"
    try:
        gpu = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except OSError:
        gpu = None
    host = {}
    for name, p in (("meminfo", "/proc/meminfo"), ("cgroup_max", "/sys/fs/cgroup/memory.max"), ("cgroup_now", "/sys/fs/cgroup/memory.current")):
        try:
            t = Path(p).read_text()
            host[name] = {k: v.strip() for k, v in (ln.split(":") for ln in t.splitlines() if ln.startswith(("MemTotal", "MemAvailable")))} if name == "meminfo" else t.strip()
        except OSError:
            pass
    return {"gpu": gpu, "host": host}


# ------------------------------------------------------------------ images (each one new to the server)
class Images:
    def __init__(self, pack):
        meta = json.loads((pack / "items.json").read_text(encoding="utf-8"))
        self.system_old, self.solo_system, self.items = meta["system"], meta["solo_system"], meta["items"]
        assert self.system_old.count(RULE_OLD) == 1
        self.system = self.system_old.replace(RULE_OLD, RULE_NEW)
        self.pack, self.sent, self.n = pack, set(), 0
        for it in self.items:
            if hashlib.sha256((pack / "frames" / it["file"]).read_bytes()).hexdigest() != it["sha256"]:
                raise SystemExit(f"{it['file']} is damaged")

    def take(self, tokens, k=1):
        """k never-sent images of `tokens` tokens; the first holds the target. After one lap over the frames the picture is
        rolled sideways by whole 32 px tiles, so pixels are new while the content statistics stay real."""
        lap, idx = divmod(self.n, len(self.items))
        self.n += 1
        it = self.items[idx]
        im = Image.open(self.pack / "frames" / it["file"]).convert("RGB")
        target = list(it["bbox"])
        if lap:
            dx = 32 * 7 * lap % 2560
            im = ImageChops.offset(im, dx, 0)
            target = [target[0] + dx, target[1], target[2] + dx, target[3]]
            if target[2] > 2560:
                target = [v - 2560 if i % 2 == 0 else v for i, v in enumerate(target)] if target[0] >= 2560 else None
        w, h = SHAPE[tokens]
        cx, cy = ((target[0] + target[2]) / 2, (target[1] + target[3]) / 2) if target else (1280, 720)
        x = int(min(max(cx - w / 2, 0), 2560 - w)) // 32 * 32
        y = int(min(max(cy - h / 2, 0), 1440 - h)) // 32 * 32

        out = []
        for j in range(k):  # j > 0: extra changed regions elsewhere on the same screen
            for step in range(200):
                cx, cy = (x, y) if j == 0 else ((x + j * (w + 96) + 64 * step) % (2560 - w + 1) // 32 * 32, (y + j * (h + 96) + 32 * step) % (1440 - h + 1) // 32 * 32)
                box = (cx, cy, cx + w, cy + h)
                b, ms = png(im, box)
                sha = hashlib.sha256(b).hexdigest()
                if sha not in self.sent:
                    break
                if j == 0:
                    return self.take(tokens, k)  # two frames share this region: use the next frame
            else:
                raise SystemExit("no unused region left on this frame")
            self.sent.add(sha)
            out.append({"box": box, "png_ms": round(ms, 1), "png_kb": len(b) // 1024, "part": part(b)})
        return {"instruction": it["instruction"], "target": target, "file": it["file"], "lap": lap, "images": out}


def png(im, box):
    t0 = time.perf_counter()
    buf = io.BytesIO()
    im.crop(box).save(buf, "PNG", compress_level=1)
    return buf.getvalue(), (time.perf_counter() - t0) * 1000


def part(b):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}


def text(t):
    return {"type": "text", "text": t}


# ------------------------------------------------------------------ one streamed request
class HttpError(RuntimeError):
    pass


CLOCK = {"ttft_ms": "vllm:time_to_first_token_seconds", "e2e_ms": "vllm:e2e_request_latency_seconds", "queue_ms": "vllm:request_queue_time_seconds",
         "prefill_ms": "vllm:request_prefill_time_seconds", "decode_ms": "vllm:request_decode_time_seconds"}


class Client:
    def __init__(self, a, out):
        u = urllib.parse.urlparse(a.url)
        self.host, self.port, self.path = u.hostname, u.port or 80, u.path.rstrip("/")
        self.engine, self.out, self.t0 = a.engine, out, time.perf_counter()
        self.max_s, self.usd = a.max_minutes * 60, a.usd_per_hour
        mode, extra = ENGINE[a.engine]
        self.base = {**THINK_OFF[a.thinking_off or mode], **extra}
        self.model = a.model or json.loads(self.get(self.path + "/models"))["data"][0]["id"]
        self.known = set()  # picture ids the server has already received with their data
        self.clock = None   # the server's own timers after the last request; None = this server has none
        if a.engine == "vllm":
            try:
                self.clock = self.read_clock()
            except (HttpError, OSError, http.client.HTTPException) as e:
                print(f"  no server-side times: {e!r}", flush=True)

    def get(self, path, method="GET", timeout=60):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        c.request(method, path)
        r = c.getresponse()
        b = r.read()
        c.close()
        if r.status != 200:
            raise HttpError(f"{method} {path}: HTTP {r.status} {b[:200]!r}")
        return b

    def read_clock(self):
        """{name: [sum in seconds, count]} for vLLM's request timers. /metrics sits at the root, not under /v1."""
        got = {k: [0.0, 0.0] for k in CLOCK}
        names = {f"{v}{end}": (k, i) for k, v in CLOCK.items() for i, end in enumerate(("_sum", "_count"))}
        found = 0
        for line in self.get("/metrics", timeout=2).decode().splitlines():
            m = re.match(r"([\w:]+)(?:\{.*\})? (\S+)", line)
            if m and m[1] in names:
                k, i = names[m[1]]
                got[k][i] += float(m[2])
                found += 1
        if not found:
            raise HttpError("/metrics has none of the request timers")
        return got

    def server_times(self):
        """Exactly one request finished since the last reading: the difference is that request. Read after the timer has stopped; the server may need a moment to count it.
        A failed reading never stops the run: this row then has no server times, and the next one neither (two requests in one difference)."""
        try:
            for _ in range(40):
                now = self.read_clock()
                n = now["e2e_ms"][1] - self.clock["e2e_ms"][1]
                if n >= 1:
                    break
                time.sleep(0.005)
        except (HttpError, OSError, http.client.HTTPException) as e:
            print(f"  server times could not be read: {e!r}", flush=True)
            return None
        old, self.clock = self.clock, now
        return {k: round((now[k][0] - old[k][0]) * 1000, 1) for k in CLOCK} if n == 1 else None

    def wire(self, messages, all_data=False):
        """What really goes out: a picture with an id the server already knows is sent as the id alone. -> (messages, ids sent alone, all ids)"""
        alone, ids, out = 0, set(), []
        for m in messages:
            c = m["content"]
            if not isinstance(c, str):
                parts = []
                for p in c:
                    if p.get("uuid"):
                        ids.add(p["uuid"])
                        if p["uuid"] in self.known and not all_data:
                            p, alone = {"type": "image_url", "image_url": None, "uuid": p["uuid"]}, alone + 1
                    parts.append(p)
                m = {**m, "content": parts}
            out.append(m)
        return out, alone, ids

    def chat(self, messages, max_tokens=24, resend=True, **extra):
        spent = time.perf_counter() - self.t0
        if spent > self.max_s:
            raise Budget(f"time limit: {spent / 60:.1f} min = ${spent / 3600 * self.usd:.2f}")
        wired, alone, ids = self.wire(messages)
        try:
            r = self.once(wired, max_tokens, extra)
        except HttpError as e:
            if not alone or not resend:
                raise
            print(f"  RESENT as data, the server refused a picture id: {e}", flush=True)
            r = self.once(self.wire(messages, all_data=True)[0], max_tokens, extra)
            r["resent"], alone = str(e)[:300], 0
        self.known |= ids
        r["by_id"] = alone
        if self.clock:
            r["server"] = self.server_times()
        return r

    def once(self, messages, max_tokens, extra):
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}, **self.base, **extra}).encode()
        for tries in (1, 2, 3):  # only OPENING the connection is retried: nothing was sent yet and the timer has not started
            c = http.client.HTTPConnection(self.host, self.port, timeout=10)
            try:
                c.connect()
                break
            except OSError as e:
                print(f"  could not connect (try {tries} of 3): {e!r}", flush=True)
                if tries == 3:
                    raise
        c.sock.settimeout(300)
        t0 = time.perf_counter()
        c.request("POST", self.path + "/chat/completions", body, {"Content-Type": "application/json"})
        sent = time.perf_counter()
        r = c.getresponse()
        if r.status != 200:
            raise HttpError(f"HTTP {r.status}: {r.read()[:600]!r}")
        first = last = None
        raw, reasoning, usage, timings, finish = "", "", {}, {}, None
        for line in r:
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                break
            e = json.loads(d)
            if e.get("error"):
                raise HttpError(f"stream error: {e['error']}")
            usage, timings = e.get("usage") or usage, e.get("timings") or timings
            for ch in e.get("choices") or []:
                delta = ch.get("delta") or {}
                t, k = delta.get("content") or "", delta.get("reasoning_content") or delta.get("reasoning") or ""
                if t or k:
                    last = time.perf_counter()
                    first = first or last
                raw, reasoning, finish = raw + t, reasoning + k, ch.get("finish_reason") or finish
        end = time.perf_counter()
        c.close()
        if not usage:
            raise RuntimeError("server sent no usage block: token counts would be guesses")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        ms = lambda x: round(x * 1000, 1)
        return {"raw": raw, "reasoning": reasoning, "finish": finish, "prompt_tokens": usage["prompt_tokens"], "cached_tokens": timings.get("cache_n") if cached is None else cached, "completion_tokens": usage.get("completion_tokens"),
                "send_ms": ms(sent - t0), "ttft_ms": ms(first - t0) if first else None, "decode_ms": ms(last - first) if first else None, "total_ms": ms(end - t0),
                "server_prompt_ms": timings.get("prompt_ms"), "body_kb": len(body) // 1024, "at_s": round(t0 - self.t0, 1), **({"connect_tries": tries} if tries > 1 else {})}


# ------------------------------------------------------------------ flows: which step starts a fresh chat, and what a click means
def fresh_steps(steps):
    """Cure 3 as a rule: numbers (from 1) of the steps that start a fresh chat = every full screen, and any step after MAX_STEPS questions in one chat."""
    out, asked = [], 0
    for k, s in enumerate(steps, 1):
        if s["full"] or asked == MAX_STEPS:
            out.append(k)
            asked = 0
        asked += 1
    return out


def tall(boxes, low=450, rows=15, cap=1500):
    """Crops lower than 450 px grow up and down to 480 px (15 tiles of 32; 448 would be too low), same width, moved inwards at the screen edge.
    A step may use at most 1,500 picture tokens: if 480 px does not fit, the low crops grow together, row by row, as far as that allows."""
    def grow(b, n):
        h = (b[3] - b[1]) // 32
        y = min(max(0, b[1] // 32 - (n - h) // 2), 45 - n)
        return b if h >= n else (b[0], y * 32, b[2], (y + n) * 32)

    best = [tuple(b) for b in boxes]
    for n in range(1, rows + 1):
        new = [grow(b, n) if b[3] - b[1] < low else tuple(b) for b in boxes]
        if sum((b[2] - b[0]) // 32 * ((b[3] - b[1]) // 32) for b in new) > cap:
            break
        best = new
    return best


def judge(raw, images, bbox):
    """images: number -> box. -> (hit | number = right spot but a wrong picture number | aim | malformed, the newest picture that shows the target)"""
    inside = lambda b, x, y: b[0] <= x <= b[2] and b[1] <= y <= b[3]
    right = max(n for n, b in images.items() if inside(b, (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2))
    m = re.fullmatch(r"c (\d+) (\d+) (\d+)", raw.strip())
    if not m or int(m[1]) not in images or max(int(m[2]), int(m[3])) > 1000:
        return "malformed", right
    n, x, y = map(int, m.groups())
    at = lambda b: (b[0] + x / 1000 * (b[2] - b[0]), b[1] + y / 1000 * (b[3] - b[1]))
    if inside(bbox, *at(images[n])):
        return "hit", right
    return ("number" if n != right and inside(bbox, *at(images[right])) else "aim"), right


# ------------------------------------------------------------------ chats
class Bench:
    def __init__(self, a, client, images, gpu, out):
        self.a, self.c, self.im, self.gpu, self.out = a, client, images, gpu, out
        self.raw, self.ids = open(out / "raw.jsonl", "a", encoding="utf-8"), a.ids != "off"
        self.checked = False  # True after Gate 0: from then on a request whose pictures are not all counted stops the run

    def rec(self, phase, kind, r, **meta):
        row = {"phase": phase, "kind": kind, **meta, **r}
        self.raw.write(json.dumps(row) + "\n")
        self.raw.flush()
        print(f"  {phase:8s} {kind:13s} new={str(meta.get('new_tokens', '')):5s} prompt={r['prompt_tokens']:6d} cached={r['cached_tokens']} ttft={r['ttft_ms']} total={r['total_ms']} {'ids ' if r.get('by_id') else ''}{r['raw']!r}{' HIT' if meta.get('hit') else ''}{' CACHE LOST' if meta.get('reused') is False else ''}", flush=True)
        return row

    def enough(self, cached, prev):
        """The cache gate: was as much of the previous prompt reused as this server can?"""
        return (cached or 0) >= ((prev - 1) // self.a.block * self.a.block if self.a.cache_gate == "block" else 0.95 * prev)

    @staticmethod
    def score(raw, boxes, target):
        """Exact `c N X Y` or malformed. Nothing is repaired."""
        m = re.fullmatch(r"c (\d+) (\d+) (\d+)", raw.strip())
        if not m or int(m[1]) not in boxes or max(int(m[2]), int(m[3])) > 1000:
            return {"malformed": True, "hit": False}
        b, x, y = boxes[int(m[1])], int(m[2]), int(m[3])
        px, py = b[0] + x / 1000 * (b[2] - b[0]), b[1] + y / 1000 * (b[3] - b[1])
        return {"malformed": False, "px": [round(px), round(py)], "hit": bool(target) and target[0] <= px <= target[2] and target[1] <= py <= target[3]}

    def new_chat(self, ids=False, system=None):
        return {"msgs": [{"role": "system", "content": system or self.im.system}], "boxes": {}, "turn": 0, "prev": 0, "ids": ids and self.ids}

    def add(self, chat, label, box, picture):
        """One more picture in this chat, with its own id if the chat uses ids. -> the two message parts"""
        n = len(chat["boxes"])
        chat["boxes"][n] = tuple(box)
        return [text(f"Image {n} ({label}):"), {**picture, "uuid": uuid.uuid4().hex} if chat["ids"] else picture]

    def send(self, chat, parts, new_tokens):
        """Sends the chat plus `parts` and keeps both in it. Stops the run if the server did not count the new pictures. -> (reply, what every row records)"""
        chat["msgs"].append({"role": "user", "content": parts})
        chat["turn"] += 1
        r, prev = self.c.chat(chat["msgs"]), chat["prev"]
        if self.checked and r["prompt_tokens"] < prev + new_tokens:
            raise RuntimeError(f"pictures are missing from the prompt: {r['prompt_tokens']} tokens after {prev} + {new_tokens} new ones")
        meta = {"new_tokens": new_tokens, "turn": chat["turn"], "images_in_chat": len(chat["boxes"]), "ids": chat["ids"], **({"prev_prompt": prev, "reused": self.enough(r["cached_tokens"], prev)} if prev else {})}
        chat["msgs"].append({"role": "assistant", "content": r["raw"]})
        chat["prev"], chat["last"] = r["prompt_tokens"], r
        return r, meta

    def click(self, chat, phase, kind, s, labels, tokens):
        parts = [p for im, label in zip(s["images"], labels) for p in self.add(chat, label, im["box"], im["part"])]
        r, meta = self.send(chat, [*parts, text(ASK.format(q=s["instruction"]) + REMIND)], tokens)
        chat["sample"] = s
        self.rec(phase, kind, r, **meta, crops=len(s["images"]), png_ms=round(sum(i["png_ms"] for i in s["images"]), 1), png_kb=sum(i["png_kb"] for i in s["images"]), target=s["target"], frame=s["file"], lap=s["lap"], **self.score(r["raw"], chat["boxes"], s["target"]))
        return chat

    def fresh(self, phase, kind="full_screen", ids=False):
        """A full-screen step: a fresh chat whose Image 0 is the current screen, with the click question in the same request."""
        return self.click(self.new_chat(ids), phase, kind, self.im.take(3600), ["current full screen"], 3600)

    def turn(self, chat, phase, kind, tokens, k=1):
        """A delta step: append k new pictures (tokens each) and ask for one click on the newest screen."""
        return self.click(chat, phase, kind, self.im.take(tokens, k), ["UPDATED region of current screen"] * k, tokens * k)

    def noop(self, chat, phase, words=0):
        """Text-only turn. words=0: the floor (the whole chat again, no new picture). words>0: a text block of that many tokens or so."""
        t = " ".join(f"{hashlib.md5(f'{time.time_ns()}{i}'.encode()).hexdigest()[:4]}" for i in range(words))
        r, meta = self.send(chat, [text((f"Log: {t}\n" if words else "") + "No click now: reply with exactly `ok`.")], 0)
        meta["new_tokens"] = r["prompt_tokens"] - meta["prev_prompt"]
        self.rec(phase, "text_block" if words else "noop", r, **meta)
        return chat

    def solo(self, phase, tokens):
        s = self.im.take(tokens)
        r = self.c.chat([{"role": "system", "content": self.im.solo_system}, {"role": "user", "content": [text("Image 0:"), s["images"][0]["part"], text(f"Click target: {s['instruction']}\nOutput ONLY `c 0 X Y`.")]}])
        return self.rec(phase, "solo", r, new_tokens=tokens, png_ms=s["images"][0]["png_ms"], **self.score(r["raw"], {0: s["images"][0]["box"]}, s["target"]))

    def warm_up(self):
        """Throwaway requests in every size: first-use compilation must not land in the numbers. Not recorded, except how long they took."""
        t0 = time.perf_counter()
        out, self.rec = [], lambda phase, kind, r, **m: out.append((kind, r["total_ms"]))
        try:
            for tokens, k in ((720, 1), (240, 1), (420, 1), (140, 3), (1000, 1), (1500, 1)):
                chat = self.fresh("warm_up")
                for _ in range(1 if self.a.quick else 2):
                    self.turn(chat, "warm_up", str(tokens * k), tokens, k)
                self.noop(chat, "warm_up")
                if self.a.quick:
                    break
            self.solo("warm_up", 200)
        finally:
            del self.rec
        return {"seconds": round(time.perf_counter() - t0, 1), "requests_ms": out}

    # -------------------------------------------------------------- phases
    def gate0(self):
        res = {}

        def check(name, ok, detail):
            res[name] = {"pass": bool(ok), "detail": detail}
            print(f"  GATE {'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

        need = f"whole blocks of {self.a.block}" if self.a.cache_gate == "block" else ">= 95%"
        ask = "Reply with exactly `ok`."
        t = self.rec("gate0", "text_only", self.c.chat([{"role": "user", "content": [text(ask)]}]))
        im = self.im.take(3600)["images"][0]["part"]
        i = self.rec("gate0", "one_image", self.c.chat([{"role": "user", "content": [im, text(ask)]}]))
        d = i["prompt_tokens"] - t["prompt_tokens"]
        check("1_full_3600_tokens", 3600 <= d <= 3610, f"a 2560x1440 frame adds {d} prompt tokens (want 3600 + up to 10 wrapper tokens)")
        chat = self.fresh("gate0", "turn1")
        t1 = chat["last"]
        self.turn(chat, "gate0", "turn2_new", 420)
        t2 = chat["last"]
        think = [r for r in (t, i, t1, t2) if r["reasoning"] or (r["completion_tokens"] or 99) > 20]
        check("2_thinking_off", not think, f"completion tokens {[r['completion_tokens'] for r in (t, i, t1, t2)]}, reasoning text: {any(r['reasoning'] for r in (t, i, t1, t2))}")
        check("3a_image0_cached_on_first_send_of_new_image", self.enough(t2["cached_tokens"], t1["prompt_tokens"]), f"Turn 2 reused {t2['cached_tokens']} of the {t1['prompt_tokens']} tokens of Turn 1 (want {need}); ttft {t2['ttft_ms']} ms")
        self.turn(chat, "gate0", "turn3_new", 720)
        t3 = chat["last"]
        check("3b_reuse_grows", self.enough(t3["cached_tokens"], t2["prompt_tokens"]), f"Turn 3 reused {t3['cached_tokens']} of {t2['prompt_tokens']} (want {need})")
        self.solo("gate0", 420)
        self.turn(chat, "gate0", "turn4_new", 420)
        t4 = chat["last"]
        check("4_chat_survives_solo_call", self.enough(t4["cached_tokens"], t3["prompt_tokens"]), f"Turn 4 reused {t4['cached_tokens']} of {t3['prompt_tokens']} after an unrelated solo call (want {need})")
        good = all(v["pass"] for v in res.values())
        if good and self.ids:
            res["5_picture_ids"] = self.ids_check()
            self.ids = res["5_picture_ids"]["supported"]
        (self.out / "gate0.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        if not good:
            raise GateFail(", ".join(k for k, v in res.items() if not v["pass"]))
        self.checked = True

    def ids_check(self):
        """Does the server really use a picture that is sent as its id alone? Never stops the run: if any answer is no, every picture goes out as data from here on.
        The proof is cold requests (nothing reused from the chat cache), once with ids alone and twice with the data: same token count, same click.
        The second data request shows how much the server's own answers vary; a question where the two data answers differ proves nothing and is left out."""
        chat, note, asked, bad, steady = self.new_chat(), {}, [], [], 0
        chat["ids"] = True
        same = lambda p, q: p["raw"] == q["raw"] or bool((x := re.fullmatch(r"c (\d+) (\d+) (\d+)", p["raw"].strip())) and (y := re.fullmatch(r"c (\d+) (\d+) (\d+)", q["raw"].strip())) and x[1] == y[1] and max(abs(int(x[i]) - int(y[i])) for i in (2, 3)) <= 20)
        salt = lambda: {"cache_salt": f"ids-{time.time_ns()}"} if self.a.engine == "vllm" else {}
        try:
            for turn, tokens in ((1, 3600), (2, 420), (3, 420)):
                s, prev = self.im.take(tokens), chat["prev"]
                parts = self.add(chat, "current full screen" if turn == 1 else "UPDATED region of current screen", s["images"][0]["box"], s["images"][0]["part"])
                msgs = [*chat["msgs"], {"role": "user", "content": [*parts, text(ASK.format(q=s["instruction"]) + REMIND)]}]
                r = self.c.chat(msgs, resend=False)
                self.rec("gate0", f"ids_turn{turn}", r, new_tokens=tokens, ids=True, target=s["target"], frame=s["file"], **self.score(r["raw"], chat["boxes"], s["target"]))
                if turn > 1:
                    if r["by_id"] != turn - 1:
                        bad.append(f"turn {turn} sent {r['by_id']} pictures as ids, want {turn - 1}")
                    if not self.enough(r["cached_tokens"], prev):
                        bad.append(f"turn {turn} reused only {r['cached_tokens']} of {prev} tokens")
                    asked.append(msgs)
                chat["msgs"] = [*msgs, {"role": "assistant", "content": r["raw"]}]
                chat["prev"] = r["prompt_tokens"]
                note[f"turn{turn}"] = {k: r[k] for k in ("raw", "prompt_tokens", "cached_tokens", "by_id", "body_kb", "total_ms")}
            for n, msgs in enumerate(asked, 2):
                plain = [{**m, "content": m["content"] if isinstance(m["content"], str) else [{k: v for k, v in p.items() if k != "uuid"} for p in m["content"]]} for m in msgs]
                a = self.rec("gate0", "ids_cold", self.c.chat(msgs, resend=False, **salt()), ids=True)
                b, again = (self.rec("gate0", "data_cold", self.c.chat(plain, resend=False, **salt()), ids=False) for _ in range(2))
                note[f"cold{n}"] = {"by_id": a["raw"], "as_data": [b["raw"], again["raw"]], "prompt_tokens": [a["prompt_tokens"], b["prompt_tokens"]], "cached_tokens": [a["cached_tokens"], b["cached_tokens"]], "body_kb": [a["body_kb"], b["body_kb"]]}
                if a["by_id"] != n:
                    bad.append(f"the cold request sent {a['by_id']} pictures as ids, want {n}")
                if max((x["cached_tokens"] or 0) / x["prompt_tokens"] for x in (a, b, again)) > 0.05:
                    bad.append("the cold requests were not cold: nothing proven about the pictures")
                if a["prompt_tokens"] != b["prompt_tokens"]:
                    bad.append(f"{a['prompt_tokens']} prompt tokens by id, {b['prompt_tokens']} as data")
                steady += same(b, again)
                if same(b, again) and not (same(a, b) or same(a, again)):
                    bad.append(f"different clicks: {a['raw']!r} by id, {b['raw']!r} and {again['raw']!r} as data")
            if not steady:
                bad.append("the clicks vary too much even as data: nothing proven about the pictures")
        except (HttpError, OSError) as e:
            bad.append(str(e)[:300])
        print(f"  {'IDS OK' if not bad else 'IDS NOT USED, every picture is sent as data'}: {'; '.join(bad) or 'accepted, cached, same tokens and same clicks as with the data'}", flush=True)
        return {"supported": not bad, "detail": "; ".join(bad) or "accepted, cached, same tokens and same clicks as with the data", "evidence": note}

    def modes(self, n, controls):
        """Which chats of one size use picture ids: `ab` = n with ids and `controls` without, taking turns; otherwise n of one kind."""
        if self.a.ids != "ab" or not self.ids:
            return [self.ids] * n
        on, off = [True] * n, [False] * min(controls, n)
        return [x for i in range(n) for x in (on[i:i + 1] + off[i:i + 1])]

    def fallback(self):
        for ids in self.modes(self.a.fallback_steps, self.a.fallback_steps // 2):
            self.fresh("fallback", ids=ids)

    def delta(self):
        for tokens, k in ((720, 1), (420, 1), (140, 3), (240, 1), (1000, 1), (1500, 1)):
            big = tokens * k > 720
            for ids in self.modes(self.a.big_chats if big else self.a.delta_chats, 0 if big else self.a.control_chats):
                chat = self.fresh("delta", ids=ids)
                for _ in range(MAX_STEPS):
                    self.turn(chat, "delta", f"{tokens * k}x{k}" if k > 1 else str(tokens), tokens, k)
                self.noop(chat, "delta")

    def solo_phase(self):
        for tokens in (200, 420):
            for _ in range(1 if self.a.quick else 3):
                chat = self.fresh("solo", "keyframe", ids=self.ids)
                for _ in range(MAX_STEPS):
                    self.turn(chat, "solo", f"route+{tokens}", 420)
                    self.solo("solo", tokens)

    def control(self):
        for words, n in ((95, 4 if self.a.quick else 20), (810, 6)):  # ~4.4 tokens per 4-hex-digit word on the Qwen tokenizers; the real count is recorded
            chat = self.fresh("control", "keyframe", ids=self.ids)
            for _ in range(n):
                if chat["prev"] + words * 5 > self.a.max_context - 200:
                    break
                self.noop(chat, "control", words)

    def state(self):
        chat, saved = self.fresh("state", "keyframe"), {}
        for _ in range(MAX_STEPS):
            self.turn(chat, "state", "warm", 420)
            if chat["turn"] in (4, 8):
                saved[str(chat["turn"])] = {"msgs": chat["msgs"][:-1], "boxes": {str(k): v for k, v in chat["boxes"].items()}, "target": chat["sample"]["target"], "warm_raw": chat["last"]["raw"]}
        (self.out / "state_histories.json").write_text(json.dumps(saved), encoding="utf-8")
        if self.a.engine == "strata":
            print("  state: Strata has no per-request cold switch. Restart it without caches, then run --phases state_cold --tag <new> --histories", self.out / "state_histories.json", flush=True)
        else:
            self.state_cold(saved)

    def state_cold(self, saved=None):
        saved = saved or json.loads(Path(self.a.histories).read_text(encoding="utf-8"))
        for turn, s in saved.items():
            for i in range(3):
                extra = {"llamacpp": {"cache_prompt": False}, "vllm": {"cache_salt": f"cold-{turn}-{i}-{time.time_ns()}"}}.get(self.a.engine, {})
                if self.a.engine == "sglang":
                    self.c.get("/flush_cache", "POST")
                r = self.c.chat(s["msgs"], **extra)
                if (r["cached_tokens"] or 0) > 0.05 * r["prompt_tokens"]:
                    raise RuntimeError(f"cold replay was not cold: {r['cached_tokens']} cached tokens")
                self.rec("state", "cold", r, turn=int(turn), warm_raw=s["warm_raw"], target=s["target"], **self.score(r["raw"], {int(k): tuple(v) for k, v in s["boxes"].items()}, s["target"]))

    def flows(self):
        """Accuracy on related screens. `cured` = the layout of this benchmark. `tall` = the same with every crop at least 450 px high (tall()).
        `base` = Pod 1's: old instruction, no reminder, one long chat, full screens appended."""
        F = Path(self.a.pack) / "flows"
        todo = json.loads((F / "manifest.json").read_text(encoding="utf-8"))
        for item in self.a.flow_arms.split(","):
            arm, n = item.split(":")  # cured:20 = the first 20 flows, cured:10-20 = numbers 11 to 20
            a, b = map(int, n.split("-")) if "-" in n else (0, int(n))
            for fl in todo[a:b]:
                self.flow(fl, arm, lambda name: part((F / name).read_bytes()))

    def flow(self, fl, arm, picture):
        cured, seq = {"cured": True, "tall": True, "base": False}[arm], ""
        boxes_, crops_, tokens_ = ("tall_boxes", "tall_crops", "tall_tokens") if arm == "tall" else ("boxes", "crops", "tokens")
        ask = lambda s: text(ASK.format(q=s["instruction"]) + (REMIND if cured else ""))
        new = lambda: self.new_chat(True, self.im.system if cured else self.im.system_old)
        chat, restart = new(), fresh_steps(fl["steps"]) if cured else []
        r, meta = self.send(chat, [*self.add(chat, "previous full screen", FULL, picture(fl["first"])), text(START)], 3600)
        self.rec("flows", "first_screen", r, arm=arm, flow=fl["id"], step=0, **meta)
        for k, s in enumerate(fl["steps"], 1):
            if k in restart:
                chat = new()
            full = s["full"] or k in restart
            boxes, files = ([FULL], [s["screen"]]) if full else (s[boxes_], s[crops_])
            parts = [p for b, f in zip(boxes, files) for p in self.add(chat, "current full screen" if full else "UPDATED region of current screen", b, picture(f))]
            r, meta = self.send(chat, [*parts, ask(s)], 3600 if full else s[tokens_])
            result, right = judge(r["raw"], chat["boxes"], s["bbox"])
            self.rec("flows", "full_screen" if full else "crops", r, arm=arm, flow=fl["id"], step=k, where=s["where"], crops=len(boxes), result=result, right=right, hit=result == "hit", **meta)
            seq += {"hit": "H", "number": "n", "aim": ".", "malformed": "?"}[result]
        print(f"  FLOW {arm:6s} {fl['id']:16s} {seq}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", required=True, choices=list(ENGINE))
    p.add_argument("--url", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--model", default="")
    p.add_argument("--thinking-off", choices=list(THINK_OFF), help="override, e.g. template for Holo4 / Qwen3.6 on vLLM")
    p.add_argument("--phases", default="gate0,fallback,delta,flows")
    p.add_argument("--ids", choices=("off", "on", "ab"), default="off", help="old pictures as ids alone (vLLM only); ab = chats with and without take turns")
    p.add_argument("--cache-gate", choices=("share", "block"), default="share")
    p.add_argument("--block", type=int, default=2112, help="the server's cache block in tokens (vLLM's log: `kv lcm block sizes`)")
    p.add_argument("--max-context", type=int, default=32000)
    p.add_argument("--fallback-steps", type=int, default=20)
    p.add_argument("--delta-chats", type=int, default=9, help="chats per size up to 720 tokens, 7 steps each")
    p.add_argument("--control-chats", type=int, default=5, help="with --ids ab: chats per size that send all pictures as data")
    p.add_argument("--big-chats", type=int, default=5, help="chats per size above 720 tokens")
    p.add_argument("--flow-arms", default="cured:20,base:10")
    p.add_argument("--quick", action="store_true", help="dry run: 1-2 chats per case")
    p.add_argument("--max-minutes", type=float, default=30)
    p.add_argument("--usd-per-hour", type=float, default=1.39)
    p.add_argument("--histories", default="")
    p.add_argument("--pack", default=str(HERE / "pack"))
    p.add_argument("--out", default=str(HERE / "runs"))
    p.add_argument("--force", action="store_true")
    EXTRA_OPTIONS(p)
    a = p.parse_args()
    if a.quick:
        a.fallback_steps, a.delta_chats, a.control_chats, a.big_chats, a.flow_arms = 2, 1, 1, 1, "cured:1,base:1"
    phases = a.phases.split(",")
    if set(phases) - PHASES:
        sys.exit(f"unknown phase in {a.phases}")
    if phases[0] != "gate0" and phases != ["state_cold"] and not a.force:
        sys.exit("gate0 must come first (use --force only for debugging)")
    if "delta" in phases and "fallback" in phases and phases.index("delta") < phases.index("fallback"):
        sys.exit("the full-screen fallback is timed before the deltas")
    out = Path(a.out) / a.tag
    if (out / "raw.jsonl").exists() or (out / "meta.json").exists():
        sys.exit(f"{out} already has results; pick a new --tag (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    meta = {"args": vars(a), "model": None, "request_fields": None, "machine": machine(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "phases": {}}

    def save(stopped=None):
        """Written to a side file first, then swapped in: a kill in the middle can never leave half a meta.json."""
        spent = time.perf_counter() - began
        meta.pop("stopped", None)
        meta.update({"stopped": stopped} if stopped else {}, minutes=round(spent / 60, 2), usd=round(spent / 3600 * a.usd_per_hour, 3))
        (out / "meta.json.tmp").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (out / "meta.json.tmp").replace(out / "meta.json")

    def metrics(name):
        """A full copy of the server's /metrics page, before and after each phase."""
        if client.clock:
            (out / "metrics").mkdir(exist_ok=True)
            try:
                (out / "metrics" / f"{name}.txt").write_bytes(client.get("/metrics", timeout=5))
            except (HttpError, OSError, http.client.HTTPException) as e:  # never worth stopping a paid run
                print(f"  /metrics copy {name} failed: {e!r}", flush=True)

    code, stopped, ph, t0, gpu = 0, None, "start-up", began, Gpu()
    save("KILLED during start-up")
    try:
        gpu.start()
        client = Client(a, out)
        meta.update(model=client.model, request_fields=client.base, server_clock=bool(client.clock))
        b = Bench(a, client, Images(Path(a.pack)), gpu, out)
        if phases != ["state_cold"]:
            meta["warm_up"] = b.warm_up()
        for i, ph in enumerate(phases):
            t0 = time.perf_counter()
            save(f"KILLED during {ph}")  # stays in the file only if the process dies without a chance to say why
            print(f"== {ph}", flush=True)
            metrics(f"{i}_{ph}_before")
            {"solo": b.solo_phase}.get(ph, getattr(b, ph, None))()
            metrics(f"{i}_{ph}_after")
            time.sleep(0.3)
            meta["phases"][ph] = {"seconds": round(time.perf_counter() - t0, 1), **gpu.peak(t0)}
    except GateFail as e:
        code, stopped = 3, f"GATE 0 FAILED: {e}"
    except Budget as e:
        code, stopped = 4, str(e)
    except BaseException as e:  # noqa: BLE001 - also Ctrl-C and SystemExit: the rows measured so far must stay usable
        code, stopped = 1, f"CRASHED during {ph}: {type(e).__name__}: {e}"
        meta["error"] = traceback.format_exc()
    if code and ph != "start-up":
        meta["phases"][ph] = {"seconds": round(time.perf_counter() - t0, 1), "incomplete": True, **gpu.peak(t0)}
    save(stopped)  # before anything else can fail
    meta["machine_end"] = machine()["host"]
    save(stopped)
    if "error" in meta:
        print(meta["error"], file=sys.stderr, flush=True)
    print(stopped or "done", f"| {meta['minutes']} min, ${meta['usd']}", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
