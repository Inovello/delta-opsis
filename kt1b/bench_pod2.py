#!/usr/bin/env python3
"""Pod 2's extra phases on top of bench_kt1b.py (same client, same timers, same exact `c N X Y` parser, same Gate 0). Pictures come ready-made from unpack_pics.py; picture ids stay off.
  ssp     100 real pro-app screens (ScreenSpot-Pro), each at the 2560x1440 and the 1920x1088 budget, one request per empty chat: the requests of overnight/ssp100/run_ssp100.py
  clicks  the 20 fresh flows, 400 clicks. Every chat OPENS WITH A REAL CLICK on a full screen; fresh chat at every full screen, after 7 questions, and after an answer that is malformed
          or above 1000: the requests of the 2560x1440 arm of overnight/hybrid/run_hybrid.py. Rows are stored as phase `flows`, arm `click`
  quiet   waits until the other model's download and repair are over (file --quiet-file), so that they cannot disturb the timed phases
  speed   full-screen steps, every picture new. 1920x1088 three ways, taking turns: PNG in the request (as always), PPM in the request (raw pixels, nothing to decompress, but 8 MB of
          text to parse) and PPM as a file on the same machine (`file://`, nothing to parse either; needs --allowed-local-media-path). Every third round also 2560x1440 as PNG
  think   the same 100 screens at 2560x1440 with thinking ON: reasoning_effort "low" and at most --think-tokens thinking tokens, after which the engine itself closes the thinking and the
          model must answer. (max_tokens alone would cut the answer off.) Stops by itself after --think-minutes
  native  Agent-Venus's own desktop prompt and tool format (0-999), thinking off, 2560x1440. For information, no pass line
delta (from bench_kt1b.py) is used as it is: 240, 420, 420x3, 720 tokens."""
import io
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops

import bench_kt1b as B

LETTER = {"hit": "H", "number": "n", "aim": ".", "malformed": "?"}


def options(p):
    p.add_argument("--full-steps", type=int, default=50, help="speed phase: steps per picture type at 1920x1088; a third of that at 2560x1440")
    p.add_argument("--shm", default="/dev/shm/kt1b", help="folder for pictures sent as file://, inside the server's --allowed-local-media-path")
    p.add_argument("--quiet-file", default="")
    p.add_argument("--quiet-minutes", type=float, default=4)
    p.add_argument("--think-tokens", type=int, default=400)
    p.add_argument("--think-minutes", type=float, default=5)


def where(raw, w, h):
    """The strict parser for one picture: `c 0 X Y` with both numbers up to 1000, or None."""
    m = re.fullmatch(r"c 0 (\d+) (\d+)", raw.strip())
    return (int(m[1]) / 1000 * w, int(m[2]) / 1000 * h) if m and max(int(m[1]), int(m[2])) <= 1000 else None


def result(p, box):
    return "malformed" if p is None else "hit" if box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3] else "aim"


class Bench(B.Bench):
    def __init__(self, *a):
        super().__init__(*a)
        self.pack = Path(self.a.pack)
        self.data = lambda name: (self.pack / name).read_bytes()
        self.screens = json.loads((self.pack / "ssp.json").read_text(encoding="utf-8")) if (self.pack / "ssp.json").exists() else []
        if self.a.quick:
            self.screens, self.a.full_steps, self.a.quiet_minutes = self.screens[:6], 6, min(self.a.quiet_minutes, 0.05)

    # -------------------------------------------------------------- real screens
    def one_screen(self, x, size):
        """The messages for one ScreenSpot-Pro question (byte for byte those of run_ssp100.py, checked in test_pod2.py)"""
        return [{"role": "system", "content": self.im.system},
                {"role": "user", "content": [B.text("Image 0 (current full screen):"), B.part(self.data(x[size]["file"][:-5] + ".png")), B.text(B.ASK.format(q=x["instruction"]) + B.REMIND)]}]

    def ssp_row(self, phase, kind, x, r, p, n):
        w, h = x[kind if kind in ("big", "small") else "big"]["size"]
        return self.rec(phase, kind, r, n=n, id=x["id"], app=x["app"], ui_type=x["ui_type"], original=x["original"], bbox=x["bbox"], sent=[w, h], picture_tokens=w * h // 1024, new_tokens=w * h // 1024,
                        result=(z := result(p, x["bbox"])), hit=z == "hit")

    def ssp(self):
        if not self.screens:
            raise RuntimeError("the 100 real screens are missing")
        for n, x in enumerate(self.screens):
            rest = {}
            for k in (("big", "small"), ("small", "big"))[n % 2]:
                r = self.c.chat(self.one_screen(x, k))
                rest[k] = self.ssp_row("ssp", k, x, r, where(r["raw"], *x["original"]), n)
            a, b = (rest[k]["prompt_tokens"] - rest[k]["picture_tokens"] for k in ("big", "small"))
            if a != b or not 0 < a < 900:
                raise RuntimeError(f"{x['id']}: the pictures did not arrive in the sizes they were sent ({a} and {b} tokens beside the pictures)")

    def think(self):
        until, cap = time.perf_counter() + self.a.think_minutes * 60, self.a.think_tokens
        for n, x in enumerate(self.screens):
            if time.perf_counter() > until:
                print(f"  THINK: time box reached after {n} of {len(self.screens)} screens", flush=True)
                break
            r = self.c.chat(self.one_screen(x, "big"), max_tokens=cap + 40, reasoning_effort="low", thinking_token_budget=cap)
            r["thought"] = len(r["reasoning"])
            self.ssp_row("think", "big_think", x, r, where(r["raw"], *x["original"]), n)

    def native(self):
        v = json.loads((B.HERE / "pack2" / "venus_native.json").read_text(encoding="utf-8"))
        for n, x in enumerate(self.screens):
            system = v["system"].replace("{user_task}", f"Click this target once: {x['instruction']}").replace("{sudo_password}", "unavailable")
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": [B.text("Current Screenshot:\n"), B.part(self.data(x["big"]["file"][:-5] + ".png"))]}]
            r = self.c.chat(msgs, max_tokens=120, tools=v["tools"], tool_choice="none", skip_special_tokens=False)
            m = re.search(r"<function=(\w+)>.*?<parameter=point>\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", r["raw"], re.S)
            p = (float(m[2]) / 999 * x["original"][0], float(m[3]) / 999 * x["original"][1]) if m and max(float(m[2]), float(m[3])) <= 999 else None
            r["tool"] = m and m[1]
            self.ssp_row("native", "big_native", x, r, p, n)

    # -------------------------------------------------------------- flows
    def clicks(self):
        flows = json.loads(self.data("flows.json"))
        for fl in flows[:1] if self.a.quick else flows:
            chat, asked, bad, seq = None, 0, False, ""
            for k, s in enumerate(fl["steps"], 1):
                why = "first step" if chat is None else "bad answer before" if bad else "full screen" if s["full"] else "7 questions" if asked == B.MAX_STEPS else None
                name = s["screen"]["file"][:-5]
                if why:
                    chat, asked = self.new_chat(), 0
                boxes, files = ([B.FULL], [f"{name}_full.png"]) if why else (s["boxes"], [f"{name}_{i}.png" for i in range(len(s["boxes"]))])
                parts = [p for b, f in zip(boxes, files) for p in self.add(chat, "current full screen" if why else "UPDATED region of current screen", b, B.part(self.data(f)))]
                r, meta = self.send(chat, [*parts, B.text(B.ASK.format(q=s["instruction"]) + B.REMIND)], 3600 if why else s["tokens"])
                asked += 1
                res, right = B.judge(r["raw"], chat["boxes"], s["bbox"])
                bad = res == "malformed"
                self.rec("flows", "full_screen" if why else "crops", r, arm="click", flow=fl["id"], step=k, fresh=why, where=s["where"], bbox=s["bbox"], crops=len(boxes), result=res, right=right, hit=res == "hit", **meta)
                seq += LETTER[res]
            print(f"  FLOW click  {fl['id']:16s} {seq}", flush=True)

    # -------------------------------------------------------------- speed of full screens
    def quiet(self):
        t0, f = time.perf_counter(), self.a.quiet_file
        while f and not Path(f).exists() and time.perf_counter() - t0 < self.a.quiet_minutes * 60:
            time.sleep(1)
        ok = not f or Path(f).exists()
        (self.out / "quiet.json").write_text(json.dumps({"quiet": ok, "waited_s": round(time.perf_counter() - t0, 1)}), encoding="utf-8")
        print(f"  {'QUIET' if ok else 'NOT QUIET: a download may still be running, the times below can be too slow'} after {time.perf_counter() - t0:.0f} s", flush=True)

    def new_screen(self, size, fmt, as_file=False):
        """The next speed frame, rolled sideways after each lap like Images.take, in this size and file type; never the same bytes twice. -> (sample, ms to encode it)"""
        im = self.im
        while True:
            lap, i = divmod(im.n, len(im.items))
            im.n += 1
            it = im.items[i]
            p, t = Image.open(im.pack / "frames" / it["file"]).convert("RGB"), list(it["bbox"])
            dx = 32 * 7 * lap % 2560
            if lap:
                p, t = ImageChops.offset(p, dx, 0), [t[0] + dx, t[1], t[2] + dx, t[3]]
                t = t if t[2] <= 2560 else [t[0] - 2560, t[1], t[2] - 2560, t[3]] if t[0] >= 2560 else None
            if size != p.size:
                p = p.resize(size, Image.Resampling.LANCZOS)
            t0, b = time.perf_counter(), io.BytesIO()
            p.save(b, fmt, **({"compress_level": 1} if fmt == "PNG" else {}))
            ms, b = (time.perf_counter() - t0) * 1000, b.getvalue()
            sha = B.hashlib.sha256(b).hexdigest()
            if sha not in im.sent:
                im.sent.add(sha)
                if as_file:
                    f = Path(self.a.shm).resolve() / f"{sha}.ppm"
                    f.write_bytes(b)
                    part = {"type": "image_url", "image_url": {"url": f.as_uri()}}
                else:
                    part = B.part(b)
                    part["image_url"]["url"] = part["image_url"]["url"].replace("image/png", "image/png" if fmt == "PNG" else "image/x-portable-pixmap", 1)
                return {"instruction": it["instruction"], "target": t, "file": it["file"], "lap": lap, "images": [{"box": B.FULL, "png_ms": round(ms, 1), "png_kb": len(b) // 1024, "part": part}]}

    def speed(self):
        small, big = (1920, 1088), (2560, 1440)
        ways, shm = [("png1920", small, "PNG", False), ("ppm1920", small, "PPM", False), ("file1920", small, "PPM", True)], Path(self.a.shm)
        shm.mkdir(parents=True, exist_ok=True)
        for i in range(self.a.full_steps):
            for kind, size, fmt, as_file in ways[i % 3:] + ways[:i % 3] + ([("png2560", big, "PNG", False)] if i % 3 == 2 else []):
                s = self.new_screen(size, fmt, as_file)
                self.click(self.new_chat(), "speed", kind, s, ["current full screen"], size[0] * size[1] // 1024)
                if as_file:
                    for f in shm.glob("*.ppm"):
                        f.unlink()


if __name__ == "__main__":
    B.Bench, B.EXTRA_OPTIONS = Bench, options
    B.PHASES |= {"ssp", "clicks", "quiet", "speed", "think", "native"}
    sys.exit(B.main())
