"""Turn raw rows into the KT-1B verdict.   python summarize_kt1b.py runs/vllm_a [runs/vllm_b ...]
Pass lines are the locked ones (04-kill-tests.md): warm delta p50 <= 300 ms and p95 <= 400 ms. Locked 2026-12-24:
the delta verdict needs EVERY size up to 720 tokens to pass (240, 420, 420 in 3 crops, 720).
total_ms = request sent -> last token, over loopback: picture decode + vision + prompt + ~10 output tokens. No network, no screen capture.
Since the three cures a full-screen step is a fresh chat with the question in it; its first request has nothing to reuse and is not checked for reuse.
If the run used picture ids, the verdict counts the steps with ids; the steps without are shown next to them as the control."""
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P50, P95, MIN_N, MAX_STEPS = 300, 400, 20, 7
NEED = ["240", "420", "420x3", "720"]


def q(v, p):
    v = sorted(v)
    return v[max(0, math.ceil(p * len(v)) - 1)]


def cell(v):
    return f"{q(v, .5):.0f} / {q(v, .95):.0f} / {max(v):.0f}"


def load(run):
    raw = (run / "raw.jsonl").read_text(encoding="utf-8").splitlines(keepends=True) if (run / "raw.jsonl").exists() else []  # none: it stopped before the first row
    rows = [json.loads(x) for x in raw if x.endswith("\n")]  # a row cut off by a kill has no line end and is not used
    return rows, len(rows) != len(raw), json.loads((run / "meta.json").read_text(encoding="utf-8"))


def curve(groups, tokens, u):
    """Measured latency at quantile u, linear between the measured sizes (never below the smallest size)."""
    pts = [(t, q(v, u)) for t, v in sorted(groups.items())]
    if tokens <= pts[0][0]:
        return pts[0][1]
    for (t0, a), (t1, b) in zip(pts, pts[1:]):
        if tokens <= t1:
            return a + (b - a) * (tokens - t0) / (t1 - t0)
    return pts[-1][1]


def stuck(seq, n=5):
    return "x" * n in "".join("H" if c == "H" else "x" for c in seq)


def flow_table(rows):
    """{arm: {flow: 'HHn.?...'}}; only flows that ran to the end"""
    arms = {}
    for r in rows:
        if r["phase"] == "flows" and r["step"]:
            arms.setdefault(r["arm"], {}).setdefault(r["flow"], []).append(r)
    return {a: {f: x for f, x in fl.items() if len(x) == 20} for a, fl in arms.items()}


def letters(x):
    return "".join({"hit": "H", "number": "n", "aim": ".", "malformed": "?"}[r["result"]] for r in x)


def report(run):
    rows, cut, meta = load(run)
    if cut:
        print("NOTE: the last raw row was cut off by a kill and is ignored")
    resent = [r for r in rows if r.get("resent")]
    timed = [r for r in rows if not r.get("resent")]
    use = any(r.get("ids") for r in timed if r["phase"] in ("fallback", "delta"))  # the mode the verdict is about
    by = {}
    for r in timed:
        by.setdefault((r["phase"], r["kind"], bool(r.get("ids"))), []).append(r)
    out = {"run": run.name, "model": meta["model"], "gpu": meta["machine"]["gpu"], "stopped": meta.get("stopped"), "minutes": meta["minutes"], "usd": meta["usd"], "picture_ids": use}
    print(f"\n# {run.name}: {meta['model']} | {meta['machine']['gpu']} | {meta['minutes']} min, ${meta['usd']}{' | ' + meta['stopped'] if meta.get('stopped') else ''}")
    if (run / "gate0.json").exists():
        for k, v in json.loads((run / "gate0.json").read_text(encoding="utf-8")).items():
            print(f"  {'gate ' + ('PASS' if v['pass'] else 'FAIL') if 'pass' in v else 'ids ' + ('YES' if v['supported'] else 'NO')} {k}: {v['detail']}")
    clock = any(r.get("server") for r in timed)
    print("\n| Step | old pictures sent as | n | total ms p50 / p95 / max | first token ms p50 | decode ms p50 | tokens read p50 | KB sent p50 | cache lost |" + (" server ms p50: web + body | prepare | queue | model | decode |" if clock else "") + "\n|" + "---|" * (14 if clock else 9))
    steps = {}

    def line(name, rs, mode=None):
        t, warm = [r["total_ms"] for r in rs], [r for r in rs if "reused" in r]
        redo, p = sum(not r["reused"] for r in warm), lambda f: q([f(r) for r in rs], .5)
        steps[name + ("" if mode in (None, use) else " (control)")] = {"n": len(rs), "p50": q(t, .5), "p95": q(t, .95), "max": max(t), "recomputed": redo}
        s = [r["server"] for r in rs if r.get("server")]
        z = lambda f: f"{q([f(r, r['server']) for r in rs if r.get('server')], .5):.0f}"
        print(f"| {name} | {'-' if mode is None else 'id' if mode else 'data'} | {len(rs)} | {cell(t)} | {p(lambda r: r['ttft_ms']):.0f} | {p(lambda r: r['decode_ms']):.0f} | {p(lambda r: r['prompt_tokens'] - (r['cached_tokens'] or 0))} | {p(lambda r: r['body_kb'])} | {redo}/{len(warm)} |"
              + (f" {z(lambda r, s: r['total_ms'] - s['e2e_ms'])} | {z(lambda r, s: s['e2e_ms'] - s['queue_ms'] - s['prefill_ms'] - s['decode_ms'])} | {z(lambda r, s: s['queue_ms'])} | {z(lambda r, s: s['prefill_ms'])} | {z(lambda r, s: s['decode_ms'])} |" if s else " - | - | - | - | - |" if clock else ""))

    full = {m: [r for (ph, k, i), v in by.items() if ph in ("fallback", "delta") and k == "full_screen" and i == m for r in v] for m in (True, False)}
    for m in (use, not use):
        if full[m]:
            line("full screen", full[m], m)
    for k in ("240", "420", "420x3", "720", "1000", "1500", "noop"):
        for m in (use, not use):
            if ("delta", k, m) in by:
                line(f"delta {k}" if k != "noop" else "nothing new", by["delta", k, m], m)
    for lo, hi in ((0, 1500), (1500, 9999)):
        rs = [r for r in timed if r["phase"] == "control" and r["kind"] == "text_block" and lo < r["new_tokens"] <= hi]
        if rs:
            line(f"text only, ~{q([r['new_tokens'] for r in rs], .5)} new tokens", rs)
    for t in (200, 420):
        look = [r for r in timed if r["phase"] == "solo" and r["kind"] == "solo" and r["new_tokens"] == t]
        route = [r for r in timed if r["kind"] == f"route+{t}"]
        if route and look:
            line(f"second look alone, {t}", look)
            line(f"step of 420, chat interleaved with {t} looks", route)
            both = [a["total_ms"] + b["total_ms"] for a, b in zip(route, look)]
            steps[f"two-pass 420+{t}"] = {"n": len(both), "p50": q(both, .5), "p95": q(both, .95), "max": max(both)}
            print(f"  two-pass, 420 + {t} look: n {len(both)}, {cell(both)} ms")
    out["steps"] = steps

    B, small = meta["args"]["block"], [r for k in NEED for r in by.get(("delta", k, use), [])]
    side = {s: [r["ttft_ms"] for r in small if (r["prompt_tokens"] // B == (r["cached_tokens"] or 0) // B) == s] for s in (True, False)}
    if all(side.values()):
        out["same_block_ms"] = q(side[True], .5) - q(side[False], .5)
        print(f"\n  steps up to 720 tokens that end in the {B}-token block they resumed from: first token {q(side[True], .5):.0f} ms (n={len(side[True])}); that cross into the next: {q(side[False], .5):.0f} ms (n={len(side[False])})")

    single = {int(k): [r["total_ms"] for r in by["delta", k, use]] for k in ("240", "420", "720", "1000", "1500") if ("delta", k, use) in by}
    if single and full[use]:
        extra = max(0.0, q([r["total_ms"] for r in by["delta", "420x3", use]], .5) - q(single[420], .5)) / 2 if ("delta", "420x3", use) in by and 420 in single else 0.0
        rng, t, forced, asked, fulls = random.Random(0), [], 0, 0, [r["total_ms"] for r in full[use]]
        mix = [s for s in json.loads((HERE / "pack" / "step_mix.json").read_text(encoding="utf-8"))["steps"] if s["tokens"]]
        for s in mix * 20:
            fresh = s["full"] or asked == MAX_STEPS
            forced += fresh and not s["full"]
            asked = 1 if fresh else asked + 1
            u = rng.random()
            t.append(q(fulls, u) if fresh else curve(single, s["tokens"], u) + extra * (s["images"] - 1))
        out["real_mix"] = {"p50": q(t, .5), "p95": q(t, .95), "share_le_400ms": round(sum(x <= P95 for x in t) / len(t), 3)}
        print(f"\nProjected on your 286 real logged steps, one pass ({sum(s['full'] for s in mix) / len(mix):.0%} are full screens, the 7-step limit adds {forced / len(t):.0%}) [derived, not measured]: p50 {q(t, .5):.0f} ms, p95 {q(t, .95):.0f} ms, {sum(x <= P95 for x in t) / len(t):.0%} within {P95} ms")

    flows = flow_table(timed + resent)
    for arm, fl in flows.items():
        if not fl:
            continue
        s = {f: letters(x) for f, x in fl.items()}
        t = {k: [r["total_ms"] for x in fl.values() for r in x if r["kind"] == k and not r.get("resent")] for k in ("crops", "full_screen")}
        allr = [r for x in fl.values() for r in x]
        out.setdefault("flows", {})[arm] = {"flows": len(s), "clicks": len(allr), "hits": sum(v.count("H") for v in s.values()), "stuck": sum(map(stuck, s.values())), "cache_lost": sum(r.get("reused") is False for r in allr)}
        o = out["flows"][arm]
        print(f"\n  FLOWS {arm}: {o['hits']} of {o['clicks']} = {o['hits'] / o['clicks']:.0%} hits, {o['stuck']} of {o['flows']} flows stuck (5+ misses in a row); wrong number {sum(v.count('n') for v in s.values())}, bad aim {sum(v.count('.') for v in s.values())}, malformed {sum(v.count('?') for v in s.values())}; cache lost {o['cache_lost']}"
              + "; ms p50 / p95 / max: " + ", ".join(f"{k} {cell(v)} (n={len(v)})" for k, v in t.items() if v))
        for f, v in s.items():
            print(f"    {f:16s} {v}")

    cold = [r for r in timed if r["phase"] == "state" and r["kind"] == "cold"]
    if cold:
        warm = {r["turn"]: r["raw"] for r in timed if r["phase"] == "state" and r["kind"] == "warm"}
        for t in sorted({r["turn"] for r in cold}):
            c = [r for r in cold if r["turn"] == t]
            print(f"  state check turn {t}: warm {warm.get(t, c[0]['warm_raw'])!r} | cold x{len(c)} {[r['raw'] for r in c]}")
    if resent:
        print(f"  NOTE: {len(resent)} requests were sent again as data because the server refused a picture id; they are left out of all times")
    again = [r for r in rows if r.get("connect_tries")]
    if again:
        print(f"  NOTE: {len(again)} requests needed more than one try to open the local connection (before sending, not timed)")
    clicks = [r for r in rows if "malformed" in r]
    if clicks:
        t = [r for r in clicks if r.get("target")]
        print(f"  speed phases, clicks: {sum(r['malformed'] for r in clicks)}/{len(clicks)} malformed; {sum(r['hit'] for r in t)}/{len(t)} on target (sanity only: unrelated screens in one chat, NOT an accuracy score)")
    print(f"  peak VRAM MiB by phase: { {k: v.get('vram_peak_mib') for k, v in meta['phases'].items()} }")

    need, fb = [f"delta {k}" for k in NEED], steps.get("full screen")
    if "GATE 0" in (meta.get("stopped") or ""):
        v = f"NO VERDICT: {meta['stopped']}"
    elif not fb or any(k not in steps for k in need) or min(steps[k]["n"] for k in need) < MIN_N or fb["n"] < MIN_N:
        v = f"NO VERDICT: fewer than {MIN_N} samples per step ({'run ended early: ' + meta['stopped'] if meta.get('stopped') else 'dry run'})"
    else:
        bad, redo = [k for k in need if not (steps[k]["p50"] <= P50 and steps[k]["p95"] <= P95)], sum(steps[k]["recomputed"] for k in need)
        v = ("DELTA PASS" if not bad else f"DELTA MISS ({', '.join(bad)})") + "; " + ("FALLBACK PASS" if fb["p95"] <= P95 else f"FALLBACK MISS (p50 {fb['p50']:.0f}, p95 {fb['p95']:.0f} ms)") + (f"; {redo} steps lost their cache" if redo else "")
        v += " -> " + ("PASS" if not bad and fb["p95"] <= P95 else "SPLIT TARGET: keep going with separate delta and full-screen specs" if not bad else "delta bar missed on this engine/model")
        v += f" [run ended early: {meta['stopped']}]" if meta.get("stopped") else ""
    out["verdict"] = v
    print("\nVERDICT:", v)
    (run / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    for x in sys.argv[1:]:
        report(Path(x))
