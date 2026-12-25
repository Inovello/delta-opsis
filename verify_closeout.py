"""Checks README.md before anything is published. Needs only Python 3.9+ and git.   python verify_closeout.py

1 NUMBERS   every number in README.md is recomputed here from raw rows (never from a report), or is a listed constant. A number this script does not know is a failure.
2 AUDIT     kt1b/audit_dryrun.py must end with NO PROBLEMS.
3 PODS      GET /v2/pods must answer with an empty list. No answer is a failure, not a pass.
4 SERVERS   no local model server is running.
5 HYGIENE   git itself lists what .gitignore would let through (a throwaway repo folder is used, nothing is created here). Every one of those files is scanned for keys, addresses,
            home paths, e-mail addresses, pictures and the private words in closeout/private_words.txt (one per line, never published).

Exit 0 = everything passed. Exit 1 = a failure. Exit 2 = nothing failed, but something could not be checked (a public clone has no private logs, no key and no word list)."""
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
K, CLOSE = ROOT / "kt1b", ROOT / "closeout"
bad, unchecked = [], []


def ok(good, what):
    print(f"  {'ok  ' if good else 'FAIL'} {what}")
    if not good:
        bad.append(what)
    return good


def skip(what):
    print(f"  ---- NOT CHECKED: {what}")
    unchecked.append(what)


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def q(v, p):
    """nearest rank, the same rule as kt1b/summarize_kt1b.py"""
    v = sorted(v)
    return v[max(0, math.ceil(p * len(v)) - 1)]


# ------------------------------------------------------------------ 1. numbers
def facts():
    f = {}
    pod2 = rows(K / "pod2_results/results/kt1b/runs/vllm_q4/raw.jsonl")
    arm = {a: rows(K / f"pod1b_results/results/kt1b/runs/vllm_{a}/raw.jsonl") for a in "ace"}
    ms = lambda rs, phase, kind, ids=None: [r["total_ms"] for r in rs if r["phase"] == phase and r["kind"] == kind and (ids is None or bool(r.get("ids")) == ids)]

    # full screens, one stateless request each
    for name, kind in (("big", "png2560"), ("png", "png1920"), ("file", "file1920")):
        v = ms(pod2, "speed", kind)
        f |= {f"{name}_p50": q(v, .5), f"{name}_p95": q(v, .95), f"{name}_n": len(v)}
    f |= {"smaller": f["big_p50"] - f["png_p50"], "local": f["png_p50"] - f["file_p50"], "over": round(f["file_p50"]) - 300}
    v = ms(pod2, "ssp", "small")
    f |= {"real_p50": q(v, .5), "real_p95": q(v, .95), "real_n": len(v)}
    assert all(r["cached_tokens"] == 0 for r in pod2 if r["phase"] == "speed"), "a full-screen speed row reused something"

    # changed parts only
    need = ("240", "420", "420x3", "720")
    for name, rs, ids in (("data", pod2, False), ("ids", arm["c"], True)):
        cells = [ms(rs, "delta", k, ids) for k in need]
        f |= {f"{name}_lo": min(q(c, .5) for c in cells), f"{name}_hi": max(q(c, .5) for c in cells), f"{name}_lo95": min(q(c, .95) for c in cells), f"{name}_hi95": max(q(c, .95) for c in cells)}
        assert {len(c) for c in cells} == {42}
    f["delta_n"] = 42

    # what the prompt graphs do: full screens without (arm A), with 1,024 (arm C), with 4,096 (arm E); crops A minus C
    full = {a: [r["total_ms"] for r in arm[a] if r["kind"] == "full_screen" and r["phase"] in ("fallback", "delta")] for a in "ace"}
    f |= {"nograph": q(full["a"], .5), "graph": q(full["c"], .5)}
    mean = lambda v: sum(v) / len(v)
    f["graph_crops"] = mean([mean(ms(arm["a"], "delta", k, True)) - mean(ms(arm["c"], "delta", k, True)) for k in need])
    share = [r["cached_tokens"] / r["prev_prompt"] for rs in (arm["a"], arm["c"], arm["e"], pod2) for r in rs if r.get("prev_prompt")]
    f["reuse"] = 100 * min(share)

    # accuracy
    real = {k: {r["id"]: r for r in pod2 if r["phase"] == "ssp" and r["kind"] == k} for k in ("big", "small")}
    wide = [i for i, r in real["big"].items() if r["original"][0] * 9 == r["original"][1] * 16]
    ultra = [i for i, r in real["big"].items() if r["original"][0] * 9 == r["original"][1] * 32]
    for name, ids in (("wide", wide), ("ultra", ultra), ("all", list(real["big"]))):
        f |= {f"{name}_n": len(ids), f"{name}_big": sum(real["big"][i]["hit"] for i in ids), f"{name}_small": sum(real["small"][i]["hit"] for i in ids)}
    flows = {}
    for r in pod2:
        if r["phase"] == "flows":
            flows.setdefault(r["flow"], []).append(r)
    stuck = lambda x: "x" * 5 in "".join("H" if r["result"] == "hit" else "x" for r in x)
    f |= {"flows": len(flows), "stuck": sum(map(stuck, flows.values()))}
    first = {}
    for r in arm["a"]:
        if r["phase"] == "flows" and r["arm"] == "cured" and r["step"]:
            first.setdefault(r["flow"], []).append(r)
    f |= {"before": sum(map(stuck, first.values())), "before_n": len(first)}
    for name, kind in (("crop", "crops"), ("step", "full_screen")):
        x = [r["hit"] for v in flows.values() for r in v if r["kind"] == kind]
        f |= {f"{name}_hit": sum(x), f"{name}_n": len(x), f"{name}_pct": 100 * sum(x) / len(x)}

    assert {r["new_tokens"] for v in flows.values() for r in v if r["kind"] == "full_screen"} == {3600}, "the pod's full-screen flow steps were not 2560x1440"
    home = [r["result"] == "hit" for r in rows(K / "overnight/hybrid/rows.jsonl") if r["arm"] == "small" and r["fresh"]]
    f |= {"home_hit": sum(home), "home_n": len(home)}

    # Delta Vision's saving, replayed on the logged steps: crops where they are allowed, a fresh full screen after 7 questions, time read off the measured sizes
    steps = [s for s in json.loads((K / "pack/step_mix.json").read_text(encoding="utf-8"))["steps"] if s["tokens"]]

    def saving(rs, ids):
        pts, asked, crops, saved = [(int(k), q(ms(rs, "delta", k, ids), .5)) for k in ("240", "420", "720")], 0, 0, 0.0
        for s in steps:
            if s["full"] or asked == 7:
                asked = 1
                continue
            asked, crops, t = asked + 1, crops + 1, min(max(s["tokens"], 240), 720)
            (x0, y0), (x1, y1) = pts[:2] if t <= 420 else pts[1:]
            saved += f["file_p50"] - (y0 + (y1 - y0) * (t - x0) / (x1 - x0))
        return saved / len(steps), 100 * crops / len(steps)

    f["steps"] = len(steps)
    f["blend"], f["crop_share"] = saving(pod2, False)
    f["blend_ids"] = saving(arm["c"], True)[0]
    f["blend_pct"] = 100 * f["blend"] / f["file_p50"]

    # height slip, counted by its own frozen scorer
    sys.path.insert(0, str(ROOT / "height_slip"))
    import score
    h = {}
    for r in rows(ROOT / "height_slip/results/qwen4_strata.jsonl"):
        h.setdefault((r["set"], r["arm"]), {})[r["id"]] = (*score.read(r), r)
    a, o, s = (h["synthetic", x] for x in ("after", "old", "solo"))
    test = [v for i, v in a.items() if s[i][0] == "hit" and v[2] and v[0] in ("hit", "SLIP")]
    f |= {"new_hit": sum(v[0] == "hit" for v in a.values()), "old_hit": sum(v[0] == "hit" for v in o.values()), "same_n": len(a), "slips": sum(v[0] == "SLIP" for v in test), "testable": len(test)}
    assert set(a) == set(o)
    f |= {"tile_lo": min(b - t for _, t, _, b in score.TILES), "tile_hi": max(b - t for _, t, _, b in score.TILES)}

    # the 8-thread estimate: patch time saved on the home CPU, times 1.5 for the slower pod CPU
    t = json.loads((K / "prep_pod2/evidence/time_prepare.json").read_text(encoding="utf-8"))
    f["mmt8"] = 5 * round((f["file_p50"] - 1.5 * (t["1|1920|PNG level 1"]["processor"] - t["8|1920|PNG level 1"]["processor"])) / 5)  # a rough estimate, so rounded to 5 ms

    # money: create and delete times x price. The first pod's estimate included about 1 cent of disk, the others none
    pods = json.loads((CLOSE / "pod_times.json").read_text(encoding="utf-8"))
    at = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))
    f["gpu_usd"] = sum((at(p["deleted"]) - at(p["created"])).total_seconds() / 3600 * p["usd_per_hour"] for p in pods)
    f["usd"] = sum(round((at(p["deleted"]) - at(p["created"])).total_seconds() / 3600 * p["usd_per_hour"] + p["disk_usd"], 2) for p in pods)
    f["pods"] = pods

    scan = {x["repo"]: x for x in json.loads((CLOSE / "itera_scale_scan.json").read_text(encoding="utf-8"))["repos"]}
    x = scan["IteraCompute/Agent-Venus-35BA3B-NVFP4"]
    f |= {"experts": x["experts"], "differ": x["differ"], "ratio": x["max_ratio"]}
    return f


# Text that must stand in README.md word for word once the numbers are filled in. The braces are computed above.
CLAIMS = [
    "about ${usd:.2f}",
    "| Full screen, 2560x1440, PNG | {big_p50:.0f} / {big_p95:.0f} ms | {big_n} |",
    "| Full screen, 1920x1088, PNG | {png_p50:.0f} / {png_p95:.0f} ms | {png_n} |",
    "| Full screen, 1920x1088, raw PPM from local disk | **{file_p50:.0f} / {file_p95:.0f} ms** | {file_n} |",
    "| Changed regions only, old images resent | {data_lo:.0f} to {data_hi:.0f} / {data_lo95:.0f} to {data_hi95:.0f} ms | {delta_n} per size |",
    "| Changed regions only, old images sent by id (earlier rental) | {ids_lo:.0f} to {ids_hi:.0f} / {ids_lo95:.0f} to {ids_hi95:.0f} ms | {delta_n} per size |",
    "misses the 300 ms p50 target by {over} ms",
    "{real_n} real app screenshots sent as PNG at the same token budget ran at {real_p50:.0f} / {real_p95:.0f} ms",
    "{wide_big} down to {wide_small} of {wide_n}",
    "{ultra_big} down to {ultra_small} of {ultra_n}",
    "{stuck} of {flows} test flows got stuck",
    "an earlier layout lost {before} of {before_n}",
    "stayed at or above {reuse:.1f}%",
    "about {mmt8} ms",
    "{steps} real desktop actions",
    "{crop_share:.0f}% of steps could actually be sent as crops",
    "**{blend:.0f} ms per step**",
    "about {blend_pct:.0f}% of a full-screen step",
    "about {blend_ids:.0f} ms",
    "{crop_hit} of {crop_n} ({crop_pct:.1f}%)",
    "hit {step_hit} of {step_n} at 2560x1440",
    "and {home_hit} of {home_n} at 1920x1088 on my home PC",
    "from {old_hit} to {new_hit} out of {same_n}",
    "{slips} height slips across {testable} testable clicks",
    "{tile_lo} to {tile_hi} px",
    "smaller image ({smaller:.0f} ms)",
    "reading raw PPM locally ({local:.0f} ms)",
    "took {nograph:.0f} ms without them and {graph:.0f} ms with them",
    "about {graph_crops:.0f} ms",
    "{differ:,} of {experts:,} experts",
    "up to {ratio:.1f} times apart",
    "the {crop_pct:.1f}% pod score",
    "The {file_p50:.0f} ms full-screen figure",
    "for {blend:.0f} ms did not make sense",
]
# Names, dates, settings and limits that hold digits but are not results
CONSTANTS = [
    "December 23 to 25, 2026", "September 2, 2026", "2026-12-25", "RTX 5090", "32 GB", "Qwen4-35B-A3B", "NVFP4",
    "2560x1440", "1920x1088", "1440p", "1088p", "16:9", "32:9", "300 ms at p50", "400 ms at p95", "400 ms p95 line",
    "p50", "p95", "0 to 1000", "`max_prefill_cudagraph_capture_tokens: 1024`", "`--encoder-cache-size 8192`",
    "8 CPU threads instead of 1", "Agent-Venus-35BA3B-NVFP4", "`kt1b/`", "5090", "20 synthetic multi-step flows",
]


def numbers():
    print("1 NUMBERS in README.md, recomputed from raw rows")
    f, text = facts(), (ROOT / "README.md").read_text(encoding="utf-8")
    left = text
    for c in CLAIMS:
        want = c.format(**f)
        if ok(want in text, want):
            left = left.replace(want, " ")
    ok(abs(f["usd"] - f["gpu_usd"]) < 0.03, f"cost: GPU time x price = ${f['gpu_usd']:.3f}, within 3 cents of the stated ${f['usd']:.2f}")
    known = json.loads((CLOSE / "upstream_checks.json").read_text(encoding="utf-8"))
    for n, x in known["github"].items():
        if f"#{n}" in left:
            ok(f"[#{n}]({x['url']})" in text, f"#{n} links to {x['url']} ({x['state']} on {known['checked']}: {x['title'][:70]})")
            left = left.replace(f"#{n}", " ")
    left = re.sub(r"\]\([^)]*\)", "] ", left)
    for c in sorted(CONSTANTS, key=len, reverse=True):
        left = left.replace(c, " ")
    left = re.sub(r"(?m)^\d\. ", "", left)  # list numbers
    stray = [f"line {i}: ...{line[max(0, m.start() - 30):m.end() + 30]}..." for i, line in enumerate(left.splitlines(), 1) for m in re.finditer(r"\d+", line)]
    ok(not stray, "no number in README.md is unknown to this script" + "".join(f"\n         {s}" for s in stray))
    log = (CLOSE / "load_on_main.txt").read_text(encoding="utf-8")
    ok(known["vllm_main"] in log and "LOADING FAILS" in log.split("target_only:")[0] and "up's own scale is used: False" in log.split("target_only:")[1] and "must match w3_weight_global_scale" in log, "vLLM main: the published file fails to load, the corrected config loads and gets one scale for both halves, with a warning")
    old = (K / "prep_pod2/evidence/load_repaired.txt").read_text(encoding="utf-8")
    ok("up's own scale is used: False" in old, "the rented version: one scale for both halves")
    ok("estimate from timing the preprocessing step on a desktop CPU only" in text and "never ran it on the 5090" in text, "the 8-thread estimate is disclosed as desktop-CPU-only and never run on the 5090")
    ok("impact on live GPU outputs was not tested" in text, "the effect of the vLLM fault on a live GPU is disclosed as not tested")
    logs = {p["pod"]: K / f"{p['pod']}_results" for p in f["pods"]}
    if all((d / "api_log.jsonl").exists() for d in logs.values()):
        for p in f["pods"]:
            calls = [(r["at"], r["status"]) for r in rows(logs[p["pod"]] / "api_log.jsonl")]
            created = next(a for a, s in calls if s == 201)
            lag = (datetime.fromisoformat(created.replace("Z", "+00:00")) - datetime.fromisoformat(p["created"].replace("Z", "+00:00"))).total_seconds()
            ok(0 <= lag <= 10 and p["deleted"] in {a for a, s in calls if s == 204}, f"{p['pod']}: public create and delete times agree with the private API log")
    else:
        skip("pod times against the private API logs")
    session, venus = ROOT / "kt1a/data/session_v2_20261223_182046.jsonl", K / "pod2_results/results/venus.log"
    if session.exists():
        act = [r for r in rows(session) if r["type"] == "action"]
        ok([r["sparse_tiles"] > 0 for r in act] == [s["tokens"] > 0 for s in json.loads((K / "pack/step_mix.json").read_text(encoding="utf-8"))["steps"]] and sum(r["sparse_tiles"] > 0 for r in act) == f["steps"],
           f"the {f['steps']} steps are the ones that changed something in the raw KT-1A log ({len(act)} actions)")
    else:
        skip("the logged steps against the private KT-1A log")
    if venus.exists():
        ok(f"adjusted {f['differ']} expert halves" in venus.read_text(encoding="utf-8"), f"the rented machine's own log counted the same {f['differ']:,} experts")
    else:
        skip("the expert count against the private pod log")


# ------------------------------------------------------------------ 2.-4. audit, pods, servers
def audit():
    print("2 AUDIT kt1b/audit_dryrun.py")
    if not (K / "dryrun").exists():
        return skip("audit_dryrun.py needs the private dry-run logs")
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", str(K / "audit_dryrun.py")], capture_output=True, text=True, encoding="utf-8")
    last = (r.stdout.strip().splitlines() or ["no output"])
    print("       " + last[-2][:230] if len(last) > 1 else "")
    ok(r.returncode == 0 and last[-1] == "NO PROBLEMS", f"audit_dryrun.py says: {last[-1][:300]}")


def runpod_key():
    v = os.environ.get("RUNPOD_API_KEY")
    if not v and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                v = winreg.QueryValueEx(k, "RUNPOD_API_KEY")[0]
        except OSError:
            pass
    return v


def pods():
    print("3 PODS")
    key = runpod_key()
    if not key:
        return skip("GET /v2/pods needs RUNPOD_API_KEY")
    req = urllib.request.Request("https://api.runpod.io/v2/pods", headers={"Authorization": f"Bearer {key}", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            status, d = r.status, json.loads(r.read())
    except (OSError, ValueError) as e:
        return ok(False, f"GET /v2/pods gave no usable answer: {type(e).__name__}")
    found = d.get("pods") if isinstance(d, dict) else None
    ok(status == 200 and found == [], f"GET /v2/pods -> HTTP {status}, live pods: {'no list in the answer' if found is None else len(found)}")


SERVER = r"llama-server|vllm(\.exe)?[\"']? +serve|vllm\.entrypoints|sglang|launch_server|strata[^ ]*[\"']? +serve|serve_strata|fake_server"


def servers():
    print("4 LOCAL SERVERS")
    for port in (8000, 18080, 18180, 18181, 18190):
        with socket.socket() as s:
            s.settimeout(0.5)
            ok(s.connect_ex(("127.0.0.1", port)) != 0, f"port {port} is closed")
    if sys.platform == "win32":
        cmd = ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.Name)`t$($_.CommandLine)\" }"]
    else:
        cmd = ["ps", "-eo", "pid,comm,args"]
    samples = ("llama-server.exe -m x", "vllm serve /m", "python -m sglang.launch_server", r"strata.exe serve --port 1", "bash serve_strata.sh")
    ok(all(re.search(SERVER, x, re.I) for x in samples), "the process search recognises every kind of server this project used")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = r.stdout.splitlines()
    hits = [x.split("\t")[:2] for x in lines if re.search(SERVER, x, re.I) and "Win32_Process" not in x]
    ok(r.returncode == 0 and len(lines) > 20 and not hits, f"no model server among {len(lines)} processes {hits or ''}")


# ------------------------------------------------------------------ 5. hygiene
LEAKS = {
    "home folder": r"[A-Za-z]:(?:\\+|/)Users(?:\\+|/)\w|/[a-z]/Users/\w|/home/(?!user\b)\w",
    "address": r"(?<![\d.=])(?!127\.0\.0\.1|0\.0\.0\.0)(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
    "ssh login": r"\bssh\s+(?:-\S+\s+)*\S+@|\broot@|ssh-(?:rsa|ed25519)\s+AAAA",
    "e-mail": r"[\w.+-]+@[\w-]+\.(?:com|net|org|io|dev|ai|me)\b",
    "key": r"\brpa_\w{20,}|\bhf_[A-Za-z]{20,}|\bsk-[\w-]{20,}|\bgh[pousr]_\w{20,}|\bgithub_pat_\w{20,}|\bAKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|Bearer\s+[\w-]{20,}",
    "pod id": r"\b(?=[a-z0-9]{14}\b)(?=[a-z]*\d)(?=(?:[a-z0-9]*\d){2})(?=(?:\d*[a-z]){6})[a-z0-9]{14}\b",
}
PICTURES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".ppm", ".mp4", ".webm", ".pdf", ".html", ".exe", ".tar", ".gz", ".zip", ".log"}
MUST_HIDE = [
    "06-closeout-and-lane-sweep.md", "03-research-log.md", "RESEARCH-PROMPT.md", "closeout/private_words.txt", "closeout/upstream_raw/i54974.json", "kt1a/data/session.jsonl", "kt1b/pod2_results/pod.json",
    "kt1b/pod2_results/api_log.jsonl", "kt1b/pod2_results/watch.log", "kt1b/pod2_results/results.tar.gz", "kt1b/pack2/ssp/x.png", "kt1b/pod2_results/results/kt1b/runs/vllm_q4.server.log",
    "kt1c/data/pairs_200/x.png", "height_slip/data/real_blender_010_800x352.png", "height_slip/logs/qwen4_strata.server.log", "height_slip/new.png", "README.png", ".env", "kt2_diag/x.png", "new_folder/anything.txt",
]


def scan(name, text, words):
    found = [f"{name}: {what}: line {text[:m.start()].count(chr(10)) + 1}" for what, p in LEAKS.items() for m in list(re.finditer(p, text))[:3]]
    low = text.lower()
    return found + [f"{name}: private word number {i}" for i, w in enumerate(words, 1) if re.search(rf"(?<!\w){re.escape(w.lower())}(?!\w)", low)]


def hygiene():
    print("5 HYGIENE of everything .gitignore lets through")
    words = {Path.home().name}
    if (CLOSE / "private_words.txt").exists():
        words |= {w.strip() for w in (CLOSE / "private_words.txt").read_text(encoding="utf-8").splitlines() if w.strip() and not w.startswith("#")}
    else:
        skip("closeout/private_words.txt is missing: names, employer and places are not searched for")
    words = sorted(w for w in words if len(w) > 2)
    # the scanner must catch planted leaks before its silence means anything. Built from pieces, so that this file stays clean
    planted = ["C:" + "\\Users\\" + "someone\\x", "/c/" + "Users/someone", "149" + ".36.1.9", "ssh" + " -p 38145 root" + "@host", "me" + "@example" + ".com", "hf" + "_" + "a" * 30, "wxdoz9" + "xksm90e5", "the word " + words[0]]
    ok(all(scan("x", p, words) for p in planted), f"the scanner catches all {len(planted)} planted leaks")
    with tempfile.TemporaryDirectory() as tmp:
        git = ["git", "-c", "core.excludesFile=", "-c", "core.quotePath=false", f"--git-dir={tmp}/g", f"--work-tree={ROOT}"]
        subprocess.run(["git", "init", "-q", "--bare", f"{tmp}/g"], check=True, capture_output=True)
        subprocess.run(["git", f"--git-dir={tmp}/g", "config", "core.bare", "false"], check=True, capture_output=True)
        run = lambda *a, **k: subprocess.run([*git, *a], capture_output=True, text=True, encoding="utf-8", cwd=ROOT, **k)
        public = [x for x in run("ls-files", "-o", "--exclude-standard").stdout.splitlines() if x]
        hidden = set(run("check-ignore", "--no-index", "-z", "--stdin", input="\0".join(MUST_HIDE) + "\0").stdout.split("\0"))
    ok(set(MUST_HIDE) <= hidden, f".gitignore hides all {len(MUST_HIDE)} private sample paths {sorted(set(MUST_HIDE) - hidden) or ''}")
    ok({"README.md", "verify_closeout.py", ".gitignore"} <= set(public) and len(public) < 60, f"{len(public)} files would be public")
    leaks = []
    for name in public:
        p = ROOT / name
        if p.suffix.lower() in PICTURES or p.stat().st_size > 1_500_000:
            leaks.append(f"{name}: picture, log, archive or over 1.5 MB")
            continue
        try:
            leaks += scan(name, p.read_text(encoding="utf-8"), words)
        except UnicodeDecodeError:
            leaks.append(f"{name}: not a text file")
    ok(not leaks, f"0 leaks in them ({sum((ROOT / n).stat().st_size for n in public) / 1e6:.1f} MB, {len(words)} private words)" + "".join(f"\n         {x}" for x in leaks[:40]))
    links = re.findall(r"\]\((?!https?://)([^)#]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    gone = [x for x in links if x not in public and not any(n.startswith(x.rstrip("/") + "/") for n in public)]
    ok(not gone, f"all {len(links)} local links in README.md point to public files {gone or ''}")
    for name in public:
        print(f"       {name}")


if __name__ == "__main__":
    for step in (numbers, audit, pods, servers, hygiene):
        try:
            step()
        except Exception as e:  # noqa: BLE001  a check that cannot run is a failure, and the others still run
            ok(False, f"{step.__name__} stopped: {type(e).__name__}: {str(e)[:300]}")
    print(f"\nFAILED: {len(bad)}" + "".join(f"\n  {b.splitlines()[0]}" for b in bad) if bad else "\nCLOSEOUT OK" if not unchecked else f"\nNOTHING FAILED, BUT {len(unchecked)} NOT CHECKED")
    sys.exit(1 if bad else 2 if unchecked else 0)
