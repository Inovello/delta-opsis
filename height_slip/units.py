"""After the run, exploratory: do the wrong numbers fit pixels instead of 0-1000?   python -B units.py"""
import json, random, re, sys
from collections import Counter
from score import TILES, read
sys.stdout.reconfigure(encoding="utf-8")
R = [json.loads(l) for l in open("results/qwen4_strata.jsonl", encoding="utf-8")]; S = []
for r in R:
    if r["arm"] not in ("old", "tiles_old", "tiles_noex") or read(r)[0] in ("hit", "malformed", "other picture"): continue
    _, x, y = map(int, re.search(r"c\s+(\d+)[\s,]+(\d+)[\s,]+(\d+)", r["raw"]).groups()); b, (w, h) = r["bbox"], r["size"]
    if "tile" in r: t = TILES[r["tile"] - 1]; w, h = t[2] - t[0], t[3] - t[1]; b = (b[0] - t[0], b[1] - t[1], b[2] - t[0], b[3] - t[1])
    S.append((r["arm"], r["id"], w, h, b, x, y))
def label(v, lo, hi, size, frame, tol=15):
    c = []
    if lo / size * 1000 - tol <= v <= hi / size * 1000 + tol: c.append("0-1000")
    if lo - tol * size / 1000 <= v <= hi + tol * size / 1000: c.append("pixels")
    if frame and lo / size * frame - tol <= v <= hi / size * frame + tol: c.append("pixels of 1280x720")
    return c
def count(S, shuffle=None):
    n = Counter()
    for k, (a, i, w, h, b, x, y) in enumerate(S):
        if shuffle: x, y = shuffle[k]
        X, Y = label(x, b[0], b[2], w, 1280 if a != "old" else 0), label(y, b[1], b[3], h, 720 if a != "old" else 0); n["both axes explained" if X and Y else "not explained"] += 1
        if not shuffle: print(f"  {a:10s} {i:16s} {w}x{h} said {x:4d},{y:4d} | x: {'/'.join(X) or '?'} | y: {'/'.join(Y) or '?'}")
    return n
n = count(S); print("\nwrong clicks", len(S), dict(n)); rng = random.Random(1); xy = [(s[5], s[6]) for s in S]
null = sorted(count(S, rng.sample(xy, len(xy)))["both axes explained"] for _ in range(1000)); print("same test on answers borrowed from other misses: average", sum(null) / 1000, "95% below", null[949])
A = {a: {r["id"]: read(r)[0] == "hit" for r in R if r["set"] == "synthetic" and r["arm"] == a} for a in ("after", "old")}
print("same 120 pictures: new prompt right and old wrong", sum(A["after"][i] and not A["old"][i] for i in A["old"]), "| old right and new wrong", sum(A["old"][i] and not A["after"][i] for i in A["old"]))
