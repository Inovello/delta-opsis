"""python -B score.py [engine ...]   Counts by PLAN.md."""
import json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); HERE = Path(__file__).resolve().parent
TILES = [(0, 0, 1280, 704), (1280, 0, 2560, 704), (0, 704, 1280, 1440), (1280, 704, 2560, 1440)]
def read(r):
    """-> what happened, factor y said / y true"""
    m = re.search(r"c\s+(\d+)[\s,]+(\d+)[\s,]+(\d+)", r["raw"]); b, (w, h) = r["bbox"], r["size"]
    if not m: return "malformed", None, None
    n, x, y = map(int, m.groups())
    if r["arm"] in ("tiles_old", "tiles_noex"):
        if n != r["tile"]: return "other picture", None, None
        t = TILES[n - 1]; w, h = t[2] - t[0], t[3] - t[1]; b = (b[0] - t[0], b[1] - t[1], b[2] - t[0], b[3] - t[1])
    X, Y, tx, ty = (b[0] + b[2]) / 2 / w * 1000, (b[1] + b[3]) / 2 / h * 1000, (b[2] - b[0]) / w * 500, (b[3] - b[1]) / h * 500
    xok, yok = abs(x - X) <= tx + 15, abs(y - Y) <= ty + 15
    return ("hit" if xok and yok else "SLIP" if xok else "x wrong" if yok else "both wrong"), y / Y, .28 * Y > ty + 20
def table(rows):
    G = defaultdict(dict)
    for r in rows: G[r["set"], r["arm"]][r["id"]] = (*read(r), r)
    for (s, a), d in sorted(G.items(), key=lambda k: (k[0][0] != "synthetic", k[0])):
        solo = G.get((s, "solo"), {}); base = {i: v for i, v in d.items() if a in ("solo",) or not solo or solo.get(i, ("",))[0] == "hit"}
        test = [v for v in base.values() if v[2] and v[0] in ("hit", "SLIP")]; slip = [v for v in test if v[0] == "SLIP"]
        print(f"{s:9s} {a:11s} n={len(d):3d} hits {sum(v[0] == 'hit' for v in d.values()):3d}  {dict(Counter(v[0] for v in d.values() if v[0] != 'hit'))} | testable {len(test):3d}, slips {len(slip):2d} = {100 * len(slip) / max(1, len(test)):.0f}%  factors {sorted(round(v[1], 2) for v in slip)[:30]}")
    return G
if __name__ == "__main__":
    for p in sorted((HERE / "results").glob("*.jsonl")):
        if "smoke" in p.name or (sys.argv[1:] and p.stem not in sys.argv[1:]): continue
        print(f"\n### {p.stem}"); table([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()])
