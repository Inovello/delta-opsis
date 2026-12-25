"""40 new full screens for the tile arms -> data/tiles.json.   python -B gen_tiles.py"""
import json, random
from gen import OUT, names, panel
TILES = [(0, 0, 1280, 704), (1280, 0, 2560, 704), (0, 704, 1280, 1440), (1280, 704, 2560, 1440)]
r, items = random.Random(977), []
for k in range(40):
    t = TILES[k % 4]
    while True:
        im, bx = panel(2560, 1440, r, names(r, 44))
        ok = [b for b in bx if t[0] <= b[1][0] and b[1][2] <= t[2] and t[1] <= b[1][1] and b[1][3] <= t[3] and (b[1][1] + b[1][3]) / 2 - t[1] > .25 * (t[3] - t[1])]
        if ok: break
    lab, b = r.choice(ok); im.save(OUT / f"screen_{k:02d}.png", compress_level=1); items.append({"id": f"screen_{k:02d}", "set": "tiles", "size": [2560, 1440], "file": f"screen_{k:02d}.png", "bbox": b, "ask": f"Click '{lab}'", "tile": k % 4 + 1})
    for i, q in enumerate(TILES, 1): im.crop(q).save(OUT / f"screen_{k:02d}_t{i}.png", compress_level=1)
(OUT / "tiles.json").write_text(json.dumps(items), encoding="utf-8"); print(len(items))
