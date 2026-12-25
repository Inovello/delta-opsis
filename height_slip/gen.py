"""Draws the pictures and writes data/items.json.   python -B gen.py"""
import json, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent; OUT = HERE / "data"; OUT.mkdir(exist_ok=True)
SSP = HERE.parent / "kt1c" / "data" / "screenspot_pro"
SIZES = [(448, 128), (352, 320), (800, 352), (1600, 256), (1280, 704), (640, 640), (1024, 1024), (512, 1088)]
A = "Export Archive Rename Publish Review Assign Merge Resolve Inspect Duplicate Schedule Restore Verify Compare Forward Unlock Convert Attach Refresh Collapse Approve Decline Import Translate Snooze Highlight".split()
Bw = "Invoice Report Folder Budget Contract Ticket Roster Backup Payroll Draft Channel Dataset Template Calendar Project Receipt Gallery Checklist Shipment Journal Survey Policy Network Voucher Agenda Library".split()
THEMES = [("#f4f5f7", "#ffffff", "#1f2430", "#c8ccd4", "#2563eb"), ("#1e1f25", "#2b2d36", "#e8eaf0", "#454955", "#7c9cff"), ("#fbf7ef", "#fffdf8", "#3b2f20", "#d9cdb8", "#b45309"), ("#eef6f3", "#ffffff", "#12352b", "#b9d6cc", "#0f766e")]
font = lambda n, b=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if b else "segoeui.ttf"), n)
def names(r, n):
    return r.sample([f"{a} {b}" for a in A for b in Bw], n)
def panel(w, h, r, labels):
    bg, card, ink, line, acc = r.choice(THEMES); im = Image.new("RGB", (w, h), bg); d = ImageDraw.Draw(im); boxes = []
    if h >= 300:
        d.rectangle((0, 0, w, 34), fill=card, outline=line); d.text((12, 7), f"Workspace {r.randrange(100, 999)}", font=font(14, True), fill=ink)
    top = 40 if h >= 300 else 4
    for lab in labels:
        fs = r.choice([13, 14, 15, 16]); f = font(fs); tw = d.textlength(lab, font=f); bw, bh = int(tw) + r.choice([18, 24, 30]), fs + r.choice([12, 14, 18])
        for _ in range(400):
            if w - bw - 6 <= 6 or h - bh - 4 <= top: break
            x, y = r.randrange(6, w - bw - 5), r.randrange(top, h - bh - 3)
            if all(x + bw + 8 < b[0] or b[2] + 8 < x or y + bh + 6 < b[1] or b[3] + 6 < y for _, b in boxes):
                kind = r.randrange(3)
                d.rounded_rectangle((x, y, x + bw, y + bh), 5, fill=acc if kind == 0 else card, outline=acc if kind == 1 else line)
                d.text((x + (bw - tw) / 2, y + bh / 2), lab, font=f, fill="#ffffff" if kind == 0 else ink, anchor="lm"); boxes.append((lab, (x, y, x + bw, y + bh))); break
    return im, boxes
def main():
    r = random.Random(20261225); items = []
    n_lab = lambda w, h: max(4, min(26, w * h // 14000))
    first = {}
    for name, (w, h) in {"big": (2560, 1440), "small": (1280, 736)}.items():
        im, _ = panel(w, h, r, [f"{a} {b}" for a, b in zip(r.choices(["Open", "Pin", "Sort", "Mute", "Hide", "Copy"], k=60), r.choices(["Sidebar", "Timeline", "Inbox", "Dashboard", "Wiki", "Board", "Notes", "Feed"], k=60))][: 48 if name == "big" else 20])
        im.save(OUT / f"first_{name}.png"); first[name] = f"first_{name}.png"
    for w, h in SIZES:
        im, _ = panel(w, h, r, [f"Open {x}" for x in r.sample(["Sidebar", "Timeline", "Inbox", "Dashboard", "Wiki", "Board", "Notes", "Feed", "Queue", "Vault", "Studio", "Portal"], min(12, n_lab(w, h)))])
        im.save(OUT / f"twin_{w}x{h}.png")
        for k in range(15):
            lo = (.25, .45, .65)[k % 3]; hi = lo + .30  # target heights spread evenly over the lower three quarters
            while True:
                im, bx = panel(w, h, r, names(r, n_lab(w, h)))
                ok = [b for b in bx if lo <= (b[1][1] + b[1][3]) / 2 / h <= hi]
                if ok and len(bx) >= 3: break
            lab, b = r.choice(ok); i = f"syn_{w}x{h}_{k:02d}"; im.save(OUT / f"{i}.png")
            items.append({"id": i, "set": "synthetic", "size": [w, h], "file": f"{i}.png", "bbox": b, "ask": f"Click '{lab}'", "first": "big"})
    M = [m for m in json.loads((HERE.parent / "kt1b" / "pack2" / "ssp.json").read_text(encoding="utf-8"))]
    M = [m for m in (M if isinstance(M[0], dict) else []) if abs(m["original"][0] / m["original"][1] - 16 / 9) < .02]; r.shuffle(M)
    man = {m["id"]: m for m in json.loads((SSP / "manifest_100.json").read_text(encoding="utf-8"))}; used = 0
    for k, m in enumerate(M):
        w, h = SIZES[k % 8]; b = m["bbox"]; W, H = m["original"]
        if b[2] - b[0] > w - 20 or b[3] - b[1] > h - 12 or w > W or h > H: continue
        src = man[m["id"]]; p = next((c for c in (SSP / "images" / src["img_rel"], SSP / src["img_rel"]) if c.exists()), None)
        if p is None: raise SystemExit(f"no picture for {m['id']}: {src}")
        im = Image.open(p).convert("RGB"); assert im.size == (W, H), (im.size, W, H)
        f = r.uniform(.3, .92); x0 = min(max(0, int((b[0] + b[2]) / 2 - r.uniform(.15, .85) * w)), W - w); y0 = min(max(0, int((b[1] + b[3]) / 2 - f * h)), H - h)
        x0 = max(min(x0, b[0] - 4), b[2] + 4 - w, 0); y0 = max(min(y0, b[1] - 3), b[3] + 3 - h, 0); x0, y0 = min(x0, W - w), min(y0, H - h)
        i = f"real_{m['id'][4:]}_{w}x{h}"; im.crop((x0, y0, x0 + w, y0 + h)).save(OUT / f"{i}.png"); im.resize((1920, 1088), Image.LANCZOS).save(OUT / f"{i}_first.png")
        items.append({"id": i, "set": "real", "size": [w, h], "file": f"{i}.png", "bbox": [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0], "ask": f"Click target: {m['instruction']}", "first": f"{i}_first.png"}); used += 1
    for it in items:
        b, (w, h) = it["bbox"], it["size"]; assert 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h, it
    (OUT / "items.json").write_text(json.dumps(items, indent=0), encoding="utf-8"); print(len(items), "items,", used, "real")
if __name__ == "__main__": main()
