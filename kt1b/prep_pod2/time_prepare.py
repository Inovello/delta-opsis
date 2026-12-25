"""Where do the 115-140 ms `prepare` of a 2560x1440 screen go? Every step of the image's own path, timed on this PC's CPU with real screens: decode base64, decode the file, hash, Hugging Face image processor
(patches), text tokens, copy for the engine. No GPU. Absolute times differ from the pod's EPYC; the shares are what counts.   python time_prepare.py"""
import io
import json
import statistics as st
import sys
import time
from pathlib import Path

import vllm_cpu  # noqa: F401
import numpy as np
import pybase64
import torch
from PIL import Image
from transformers import AutoImageProcessor
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.media.image import ImageMediaIO
from vllm.v1.serial_utils import MsgpackEncoder

HERE = Path(__file__).resolve().parent
proc = AutoImageProcessor.from_pretrained(HERE / "venus" / "qwen4", size={"longest_edge": 4194304, "shortest_edge": 65536})
io_ = ImageMediaIO()
frames = sorted((HERE.parent / "pack" / "frames").glob("*.png"))[:24]
ms = lambda t: (time.perf_counter() - t) * 1000


def enc(im, fmt, **k):
    b = io.BytesIO()
    im.save(b, fmt, **k)
    return b.getvalue()


out = {}
for threads in (1, 8):
    torch.set_num_threads(threads)
    for size in ((2560, 1440), (1920, 1088)):
        for name, fmt, k in (("PNG level 1", "PNG", {"compress_level": 1}), ("PNG level 0", "PNG", {"compress_level": 0}), ("BMP", "BMP", {}), ("PPM", "PPM", {}), ("JPEG 95", "JPEG", {"quality": 95})):
            if threads == 8 and name != "PNG level 1":
                continue
            T = {x: [] for x in ("json", "base64", "decode", "hash", "processor", "to engine")}
            kb = []
            for f in frames:
                im = Image.open(f).convert("RGB")
                im = im if im.size == size else im.resize(size, Image.Resampling.LANCZOS)
                b = enc(im, fmt, **k)
                body = json.dumps({"url": pybase64.b64encode(b).decode()}).encode()
                kb.append(len(b) / 1024)
                t = time.perf_counter()
                u = json.loads(body)["url"]
                T["json"].append(ms(t))
                t = time.perf_counter()
                raw = pybase64.b64decode(u, validate=True)
                T["base64"].append(ms(t))
                t = time.perf_counter()
                m = io_.load_bytes(raw)
                T["decode"].append(ms(t))
                t = time.perf_counter()
                MultiModalHasher.hash_kwargs("blake3", image=m)
                T["hash"].append(ms(t))
                t = time.perf_counter()
                x = proc(images=[m.media], return_tensors="pt", do_rescale=False, do_normalize=False)
                T["processor"].append(ms(t))
                t = time.perf_counter()
                bufs = MsgpackEncoder().encode({"pixel_values": x["pixel_values"]})
                sum(len(memoryview(z).tobytes()) for z in bufs)  # one copy across the process border
                T["to engine"].append(ms(t))
            v = {a: st.median(b) for a, b in T.items()}
            out[f"{threads}|{size[0]}|{name}"] = v
            print(f"torch threads {threads} | {size[0]}x{size[1]} {name:12s} {st.median(kb):7.0f} KB | " + " | ".join(f"{a} {b:5.1f}" for a, b in v.items()) + f" | sum {sum(v.values()):5.1f} ms", flush=True)
            if name == "PNG level 1":
                print("      pixel_values", tuple(x["pixel_values"].shape), x["pixel_values"].dtype, f"{x['pixel_values'].numel() * x['pixel_values'].element_size() / 1e6:.0f} MB")
(HERE / "evidence" / "time_prepare.json").write_text(json.dumps(out, indent=1))
