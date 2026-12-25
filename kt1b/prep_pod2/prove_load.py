"""Does our pinned image load IteraCompute's Agent-Venus NVFP4 file? Runs the image's OWN code (quant config, layer construction, kernel selection, weight loader) on the CPU with the real config.json and one real-sized expert layer.
  python prove_load.py published|target_only|repaired|radixark [--backend auto|b12x|flashinfer_b12x|flashinfer_cutlass]
The GPU is only pretended to be SM 12.0 (RTX 5090) for the selection; no kernel runs here."""
import json
import sys
from pathlib import Path
from unittest import mock

import vllm_cpu  # noqa: F401
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import layer as L
from vllm.platforms import current_platform

HERE, what = Path(__file__).resolve().parent, sys.argv[1]
backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "auto"
P = type(current_platform)
cap = mock.patch.object(P, "get_device_capability", classmethod(lambda c, *a, **k: __import__("vllm.platforms.interface", fromlist=["x"]).DeviceCapability(12, 0)))
cap.start()
import vllm.utils.flashinfer as FI  # noqa: E402

for n in dir(FI):  # flashinfer 0.7.6 with its kernels is in the image (Requires-Dist, `flashinfer download-kernels` in its history, its use in Pod 1b's log); here it is only missing
    if n.startswith("has_flashinfer"):
        for m in [m for m in sys.modules.values() if getattr(m, "__name__", "").startswith("vllm") and getattr(m, n, None) is not None]:
            setattr(m, n, lambda *a, **k: True)
cfg = json.loads((HERE / "venus" / ("radixark" if what == "radixark" else "itera") / "config.json").read_text(encoding="utf-8"))
if what in ("repaired", "target_only"):
    cfg["quantization_config"]["config_groups"]["group_0"]["targets"] = ["RoutedExperts"]
if what == "radixark":
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig as Q
    qc = Q.from_config(cfg["quantization_config"])
else:
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig as Q
    qc = Q.from_config(cfg["quantization_config"])
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration as M  # noqa: E402

qc.packed_modules_mapping = dict(M.packed_modules_mapping)
mapper = getattr(M, "hf_to_vllm_mapper", None)
if mapper is not None:
    qc.apply_vllm_mapper(mapper)
vc = VllmConfig()
vc.device_config.device = torch.device("cpu")
vc.kernel_config.moe_backend = backend
t = cfg["text_config"]
E, H, N = t["num_experts"], t["hidden_size"], t["moe_intermediate_size"]
name = "language_model.model.layers.5.mlp.experts"
print(f"{what}: {E} experts, hidden {H}, intermediate {N}, backend {backend}")
real_empty = torch.empty
import types  # noqa: E402

import vllm.distributed.parallel_state as PS  # noqa: E402

one = types.SimpleNamespace(world_size=1, rank_in_group=0, rank=0, device_group=types.SimpleNamespace(size=lambda: 1), ranks=[0])
for m in [m for m in list(sys.modules.values()) if getattr(m, "__name__", "").startswith("vllm")]:
    for n in ("get_tp_group", "get_dp_group", "get_pcp_group", "get_ep_group"):
        if getattr(m, n, None) is getattr(PS, n):
            setattr(m, n, lambda: one)
where = "cpu" if what in ("repaired", "target_only") and "--no-load" not in sys.argv else "meta"
with set_current_vllm_config(vc), torch.device(where):
    try:
        moe = L.FusedMoEFactory(num_experts=E, top_k=t["num_experts_per_tok"], hidden_size=H, intermediate_size=N, params_dtype=torch.bfloat16, quant_config=qc, tp_size=1, dp_size=1, pcp_size=1, prefix=name)
    except Exception as e:  # noqa: BLE001
        print("  LAYER CANNOT BE BUILT:", type(e).__name__, str(e)[:600])
        sys.exit(1)
ex = next(m for m in moe.modules() if type(m).__name__ == "RoutedExperts")
size = sum(p.numel() * p.element_size() for p in ex.parameters())
print("  method:", type(ex.quant_method).__name__, "| kernel:", getattr(getattr(ex.quant_method, "experts_cls", None), "__name__", None), "|", getattr(getattr(ex.quant_method, "nvfp4_backend", None), "value", ""), f"| {size / 2 ** 20:.0f} MiB per layer = {40 * size / 2 ** 30:.1f} GiB for 40 layers")
for n, p in ex.named_parameters():
    print("   ", n, tuple(p.shape), str(p.dtype)[6:])

if what == "radixark" or "--no-load" in sys.argv:
    sys.exit()

# ------------------------------------------------ the real weight loader, with this layer's real names and shapes
K = json.loads((HERE / "venus" / "itera_headers.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE.parent / "pod"))
import fix_venus as F  # noqa: E402

pre = "model.language_model.layers.5.mlp.experts."
T, g = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}, torch.Generator().manual_seed(1)
ck = {}
for k, v in K.items():
    if k.startswith(pre):
        x, shape = k[len(pre):], v["shape"]
        w = torch.randint(0, 127, shape, dtype=torch.uint8, generator=g) if v["dtype"] != "F32" else torch.rand(shape, generator=g) + 1
        w = w.view(T[v["dtype"]]) if v["dtype"] == "F8_E4M3" else w
        if what == "repaired":
            if x.endswith("weight_global_scale"):
                w = w.reshape(shape[0], -1, 1)
            x = F.RENAME[x]
        ck[x] = w
for p in ex.parameters():
    p.data.zero_() if p.dtype != torch.float8_e4m3fn else p.data.view(torch.uint8).zero_()


class Wrap(torch.nn.Module):  # AutoWeightsLoader walks language_model.model.layers.5.mlp.experts exactly like this
    pass


def nest(names, leaf):
    m = leaf
    for n in reversed(names):
        w = Wrap()
        w.add_module(n, m)
        m = w
    return m


from vllm.model_executor.models.utils import AutoWeightsLoader  # noqa: E402

root = nest(["language_model", "model", "layers", "5", "mlp", "experts"], ex)
try:
    got = AutoWeightsLoader(root).load_weights(((pre + k, v) for k, v in ck.items()), mapper=mapper)
except Exception as e:  # noqa: BLE001
    print("  LOADING FAILS:", type(e).__name__, str(e)[:300])
    sys.exit(1)
print("  loaded into:", sorted({x.rsplit(".", 1)[-1] for x in got}))
b = lambda t: t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t
ok = {"w13_weight_packed": "gate_up_proj_packed", "w13_weight_scale": "gate_up_proj_scale", "w13_weight_global_scale": "gate_up_proj_global_scale", "w2_weight_packed": "down_proj_packed", "w2_weight_scale": "down_proj_scale", "w2_weight_global_scale": "down_proj_global_scale"}
for p, c in ok.items():
    same = torch.equal(b(getattr(ex, p).data), b(ck[c]).reshape(getattr(ex, p).shape))
    print(f"    {p:26s} equal to the file, every value: {same}")
    assert same
seen = {}


class Stop(Exception):
    pass


def spy(**k):
    seen.update(k)
    raise Stop


import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 as Z  # noqa: E402

Z.convert_to_nvfp4_moe_kernel_format = spy
try:
    ex.quant_method.process_weights_after_loading(ex)
except Stop:
    pass
f = ck["gate_up_proj_global_scale"].reshape(256, 2)
print("  what the kernel gets for gate AND up: one scale per expert,", tuple(seen["w13_scale_2"].shape), "= 1 / gate's scale:", torch.equal(seen["w13_scale_2"], 1.0 / f[:, 0]), "| up's own scale is used:", torch.equal(seen["w13_scale_2"], 1.0 / f[:, 1]))
