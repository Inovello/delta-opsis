"""Lets the pinned image's own vLLM Python code (image/layer30, SHA-256 checked) be imported on this PC without GPU, CUDA or Linux: only things that do not exist here are replaced by empty stand-ins.
The GPU is hidden. Used by the prove_*.py checks."""
import importlib.abc
import importlib.machinery
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

os.environ.update(CUDA_VISIBLE_DEVICES="", VLLM_USAGE_STATS="0", VLLM_LOGGING_LEVEL="WARNING", TRITON_INTERPRET="0")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent / "image" / "layer30" / "usr" / "local" / "lib" / "python3.14" / "dist-packages"
sys.path.insert(0, str(ROOT))
FAKE = ("fcntl", "resource", "uvloop", "triton", "flashinfer", "nixl", "grp", "pwd", "termios", "ray", "vllm._C", "vllm.vllm_flash_attn", "vllm._flashmla_C", "vllm._C_stable_libtorch", "vllm._version", "b12x", "cutlass", "nvtx", "torchcodec", "humming", "deep_gemm", "ep_kernels", "xgrammar", "outlines_core", "llguidance", "mistral_common",
        "model_hosting_container_standards", "opentelemetry", "gguf", "PyNvVideoCodec", "tilelang", "tvm_ffi", "quack", "pyarrow", "setproctitle", "watchfiles", "depyf", "cbor2", "cudnn", "anthropic", "mcp", "openai_harmony", "prometheus_fastapi_instrumentator", "fastsafetensors", "soundfile", "librosa", "av")
used = set()


class Names(type):  # stand-in classes also answer to CONSTANT names, e.g. ReasoningEffort.HIGH
    def __getattr__(cls, n):
        if n.startswith("_"):
            raise AttributeError(n)
        return n if n.isupper() else MagicMock(name=n)


class Fake(types.ModuleType):
    __path__ = []

    def __getattr__(self, n):
        if n.startswith("__") and n != "__version__":
            raise AttributeError(n)
        v = "0.0" if n == "__version__" else Names(n, (), {"__class_getitem__": classmethod(lambda c, i: c), "__init__": lambda s, *a, **k: None, "__get_pydantic_core_schema__": classmethod(lambda c, s, h: __import__("pydantic_core").core_schema.any_schema())}) if n[0].isupper() else MagicMock(name=f"{self.__name__}.{n}")
        setattr(self, n, v)
        return v


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if any(name == f or name.startswith(f + ".") for f in FAKE):
            used.add(name.split(".")[0] if not name.startswith("vllm") else name)
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return Fake(spec.name)

    def exec_module(self, m):
        pass


import torch  # noqa: E402  before the stand-ins, so that torch itself never sees one

import torch._dynamo, torch._inductor.compile_fx, torch._inductor.codegen.triton  # noqa: E401,E402
import torch.utils.flop_counter as _f  # noqa: E402

_f.register_flop_formula = lambda *a, **k: (lambda fn: fn)  # statistics only
import concurrent.futures.thread  # noqa: E402,F401

os.register_at_fork = getattr(os, "register_at_fork", lambda **k: None)
sys.meta_path.insert(0, Finder())
torch.ops._C = MagicMock(name="torch.ops._C")  # the compiled kernels: present in the image (layer30_names.txt), not here
torch.ops._C.cutlass_scaled_mm_supports_block_fp8.return_value = True
torch.library.register_fake = lambda *a, **k: (lambda fn: fn)  # shape rules of the compiled kernels
_warm = Fake("vllm.model_executor.warmup.jit_warmup_triton_helper")  # wraps Triton kernels for warm-up; nothing to warm up here


def _identity(*a, **k):
    return a[0] if len(a) == 1 and callable(a[0]) and not k else (lambda fn: fn)


_src = (ROOT / "vllm" / "model_executor" / "warmup" / "jit_warmup_triton_helper.py").read_text(encoding="utf-8")
import re as _re  # noqa: E402

for _n in _re.findall(r"^(?:def|class) (\w+)", _src, _re.M):
    setattr(_warm, _n, _identity if _n[0].islower() else type(_n, (), {"__class_getitem__": classmethod(lambda c, i: c), "__init__": lambda s, *a, **k: None}))
sys.modules[_warm.__name__] = _warm
