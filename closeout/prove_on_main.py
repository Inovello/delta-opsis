"""Runs kt1b/prep_pod2/prove_load.py, unchanged, on another vLLM source tree than the pinned image: does today's main load IteraCompute's Agent-Venus NVFP4 file, and which scale does the kernel get?
  python -B closeout/prove_on_main.py FOLDER published|target_only
FOLDER holds main's `vllm/` package (Python files only) and the image's `vllm-*.dist-info` (vLLM reads its own version to pick a platform). Packages: closeout/proof-requirements.txt, Python 3.14.
CPU only. Two texts are replaced in memory: where the source lies, and the names under which the file's tensors are looked up, because main accepts the published names without our renaming."""
import sys
import types
from pathlib import Path

PREP = Path(__file__).resolve().parents[1] / "kt1b" / "prep_pod2"
folder, mode = Path(sys.argv[1]).resolve(), sys.argv[2]


def changed(name, old, new):
    text = (PREP / name).read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{name} is not the script this wrapper was written for"
    return compile(text.replace(old, new), str(PREP / name), "exec")


cpu = types.ModuleType("vllm_cpu")
cpu.__file__ = str(PREP / "vllm_cpu.py")
sys.modules["vllm_cpu"] = cpu
exec(changed("vllm_cpu.py", 'ROOT = Path(__file__).resolve().parent / "image" / "layer30" / "usr" / "local" / "lib" / "python3.14" / "dist-packages"', f"ROOT = Path({str(folder)!r})"), cpu.__dict__)
sys.argv = ["prove_load.py", mode]
exec(changed("prove_load.py", "for p, c in ok.items():\n", "ck.update({F.RENAME[k]: v for k, v in list(ck.items()) if k in F.RENAME})\nfor p, c in ok.items():\n"), {"__name__": "__main__", "__file__": str(PREP / "prove_load.py")})
