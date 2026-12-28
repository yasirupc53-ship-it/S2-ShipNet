import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import subprocess
import uuid

from .data import sha256

PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE / "configs/stage1.json"


def read_config(path):
    from ..models.s2shipnet_stage1 import Stage1Config
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = Stage1Config(**obj["model"])
    cfg.validate()
    t = obj["training"]
    if t["batch_size"] != 1 or t["epochs"] != 300 or t["learning_rate"] != 1e-4 or t["weight_decay"] != 1e-4:
        raise ValueError("Training settings differ from the locked Stage 1 protocol.")
    if t["num_workers"] < 0:
        raise ValueError("Invalid worker count.")
    return obj, cfg


def source_hash():
    h = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        h.update(path.relative_to(PACKAGE).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def run_dir(root, kind):
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    path = Path(root).resolve() / "results/stage1_v2" / kind / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def runtime_info():
    import torch, mamba_ssm, causal_conv1d, triton, platform
    import importlib.metadata as md
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "mamba_ssm": md.version("mamba-ssm"), "causal_conv1d": md.version("causal-conv1d"),
            "triton": md.version("triton")}


def save_runtime(path):
    import sys
    with (path / "pip_freeze.txt").open("x", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    for cmd, name in [(["nvidia-smi"], "nvidia_smi.txt"), (["nvcc", "--version"], "nvcc.txt")]:
        with (path / name).open("x", encoding="utf-8") as f:
            try:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
            except FileNotFoundError:
                f.write("Command unavailable in current PATH.\n")
