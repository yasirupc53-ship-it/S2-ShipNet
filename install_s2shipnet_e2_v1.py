#!/usr/bin/env python3
"""Create the isolated S2-ShipNet E2 architecture and verification package.
Run from the S2-ShipNet-Code project root. No existing experiment is changed.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import shutil
import tempfile

MODEL = r'''
"""E2: E1 + Ship-Aware Scattering Attention at the three detection scales."""
import inspect
import math
import torch
from torch import nn
from ultralytics.nn.tasks import BaseModel
from s2shipnet_stage2_e1_v1.models.e1 import E1DetectionModel


class ConvBNAct(nn.Sequential):
    def __init__(self, channels, k, dilation=1):
        layers = []
        if k > 1:
            layers.append(nn.Conv2d(channels, channels, k, padding=dilation * (k // 2),
                                    dilation=dilation, groups=channels, bias=False))
        layers.extend([nn.Conv2d(channels, channels, 1, bias=False),
                       nn.BatchNorm2d(channels), nn.SiLU()])
        super().__init__(*layers)


class ShipAwareScatteringAttention(nn.Module):
    """Additive scattering branches, dilated context, spatial sigmoid gate."""
    def __init__(self, channels):
        super().__init__()
        self.scattering = nn.ModuleList([ConvBNAct(channels, k) for k in (1, 3, 5)])
        self.context = ConvBNAct(channels, 3, dilation=2)
        self.saliency = nn.Conv2d(channels, 1, 1, bias=True)

    def forward(self, x):
        a, b, c = (branch(x) for branch in self.scattering)
        fs = a + b + c
        fc = self.context(fs)
        attention = self.saliency(fc).sigmoid()
        return attention * fc


class ResidualSSA(nn.Module):
    """Learnable, bounded residual mixing; starts near the E1 identity path."""
    def __init__(self, channels, initial_mix=0.02):
        super().__init__()
        if not 0 < initial_mix < 1:
            raise ValueError("initial_mix must be in (0, 1)")
        self.ssa = ShipAwareScatteringAttention(channels)
        self.mix_logit = nn.Parameter(torch.tensor(math.log(initial_mix / (1-initial_mix)),
                                                  dtype=torch.float32))

    def forward(self, x):
        y = self.ssa(x)
        mix = self.mix_logit.sigmoid().to(dtype=x.dtype)
        return x + mix * (y.to(dtype=x.dtype) - x)


class E2DetectionModel(E1DetectionModel):
    """Retain all E1 weights and execution; process post-SAME P3/P4/P5 inputs."""
    def install_ssa(self, initial_mix=0.02):
        if getattr(self, "ssa_blocks", None) is not None:
            raise RuntimeError("SSA is already installed")
        if getattr(self, "same_encoder", None) is None:
            raise RuntimeError("Install SAME first")
        ids = tuple(self.same_layer_indices)
        channels = tuple(self.same_layer_channels)
        strides = tuple(int(s) for s in self.stride.detach().cpu().tolist())
        if (ids != tuple(self.model[-1].f) or len(channels) != 3 or
                strides != (8, 16, 32)):
            raise RuntimeError(f"Unexpected detection inputs: {ids}, {channels}, {strides}")
        p = next(self.model.parameters())
        self.ssa_blocks = nn.ModuleList([ResidualSSA(c, initial_mix) for c in channels])
        self.ssa_blocks.to(device=p.device, dtype=p.dtype)
        self.ssa_enabled = True

    def _predict_once(self, x, *args, **kwargs):
        if (getattr(self, "ssa_blocks", None) is None or
                not getattr(self, "ssa_enabled", True)):
            return super()._predict_once(x, *args, **kwargs)
        head = self.model[-1]
        bound = inspect.signature(BaseModel._predict_once).bind(self, x, *args, **kwargs)
        previous_executor = bound.arguments.get("run_layer")

        def execute(layer, inputs):
            if layer is head:
                if not isinstance(inputs, (tuple, list)) or len(inputs) != 3:
                    raise RuntimeError("SSA expected three post-SAME detection features")
                for v, c in zip(inputs, self.same_layer_channels):
                    if v.ndim != 4 or v.shape[1] != c:
                        raise RuntimeError(f"Unexpected SSA feature shape: {tuple(v.shape)}")
                inputs = [block(v) for block, v in zip(self.ssa_blocks, inputs)]
            return previous_executor(layer, inputs) if previous_executor is not None else layer(inputs)

        bound.arguments["run_layer"] = execute
        return E1DetectionModel._predict_once(*bound.args, **bound.kwargs)
'''

VERIFY = r'''
"""Read-only verification against the original, untrained E1 initialization."""
import argparse
import hashlib
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from s2shipnet_stage2_e1_v1.models.e1 import E1DetectionModel
from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel

DEFAULT_CHECKPOINT = Path("results/stage2_e1_v1/full/20261225T234312124632Z_84800c95/initial_weights.pt")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensors(value, prefix="output"):
    if isinstance(value, torch.Tensor):
        yield prefix, value.detach().cpu().clone()
    elif isinstance(value, dict):
        for key, v in value.items():
            yield from tensors(v, f"{prefix}.{key}")
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            yield from tensors(v, f"{prefix}.{i}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("results/stage2_e2_v1/verification") / stamp
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "RUNNING", "initial_checkpoint": str(args.checkpoint),
              "input": "deterministic random 1024px smoke-test image",
              "detector_training_performed": False, "validation_test_images_used": False}
    print("E2 VERIFICATION RUN:", out, flush=True)
    t = time.perf_counter()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for the transferred SAME encoder")
        device = torch.device(args.device)
        if device.type != "cuda":
            raise ValueError("E2 verification requires CUDA")
        report["initial_checkpoint_sha256"] = sha256_file(args.checkpoint)
        report["gpu"] = torch.cuda.get_device_name(device)
        report["torch"] = torch.__version__
        # Trusted local file created by this project's E1 training workflow.
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = ckpt.get("ema")
        if model is None:
            model = ckpt["model"]
        if type(model) is not E1DetectionModel:
            raise TypeError(f"Expected E1DetectionModel, got {type(model)}")
        model = model.to(device).float().eval()
        if getattr(model, "same_encoder", None) is None or not model.same_branch_enabled:
            raise RuntimeError("E1 checkpoint has no active SAME branch")
        torch.manual_seed(42)
        x = torch.rand((1, 3, 1024, 1024), device=device)
        shared = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        report["e1_parameters"] = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            reference = dict(tensors(model(x)))
        if not reference or not all(v.isfinite().all().item() for v in reference.values()):
            raise RuntimeError("Invalid E1 reference output")
        # Promote only this in-memory copy. E1 checkpoint and source stay untouched.
        model.__class__ = E2DetectionModel
        model.install_ssa(initial_mix=0.02)
        model.eval()
        after = model.state_dict()
        missing = [k for k in shared if k not in after or not torch.equal(shared[k], after[k].detach().cpu())]
        if missing:
            raise RuntimeError(f"Shared E1 tensors changed: {missing[:10]}")
        report["shared_e1_tensors_exact"] = len(shared)
        report["e2_parameters"] = sum(p.numel() for p in model.parameters())
        report["ssa_parameters"] = sum(p.numel() for p in model.ssa_blocks.parameters())
        report["head_strides"] = [8, 16, 32]
        report["head_channels"] = list(model.same_layer_channels)
        initial = [block.mix_logit.detach().clone() for block in model.ssa_blocks]
        try:
            with torch.no_grad():
                for block in model.ssa_blocks:
                    block.mix_logit.fill_(float("-inf"))  # sigmoid(-inf) = 0
                zero = dict(tensors(model(x)))
            if zero.keys() != reference.keys():
                raise RuntimeError("E2 outputs differ structurally from E1")
            errors = {k: (zero[k].float() - reference[k].float()).abs().max().item()
                      for k in reference if reference[k].numel()}
            if not all(torch.equal(zero[k], reference[k]) for k in reference):
                raise RuntimeError(f"Zero-gate parity failed: max difference {max(errors.values(), default=0)}")
            report["zero_gate_parity_max_abs_error"] = max(errors.values(), default=0.0)
        finally:
            with torch.no_grad():
                for block, value in zip(model.ssa_blocks, initial):
                    block.mix_logit.copy_(value)
        report["initial_ssa_mix"] = [b.mix_logit.sigmoid().item() for b in model.ssa_blocks]
        print("Exact shared E1 tensors and zero-gate parity: PASSED", flush=True)
        # Smoke-test gradient flow at real detector inputs. This is not a detection-loss test.
        captured = []
        def capture(_module, inputs):
            captured.extend(inputs[0])
        handle = model.model[-1].register_forward_pre_hook(capture)
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(x)
                if len(captured) != 3:
                    raise RuntimeError("Detection head input hook did not capture three scales")
                proxy_loss = sum(v.float().square().mean() for v in captured)
            proxy_loss.backward()
        finally:
            handle.remove()
        grads = {}
        for i, block in enumerate(model.ssa_blocks):
            params = [p for p in block.parameters() if p.requires_grad]
            present = [p.grad for p in params if p.grad is not None]
            if len(present) != len(params) or not all(g.isfinite().all().item() for g in present):
                raise RuntimeError(f"Missing or nonfinite gradients at SSA level {i}")
            norm = sum(g.detach().float().square().sum().item() for g in present) ** 0.5
            gate_norm = block.mix_logit.grad.detach().float().abs().item()
            if not norm > 0 or not gate_norm > 0:
                raise RuntimeError(f"Zero SSA gradient at level {i}")
            grads[f"P{i+3}"] = {"norm": norm, "gate_abs_gradient": gate_norm,
                                "parameter_tensors_with_grad": len(present),
                                "feature_shape": list(captured[i].shape)}
        report["ssa_gradient_smoke_test"] = grads
        report["proxy_loss"] = float(proxy_loss.detach().cpu())
        report["peak_cuda_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        report["status"] = "PASSED"
        print("SSA AMP feature-level backward: PASSED", flush=True)
    except Exception as exc:
        report["status"] = "FAILED"
        report["error"] = str(exc)
        (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        report["seconds"] = time.perf_counter() - t
        (out / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        print("REPORT:", out / "verification_report.json", flush=True)


if __name__ == "__main__":
    main()
'''

README = '''# S2-ShipNet E2 v1 — SAME + SSA

Adds SSA to each post-SAME detection head feature (P3, P4, P5), preserving E1's original model and execution. Each block uses additive 1×1, 3×3 and 5×5 convolution branches, dilated context (rate 2), and a learned sigmoid spatial attention map. The 3×3/5×5 branches and context convolution use depthwise-separable operators to limit parameter overhead. A learnable sigmoid mixing gate initially blends 2% of the SSA transformation into the original feature. These are explicit implementation choices; the manuscript figure and equations should reflect them if this variant is selected.

## Verification

From the project root and existing E1 virtual environment:

```
python -m s2shipnet_stage2_e2_v1.scripts.verify_e2
```

Verification reads the original E1 initialization (not the trained epoch-28 checkpoint), preserves every shared tensor, checks zero-gate output parity, and tests AMP gradient flow using a deterministic random image and head-input feature objective. It does not train or evaluate the detector, use labels, or access validation/test images. It does not save a modified model or alter existing experiments. Results are written into a timestamped E2 verification directory.

A dedicated E2 trainer must be added after inspecting E1's trainer and training runner. Do not train E2 by passing its architecture into the unmodified E1 trainer, which may rebuild an E1 model and discard SSA.
'''


def main():
    root = Path.cwd()
    e1_file = root / "s2shipnet_stage2_e1_v1/models/e1.py"
    initial = root / "results/stage2_e1_v1/full/20261225T234312124632Z_84800c95/initial_weights.pt"
    if not e1_file.is_file() or not initial.is_file():
        raise SystemExit("Run this installer in the existing S2-ShipNet-Code project root; E1 source or original initialization is missing.")
    dest = root / "s2shipnet_stage2_e2_v1"
    if dest.exists():
        raise SystemExit(f"Refusing to overwrite existing package: {dest}")
    files = {"__init__.py": '"""S2-ShipNet E2 v1."""\n',
             "models/__init__.py": "from .e2 import E2DetectionModel, ShipAwareScatteringAttention, ResidualSSA\n",
             "models/e2.py": MODEL.lstrip(),
             "scripts/__init__.py": "",
             "scripts/verify_e2.py": VERIFY.lstrip(),
             "README.md": README}
    for rel, text in files.items():
        if rel.endswith(".py"):
            compile(text, rel, "exec")
    stage = Path(tempfile.mkdtemp(prefix=".e2_v1_install_", dir=root))
    try:
        for rel, text in files.items():
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        stage.rename(dest)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = root / "reproducibility/installers" / (stamp + "_install_s2shipnet_e2_v1.py")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as out:
        out.write(Path(__file__).read_bytes())
    print("E2 PACKAGE CREATED:", dest)
    print("INSTALLER SNAPSHOT:", archive)
    print("ARCHITECTURE SHA256:", hashlib.sha256((dest / "models/e2.py").read_bytes()).hexdigest())
    print("No E0/E1 files changed. No training performed.")
    print("Next: python -m s2shipnet_stage2_e2_v1.scripts.verify_e2")


if __name__ == "__main__":
    main()
