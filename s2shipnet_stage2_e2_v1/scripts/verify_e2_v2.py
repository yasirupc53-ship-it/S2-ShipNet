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
            import copy
            import yaml
            from types import SimpleNamespace
            from s2shipnet_stage2_e1_v1.scripts.trainer import E1Trainer

            run = args.checkpoint.parent
            data = yaml.safe_load((run / "data.yaml").read_text())
            settings = yaml.safe_load(
                (run / "training" / "args.yaml").read_text()
            )

            names = data["names"]
            if isinstance(names, list):
                names = dict(enumerate(names))

            data["names"] = names
            data["nc"] = len(names)
            data.setdefault("channels", 3)

            builder = E1Trainer.__new__(E1Trainer)
            builder.data = data
            builder.args = SimpleNamespace(**settings)

            torch.manual_seed(42)

            model = builder.get_model(
                cfg=copy.deepcopy(model.yaml),
                weights=model,
                verbose=False
            )

            report["initialization"] = (
                "Original YOLO weights + transferred SAME"
            )

        if type(model) is not E1DetectionModel:
            raise TypeError("E1 reconstruction failed")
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
