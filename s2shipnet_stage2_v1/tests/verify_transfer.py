"""Verify actual GPU transfer and dense feature extraction before Stage 2 training."""
import argparse
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import time
import traceback
import uuid

import torch
from s2shipnet_stage1_architecture_v2.models.s2shipnet_stage1 import S2ShipNetStage1
from s2shipnet_stage1_architecture_v2.scripts.common import runtime_info
from s2shipnet_stage1_architecture_v2.scripts.data import read_pool, load_array
from ..models.encoder import TransferredSAME
from ..scripts.provenance import audit_run, require

PACKAGE = Path(__file__).resolve().parents[1]


def package_hash():
    h = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        h.update(path.relative_to(PACKAGE).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def write_report(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def group_gradient_norm(named_parameters, prefix):
    parameters = [(n, p) for n, p in named_parameters if n == prefix or n.startswith(prefix + ".")]
    require(parameters, f"No parameters in {prefix}.")
    values = []
    for n, p in parameters:
        require(p.grad is not None and torch.isfinite(p.grad).all().item(),
                f"Missing/nonfinite gradient: {n}")
        values.append(p.grad.detach().float().square().sum().item())
    norm = math.sqrt(sum(values))
    require(math.isfinite(norm) and norm > 0, f"Invalid gradient norm: {prefix}.")
    return norm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--stage1-run", type=Path, required=True)
    p.add_argument("--encoder-sha256", required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    args = p.parse_args()
    root = args.project_root.resolve()
    source = (root / args.stage1_run).resolve()
    run = root / "results/stage2_v1/transfer_verification" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    print("Stage 2 transfer verification:", run, flush=True)
    try:
        require(torch.cuda.is_available(), "Activate the verified WSL CUDA environment.")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        provenance = audit_run(root, source, args.encoder_sha256, args.checkpoint_sha256)
        export = torch.load(source / "encoder_final.pt", map_location="cpu", weights_only=True)
        # Full optimizer/RNG checkpoint uses pickle; only the user's known, digest-verified
        # local run is accepted. Never use this path with untrusted checkpoints.
        checkpoint = torch.load(source / "checkpoints/epoch_300.pt",
                                map_location="cpu", weights_only=False)
        require(export["config"] == provenance["config_model"] and
                checkpoint["config"]["model"] == provenance["config_model"],
                "Model configuration mismatch.")
        require(checkpoint["epoch"] == 300 and checkpoint["kind"] == "full" and
                export["fingerprints"] == checkpoint["fingerprints"] == provenance["fingerprints"],
                "Checkpoint provenance mismatch.")
        expected = {k: v for k, v in checkpoint["model"].items()
                    if k.startswith(("patch_embed.", "same.")) or k == "position"}
        require(set(expected) == set(export["encoder"]) and all(
            torch.equal(v, export["encoder"][k]) for k, v in expected.items()),
            "Export differs from epoch 300.")
        encoder = TransferredSAME.from_export(export)
        require(encoder.cfg.image_size == 1024 and encoder.grid_size == 64 and
                encoder.cfg.embed_dim == 192, "Unexpected Stage 1 dimensions.")
        tensor_count = len(encoder.state_dict())
        param_count = sum(p.numel() for p in encoder.parameters())
        require(tensor_count == 51 and param_count == 1880832,
                "Unexpected transferred tensor or parameter count.")
        reference = S2ShipNetStage1(encoder.cfg)
        reference.load_state_dict(checkpoint["model"], strict=True)
        encoder = encoder.cuda().eval()
        reference = reference.cuda().eval()
        del checkpoint, expected, export
        print("Exact pretrained weight transfer: PASSED", flush=True)
        print("Rechecking all 1,604 training image hashes and source paths...", flush=True)
        records = read_pool(root, verify_hashes=True)
        results = []
        for group in ("real", "synthetic"):
            record = next(r for r in records if r["source_type"] == group)
            x = torch.from_numpy(load_array(record, 1024)).unsqueeze(0).cuda()
            with torch.no_grad():
                ref_tokens, ref_sel = reference.encode(x)
                actual_tokens, actual_sel = encoder.masked_reference(x)
                require(torch.equal(ref_sel["visible_indices"], actual_sel["visible_indices"]),
                        "Masked token selection mismatch.")
                maximum_error = (ref_tokens - actual_tokens).abs().max().item()
                require(torch.allclose(ref_tokens, actual_tokens, rtol=1e-5, atol=1e-6),
                        "Transferred encoder does not reproduce Stage 1 masked features.")
            del ref_tokens, actual_tokens, ref_sel, actual_sel
            encoder.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            dense = encoder(x)
            require(tuple(dense.shape) == (1, 192, 64, 64) and
                    torch.isfinite(dense).all().item(), "Invalid dense features.")
            require(dense.detach().float().std().item() > 0, "Constant dense output.")
            # Diagnostic only: verifies gradients can flow for later fine-tuning.
            # No optimizer, no update, no training labels.
            probe = dense.float().square().mean()
            probe.backward()
            norms = {k: group_gradient_norm(list(encoder.named_parameters()), k)
                     for k in ("patch_embed", "position", "same")}
            torch.cuda.synchronize()
            result = {"source_type": group, "record_id": record["record_id"],
                      "masked_parity_max_abs_error": maximum_error,
                      "dense_shape": list(dense.shape),
                      "dense_feature_std": dense.detach().float().std().item(),
                      "gradient_norms": norms,
                      "peak_cuda_mib": torch.cuda.max_memory_allocated()/2**20,
                      "seconds": time.perf_counter()-start}
            results.append(result)
            print(json.dumps(result, indent=2), flush=True)
            del x, dense, probe
            encoder.zero_grad(set_to_none=True)
        # Backward only; confirm no parameter was changed by the diagnostic.
        ref_state = reference.state_dict()
        require(all(torch.equal(v, ref_state[k]) for k, v in encoder.state_dict().items()),
                "Encoder parameter changed during diagnostic.")
        report = {"status": "PASSED", "stage": "Stage 2 encoder transfer (only)",
                  "pretrained_tensors": tensor_count, "pretrained_parameters": param_count,
                  "training_images_hash_verified": len(records), "labels_opened": False,
                  "optimizer_updates": 0, "stage2_model_training_performed": False,
                  "dense_token_count": 4096, "source_run": str(source),
                  "provenance": provenance, "runtime": runtime_info(),
                  "stage2_source_sha256": package_hash(), "results": results}
        write_report(run / "transfer_report.json", report)
        print("ALL STAGE 2 ENCODER TRANSFER CHECKS PASSED", flush=True)
        print("Report:", run / "transfer_report.json", flush=True)
    except BaseException as exc:
        write_report(run / "transfer_failure.json", {"status": "FAILED",
                     "error": repr(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
