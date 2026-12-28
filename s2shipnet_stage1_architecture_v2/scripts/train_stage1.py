"""Stage 1 training: fixed training-only protocol, immutable run directories."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..models.s2shipnet_stage1 import S2ShipNetStage1
from .common import DEFAULT_CONFIG, PACKAGE, read_config, source_hash, run_dir, runtime_info, save_runtime, write_json
from .data import MANIFEST, REPORT, Stage1Dataset, read_pool, sha256


def atomic_save(obj, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    tmp = destination.with_suffix(".tmp")
    if tmp.exists():
        raise FileExistsError(tmp)
    torch.save(obj, tmp)
    tmp.rename(destination)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--pilot-steps", type=int, default=0,
                        help="Short, non-experimental smoke test; never used for final training.")
    parser.add_argument("--resume", type=Path,
                        help="Trusted full-run epoch checkpoint; creates a NEW run directory.")
    args = parser.parse_args()
    if args.pilot_steps < 0 or (args.pilot_steps and args.resume):
        parser.error("Pilot steps must be nonnegative; pilot cannot be resumed.")
    root = args.project_root.resolve()
    cfg_doc, cfg = read_config(args.config)
    t = cfg_doc["training"]
    if cfg.image_size != 1024 or not torch.cuda.is_available():
        raise RuntimeError("Use CUDA and 1024px paper input.")
    fingerprints = {"config_sha256": sha256(args.config), "source_sha256": source_hash(),
                    "manifest_sha256": sha256(root / MANIFEST),
                    "pool_report_sha256": sha256(root / REPORT)}
    verified = json.loads(args.verification.read_text(encoding="utf-8"))
    if (verified.get("status") != "PASSED" or verified.get("images_audited") != 1604
            or any(verified.get(k) != v for k, v in fingerprints.items())):
        raise RuntimeError("Verification is missing, failed, or no longer matches the code/data/config.")
    runtime = runtime_info()
    if runtime != verified["runtime"]:
        raise RuntimeError("Runtime changed since verification; re-run verification.")
    kind = "pilot" if args.pilot_steps else "full"
    run = run_dir(root, kind)
    print("Run directory:", run, flush=True)
    try:
        shutil.copy2(args.config, run / "config.json")
        shutil.copy2(root / MANIFEST, run / "source_manifest.csv")
        shutil.copy2(root / REPORT, run / "source_pool_report.json")
        shutil.copy2(args.verification, run / "verification_report.json")
        shutil.copytree(PACKAGE, run / "source_snapshot", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        save_runtime(run)
        write_json(run / "run_metadata.json", {"kind": kind, "runtime": runtime,
            "fingerprints": fingerprints, "resume": str(args.resume) if args.resume else None,
            "pilot_steps": args.pilot_steps, "label_usage": False,
            "protocol": "train-only; no validation or test data loaded for learning",
            "precision": "float32", "tf32": False, "seed": t["seed"]})
        print("Rechecking image hashes...", flush=True)
        records = read_pool(root, verify_hashes=True)
        dataset = Stage1Dataset(records, cfg.image_size)
        if args.pilot_steps > len(dataset):
            raise ValueError("Pilot steps exceed number of images.")
        seed = t["seed"]
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        # Fixed seeded permutations, but custom CUDA kernels may not be bitwise deterministic.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")
        model = S2ShipNetStage1(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=t["learning_rate"],
                               weight_decay=t["weight_decay"])
        start = 1
        if args.resume:
            # Only load one's own trusted checkpoint: pickle-based optimizer/RNG state.
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
            if checkpoint["kind"] != "full" or checkpoint["fingerprints"] != fingerprints:
                raise RuntimeError("Cannot resume from mismatched or pilot checkpoint.")
            model.load_state_dict(checkpoint["model"])
            opt.load_state_dict(checkpoint["optimizer"])
            restore_rng(checkpoint["rng"])
            start = int(checkpoint["epoch"]) + 1
            if start > t["epochs"]:
                raise RuntimeError("Checkpoint already completed full training.")
        end = 1 if args.pilot_steps else t["epochs"]
        (run / "checkpoints").mkdir()
        epoch_rows = []
        with (run / "steps.csv").open("x", newline="") as sf, (run / "epochs.csv").open("x", newline="") as ef:
            sw = csv.writer(sf); ew = csv.writer(ef)
            sw.writerow(["epoch", "step", "record_id", "loss"])
            ew.writerow(["epoch", "steps", "mean_masked_mse", "seconds", "peak_cuda_mib"])
            for epoch in range(start, end + 1):
                model.train()
                generator = torch.Generator().manual_seed(seed + epoch)
                loader = DataLoader(dataset, batch_size=t["batch_size"], shuffle=True,
                                    generator=generator, num_workers=t["num_workers"],
                                    pin_memory=True)
                total = 0.0
                steps = 0
                torch.cuda.reset_peak_memory_stats()
                begin = time.perf_counter()
                for step, (x, rid) in enumerate(loader, 1):
                    x = x.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    out = model(x)
                    loss = out["loss"]
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {step}.")
                    loss.backward()
                    for name, param in model.named_parameters():
                        if param.grad is None or not torch.isfinite(param.grad).all():
                            raise RuntimeError(f"Invalid gradient for {name} at {epoch}/{step}.")
                    opt.step()
                    val = loss.detach().item()
                    total += val; steps += 1
                    sw.writerow([epoch, step, rid[0], f"{val:.10g}"])
                    sf.flush()
                    if step == 1 or step % 50 == 0 or (args.pilot_steps and step == args.pilot_steps):
                        print(f"epoch {epoch}/{end} step {step}/{len(loader)} loss {val:.6f}", flush=True)
                    if args.pilot_steps and step >= args.pilot_steps:
                        break
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                summary = [epoch, steps, total / steps, elapsed,
                           torch.cuda.max_memory_allocated() / 2**20]
                ew.writerow(summary); ef.flush()
                epoch_rows.append(summary)
                atomic_save({"kind": kind, "epoch": epoch,
                             "fingerprints": fingerprints, "config": cfg_doc,
                             "model": model.state_dict(), "optimizer": opt.state_dict(),
                             "rng": rng_state()},
                            run / "checkpoints" / f"epoch_{epoch:03d}.pt")
                print(f"Epoch {epoch}: MSE={total/steps:.6f}, seconds={elapsed:.1f}", flush=True)
        # Encoder-only artifact for later supervised Stage 2 implementation.
        encoder = {key: value.detach().cpu() for key, value in model.state_dict().items()
                   if key.startswith(("patch_embed.", "same.")) or key == "position"}
        atomic_save({"kind": kind, "epoch": end, "config": asdict(cfg),
                     "fingerprints": fingerprints, "encoder": encoder},
                    run / "encoder_final.pt")
        write_json(run / "completion.json", {"status": "PASSED", "kind": kind,
            "epochs_completed_in_this_run": len(epoch_rows), "last_epoch": end,
            "last_epoch_mean_mse": epoch_rows[-1][2],
            "scientific_run": kind == "full", "model_parameters": sum(p.numel() for p in model.parameters())})
        print("TRAINING COMPLETE:", run, flush=True)
    except BaseException as exc:
        write_json(run / "failure.json", {"status": "FAILED", "error": repr(exc),
                                          "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
