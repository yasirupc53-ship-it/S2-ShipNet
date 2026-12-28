"""Read-only checks for the frozen Stage 1 scientific run."""
import csv
import json
import math
from pathlib import Path
from s2shipnet_stage1_architecture_v2.scripts.data import MANIFEST, REPORT, sha256
from s2shipnet_stage1_architecture_v2.scripts.common import source_hash


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def audit_epochs(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 300, "Expected 300 epoch records.")
    losses, seconds, steps = [], [], 0
    for epoch, row in enumerate(rows, 1):
        require(int(row["epoch"]) == epoch and int(row["steps"]) == 1604,
                f"Invalid epoch/step count at epoch {epoch}.")
        loss, duration, peak = (float(row[k]) for k in
                                ("mean_masked_mse", "seconds", "peak_cuda_mib"))
        require(all(math.isfinite(v) and v > 0 for v in (loss, duration, peak)),
                f"Invalid epoch metrics at {epoch}.")
        steps += int(row["steps"])
        losses.append(loss)
        seconds.append(duration)
    return {"epochs": len(rows), "optimizer_steps": steps,
            "first_mean_mse": losses[0], "last_mean_mse": losses[-1],
            "minimum_training_mse": min(losses),
            "minimum_training_mse_epoch": losses.index(min(losses)) + 1,
            "training_seconds_sum": sum(seconds)}


def audit_run(root, run, expected_encoder_hash, expected_checkpoint_hash):
    root, run = Path(root).resolve(), Path(run).resolve()
    require(run.parent == (root / "results/stage1_v2/full").resolve(),
            "Use a Stage 1 full scientific run, not a pilot or outside path.")
    completion = read_json(run / "completion.json")
    require(all(completion.get(k) == v for k, v in {
        "status": "PASSED", "kind": "full", "scientific_run": True,
        "last_epoch": 300, "epochs_completed_in_this_run": 300,
    }.items()), "Stage 1 completion status is not valid.")
    encoder, checkpoint = run / "encoder_final.pt", run / "checkpoints/epoch_300.pt"
    for path, digest in [(encoder, expected_encoder_hash),
                         (checkpoint, expected_checkpoint_hash)]:
        require(sha256(path) == digest.lower(), f"SHA-256 mismatch: {path}")
    # The caller supplies the digest from their previously verified, trusted run.
    metadata = read_json(run / "run_metadata.json")
    fingerprints = metadata["fingerprints"]
    require(metadata.get("kind") == "full" and metadata.get("label_usage") is False,
            "Unexpected training protocol.")
    actual = {
        "config_sha256": sha256(run / "config.json"),
        "source_sha256": source_hash(),
        "manifest_sha256": sha256(root / MANIFEST),
        "pool_report_sha256": sha256(root / REPORT),
    }
    require(fingerprints == actual, "Stage 1 code/config/data fingerprint changed.")
    require(sha256(run / "source_manifest.csv") == actual["manifest_sha256"],
            "Stage 1 manifest snapshot mismatch.")
    require(sha256(run / "source_pool_report.json") == actual["pool_report_sha256"],
            "Stage 1 data report snapshot mismatch.")
    verification = read_json(run / "verification_report.json")
    require(verification.get("status") == "PASSED" and
            verification.get("images_audited") == 1604 and
            verification.get("labels_opened") is False and
            all(verification.get(k) == v for k, v in actual.items()),
            "Stage 1 verification report mismatch.")
    epochs = audit_epochs(run / "epochs.csv")
    require(math.isclose(epochs["last_mean_mse"], completion["last_epoch_mean_mse"],
                         rel_tol=1e-12), "Completion/epoch loss mismatch.")
    return {"fingerprints": actual, "epochs": epochs,
            "encoder_sha256": expected_encoder_hash.lower(),
            "checkpoint_sha256": expected_checkpoint_hash.lower(),
            "encoder_path": str(encoder), "checkpoint_path": str(checkpoint),
            "config_model": read_json(run / "config.json")["model"]}
