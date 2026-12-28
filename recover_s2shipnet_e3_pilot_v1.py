#!/usr/bin/env python3
"""Recover E3's missing post-training report without retraining or changing saved weights."""
import json
import math
from pathlib import Path
import shutil
import traceback

import run_s2shipnet_e3_training_v1 as e3

PILOT = e3.OUT / "pilot/20261226T070919456135Z_d8ee8600"


def main():
    import torch
    import ultralytics
    from s2shipnet_stage2_e1_v1.scripts.common import verify_inputs
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    from s2shipnet_stage2_e2_v1.scripts.run_e2 import PROTOCOL_KEYS, differences, source_hash, yaml_read

    root = Path.cwd().resolve()
    pilot = root / PILOT
    require, sha, js, save = e3.require, e3.sha, e3.js, e3.save
    require(pilot.is_dir(), "Run from the S2-ShipNet-Code project root")
    require(not (pilot / "completion.json").exists(),
            "Completion already exists; do not overwrite it. Inspect it first.")
    recovery = pilot / "recovery" / e3.stamp()
    recovery.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__).resolve(), recovery / "recovery_source.py")
    print("E3 PILOT RECOVERY:", recovery, flush=True)
    try:
        require(torch.__version__ == "2.7.1+cu128" and ultralytics.__version__ == "8.4.257",
                "Verified environment changed")
        source_sha = sha(Path(e3.__file__).resolve())
        require(sha(pilot / "training_source.py") == source_sha, "Original E3 runner changed")
        require(sha(root / e3.E2_PACKAGE / "models/e2.py") == e3.ARCH_SHA,
                "E2 architecture changed")
        e2_sha = source_hash()
        for ref in (e3.E2_PILOT, e3.E2_FULL):
            previous = js(root / ref / "completion.json")
            require(previous["status"] == "PASSED" and previous["source_sha256"] == e2_sha,
                    "E2 source or verification changed")
        _, provenance = verify_inputs(root)
        require(provenance == js(pilot / "base_provenance.json") and
                provenance["initial_yolo_sha256"] == e3.INITIAL_SHA and
                sha(pilot / "initial_weights.pt") == e3.INITIAL_SHA,
                "Original initialization or dataset provenance changed")
        _, _ = e3.approved_inputs(root, provenance)
        quality_sha = sha(root / e3.EVALUATION / "evaluation_report.json")
        link = js(pilot / "sgplg_link.json")
        require(link["quality_report_sha256"] == quality_sha and
                link["approved_manifest_sha256"] == e3.APPROVED_SHA,
                "Pilot SGPLG input does not match verified release")
        require(sha(pilot / "approved_pseudo_manifest.csv") == e3.APPROVED_SHA and
                sha(pilot / "sgplg_evaluation_report.json") == quality_sha,
                "Pilot pseudo-label records changed")
        print("PASS: exact original and pseudo-label provenance", flush=True)

        manifest = pilot / "dataset_manifest.csv"
        dataset_sha = sha(manifest)
        audit = js(pilot / "dataset_audit.json")
        require(audit["status"] == "PASSED" and audit["dataset_manifest_sha256"] == dataset_sha
                and audit["counts"] == e3.COUNTS, "Pilot dataset manifest changed")
        e3.audit_dataset(root, pilot / "dataset", e3.read_csv(manifest))
        opt = js(pilot / "optimizer_verification.json")
        require(opt["status"] == "PASSED" and opt["same_encoder_exact"] is True
                and opt["initial_yolo_matched_tensors"] == 685
                and opt["total_parameters_unfused"] == 4918204
                and opt["loaded_train_images"] == 1794
                and opt["loaded_pseudo_images"] == 190
                and opt["loaded_pseudo_boxes"] == 2195
                and len(opt["initial_ssa_mix"]) == 3
                and all(abs(v - 0.02) < 1e-5 for v in opt["initial_ssa_mix"]),
                "Pilot optimizer or initialization verification failed")
        print("PASS: dataset integrity and initial optimizer verification", flush=True)

        training = pilot / "training"
        ref = root / e3.E2_PILOT
        config = js(pilot / "requested_config.json")
        require(config == js(ref / "requested_config.json") and config["epochs"] == 5,
                "Pilot configuration differs from E2")
        expected = yaml_read(ref / "training/args.yaml")
        actual = yaml_read(training / "args.yaml")
        diff = differences(expected, actual, PROTOCOL_KEYS)
        require(not diff, f"Resolved E3 training protocol differs from E2: {diff}")
        require(Path(actual["data"]).resolve() == (pilot / "data.yaml").resolve(),
                "Pilot training used unexpected data YAML")
        data = yaml_read(pilot / "data.yaml")
        require(Path(data["path"]).resolve() == (pilot / "dataset").resolve() and
                data["train"] == "train/images" and data["val"] == "val/images",
                "Pilot training or validation path mismatch")
        protocol = {"status": "PASSED", "differences": diff,
                    "planned_difference": "E3 adds 190 SGPLG photometric training views; E2 architecture and other training settings unchanged"}
        existing_protocol = pilot / "protocol_comparison.json"
        if existing_protocol.exists():
            require(js(existing_protocol) == protocol, "Saved protocol check disagrees")
        else:
            save(existing_protocol, protocol)
        print("PASS: resolved training protocol", flush=True)

        metrics = e3.read_csv(training / "results.csv")
        require(len(metrics) == 5 and [int(float(r["epoch"])) for r in metrics] == list(range(1,6)),
                "Exactly five completed metric rows are required")
        for row in metrics:
            for key in ("metrics/mAP50(B)", "metrics/mAP50-95(B)",
                        "metrics/precision(B)", "metrics/recall(B)"):
                v = float(row[key])
                require(math.isfinite(v) and 0 <= v <= 1, f"Invalid metric {key}")
        folder = training / "weights"
        require({p.name for p in folder.glob("epoch*.pt")} == {f"epoch{i}.pt" for i in range(5)},
                "Five periodic checkpoint files are required")
        require((folder / "last.pt").is_file() and (folder / "best.pt").is_file(),
                "Missing last.pt or best.pt")
        best = max(metrics, key=lambda r: float(r["metrics/mAP50(B)"]))
        epoch = int(float(best["epoch"]))
        # Verify each periodic file, rather than relying on the printed log.
        selected_model = None
        for i in range(5):
            ckpt = torch.load(folder / f"epoch{i}.pt", map_location="cpu", weights_only=False)
            model = ckpt.get("ema")
            if model is None:
                model = ckpt.get("model")
            require(ckpt["epoch"] == i and type(model) is E2DetectionModel and hasattr(model, "ssa_blocks"),
                    f"Invalid checkpoint: epoch{i}.pt")
            if i == epoch - 1:
                selected_model = model
            del ckpt, model
        require(selected_model is not None, "Selected model missing")
        print("PASS: five completed epochs and checkpoint metadata", flush=True)

        selected = folder / f"epoch{epoch-1}.pt"
        chosen = pilot / "selected_map50" / e3.stamp()
        chosen.mkdir(parents=True, exist_ok=False)
        target = chosen / f"best_map50_epoch{epoch:03d}.pt"
        digest = sha(selected)
        e3.copy_verified(selected, target, digest)
        p, r = float(best["metrics/precision(B)"]), float(best["metrics/recall(B)"])
        selection = {"model": "E3_YOLOv12n_SAME_SSA_SGPLG", "training_epochs": 5,
                     "selection_metric": "validation mAP50", "selected_epoch": epoch,
                     "precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0,
                     "map50": float(best["metrics/mAP50(B)"]),
                     "map50_95": float(best["metrics/mAP50-95(B)"]),
                     "selected_ssa_mix": [b.mix_logit.float().sigmoid().item() for b in selected_model.ssa_blocks],
                     "manual_train_images": 1604, "pseudo_train_images": 190, "pseudo_train_boxes": 2195,
                     "sha256": digest, "checkpoint": str(target), "test_evaluated": False,
                     "recovered_after_training": True}
        save(chosen / "selection_report.json", selection)
        save(recovery / "recovery_report.json", {"status": "PASSED", "retrained": False,
             "original_checkpoints_unchanged": True, "selected_epoch": epoch, "source_sha256": source_sha,
             "dataset_manifest_sha256": dataset_sha, "quality_report_sha256": quality_sha,
             "preserved_prior_failure_report": (pilot / "training_failure.json").exists(),
             "selection_report": str(chosen / "selection_report.json")})
        # Write the missing report only after all checks above passed.
        save(pilot / "completion.json", {"status": "PASSED", "mode": "pilot", "epochs": 5,
             "source_sha256": source_sha, "e2_source_sha256": e2_sha, "quality_report_sha256": quality_sha,
             "approved_manifest_sha256": e3.APPROVED_SHA, "dataset_manifest_sha256": dataset_sha,
             "selected_epoch": epoch, "best_validation_map50": selection["map50"],
             "best_epoch_row": best, "periodic_checkpoints": 5,
             "selection_report": str(chosen / "selection_report.json"), "test_evaluated": False,
             "recovered_after_training": True, "recovery_report": str(recovery / "recovery_report.json")})
        print("E3 PILOT RECOVERY PASSED", flush=True)
        print(json.dumps(selection, indent=2), flush=True)
        print(f"Next: python run_s2shipnet_e3_training_v1.py full --pilot-run {PILOT}", flush=True)
    except BaseException as exc:
        save(recovery / "recovery_failure.json", {"status": "FAILED", "error": repr(exc),
                                                 "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
