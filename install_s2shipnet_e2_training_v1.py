#!/usr/bin/env python3
"""Install a dedicated, provenance-checked E2 training runner without overwrites."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib

EXPECTED_ARCH_SHA = "e5c63c91047f143251b5c80ec7b5c9550715f0a3c9525568469d9d60c8eaa853"

TRAINER = r'''
"""Use E1's exact model-building order, then add the SSA blocks."""
from pathlib import Path
import torch
from s2shipnet_stage2_e1_v1.scripts.trainer import E1Trainer
from s2shipnet_stage2_e1_v1.scripts.common import load_encoder_export, require
from s2shipnet_stage2_e1_v1.scripts.run_e1 import assert_encoder_exact
from ..models.e2 import E2DetectionModel


class E2Trainer(E1Trainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        require(weights is not None, "E2 must start from the original E0/E1 YOLO weights")
        model = self.set_model_names_for_load(E2DetectionModel(
            cfg, nc=self.data["nc"], ch=self.data.get("channels", 3), verbose=verbose
        ))
        model.load(weights)
        require(type(model) is E2DetectionModel, "Custom E2 architecture was not created")
        source, target = weights.state_dict(), model.state_dict()
        matched = [k for k in source if k in target and source[k].shape == target[k].shape]
        require(matched and all(torch.equal(source[k].detach().cpu(), target[k].detach().cpu())
                                for k in matched), "Matching YOLO tensors were not exactly transferred")
        export = load_encoder_export(Path.cwd())
        model.install_same(export)
        assert_encoder_exact(model, export)
        model.install_ssa(initial_mix=0.02)
        model.e2_matched_yolo_tensors = len(matched)
        return model
'''

RUNNER = r'''
"""Train E2 with the original E1 protocol. Every run is immutable and isolated."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import traceback
import uuid

from s2shipnet_stage2_e1_v1.scripts.common import (
    PACKAGE as E1_PACKAGE, BASELINE, require, sha, js, save_json,
    verify_inputs, load_encoder_export,
)
from s2shipnet_stage2_e1_v1.scripts.run_e1 import assert_encoder_exact
from ..models.e2 import E2DetectionModel
from .trainer import E2Trainer

E2_PACKAGE = Path(__file__).resolve().parents[1]
E1_FULL = Path("results/stage2_e1_v1/full/20261225T234312124632Z_84800c95")
E1_INITIAL_SHA = "419ff3dca37d69bacc93a50fa0c186a1c6f9fe62fae0f108b0872829689e9ca6"
E2_ARCH_SHA = "e5c63c91047f143251b5c80ec7b5c9550715f0a3c9525568469d9d60c8eaa853"

# Record and compare the resolved training configuration, not just requested epochs.
PROTOCOL_KEYS = (
    "epochs", "patience", "batch", "imgsz", "optimizer", "seed", "deterministic",
    "workers", "device", "amp", "pretrained", "cls_remap", "single_cls", "rect",
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum",
    "warmup_bias_lr", "nbs", "box", "cls", "dfl", "cos_lr", "close_mosaic",
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "perspective", "flipud", "fliplr", "bgr", "mosaic", "mixup", "cutmix",
    "copy_paste", "copy_paste_mode", "auto_augment", "erasing", "cache",
    "multi_scale", "fraction", "freeze", "compile", "resume", "save", "save_period",
    "val", "split", "plots",
)


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def source_hash():
    h = hashlib.sha256()
    for p in sorted(E2_PACKAGE.rglob("*.py")):
        h.update(p.relative_to(E2_PACKAGE).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def yaml_read(path):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def normalize_value(key, value):
    return str(value) if key == "device" else value


def differences(reference, actual, keys):
    return {k: {"expected": reference[k], "actual": actual.get(k)}
            for k in keys if k in reference and
            normalize_value(k, reference[k]) != normalize_value(k, actual.get(k))}


def train(root, mode, verification, pilot_run=None):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from s2shipnet_stage1_architecture_v2.scripts.common import save_runtime

    verified = (root / verification).resolve()
    require(verified.parent == (root / "results/stage2_e2_v1/verification").resolve(),
            "Verification directory must be inside E2 verification")
    report_path = verified / "verification_report.json"
    report = js(report_path)
    require(report["status"] == "PASSED" and report["zero_gate_parity_max_abs_error"] == 0.0,
            "Passed E2 zero-gate verification is required")
    require(report["initial_checkpoint_sha256"] == E1_INITIAL_SHA,
            "Verification used different YOLO initialization")
    require(report["shared_e1_tensors_exact"] == 754 and report["ssa_parameters"] == 367366,
            "Unexpected E2 architecture in verification report")
    require(all(report["ssa_gradient_smoke_test"][s]["norm"] > 0 for s in ("P3", "P4", "P5")),
            "Positive SSA gradients are not verified at all scales")
    require(sha(E2_PACKAGE / "models/e2.py") == E2_ARCH_SHA,
            "E2 architecture changed; re-verification is required")
    current_source_sha = source_hash()

    if mode == "full":
        require(pilot_run is not None, "Pass a completed pilot with --pilot-run")
        pilot = (root / pilot_run).resolve()
        require(pilot.parent == (root / "results/stage2_e2_v1/pilot").resolve(),
                "Pilot must be a separate E2 pilot run")
        completion = js(pilot / "completion.json")
        require(completion["status"] == "PASSED" and completion["epochs"] == 5,
                "E2 five-epoch pilot has not passed")
        require(completion["source_sha256"] == current_source_sha,
                "E2 source changed after pilot; re-run the pilot")
        require(completion["verification_sha256"] == sha(report_path),
                "Pilot used a different verification report")

    run = root / "results/stage2_e2_v1" / mode / (timestamp() + "_" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    print(f"E2 {mode.upper()} RUN:", run, flush=True)
    try:
        require(ultralytics.__version__ == "8.4.257", "Ultralytics version changed from E0/E1")
        require(torch.__version__ == "2.7.1+cu128" and torch.cuda.is_available(),
                "PyTorch/CUDA differs from verified E1 environment")
        save_runtime(run)
        _, provenance = verify_inputs(root)
        save_json(run / "e1_input_provenance.json", provenance)
        require(provenance["initial_yolo_sha256"] == E1_INITIAL_SHA,
                "Original E0/E1 YOLO weights changed")
        source_init = root / E1_FULL / "initial_weights.pt"
        source_data = root / E1_FULL / "data.yaml"
        require(sha(source_init) == E1_INITIAL_SHA, "E1 initialization hash mismatch")
        require(yaml_read(source_data) == yaml_read(root / BASELINE / "baseline_data.yaml"),
                "E1 data configuration differs from verified baseline data")
        shutil.copy2(source_init, run / "initial_weights.pt")
        shutil.copy2(source_data, run / "data.yaml")
        require(sha(run / "initial_weights.pt") == E1_INITIAL_SHA, "Copy integrity failure")
        shutil.copytree(E2_PACKAGE, run / "source_snapshot",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        save_json(run / "verification_link.json", {
            "path": str(verified), "report_sha256": sha(report_path),
            "source_sha256": current_source_sha, "architecture_sha256": E2_ARCH_SHA,
        })
        if mode == "full":
            save_json(run / "pilot_link.json", {"path": str(pilot),
                      "completion_sha256": sha(pilot / "completion.json")})

        reference_full = yaml_read(root / E1_FULL / "training/args.yaml")
        pilot_config = js(E1_PACKAGE / "configs/pilot.json")
        require(pilot_config["epochs"] == 5, "E1 pilot configuration is invalid")
        require(not pilot_config.pop("exist_ok", False), "E1 pilot configuration permits overwriting")
        for k in ("data", "model", "project", "name", "trainer"):
            require(k not in pilot_config, f"Unexpected path override in E1 pilot configuration: {k}")
        if mode == "pilot":
            config = dict(pilot_config)
            expected_epochs = 5
            # Pilot is the same E1 five-epoch configuration, not a new tuning run.
            expected = dict(reference_full)
            expected.update(config)
            expected["epochs"] = 5
        else:
            # Use E1's actual resolved full settings for the existing pilot keys and all
            # training-relevant explicit keys, not a trained E1/E0 checkpoint.
            config = {k: reference_full.get(k, v) for k, v in pilot_config.items()}
            for k in PROTOCOL_KEYS:
                if k in reference_full:
                    config[k] = reference_full[k]
            expected_epochs = 300
            require(config["epochs"] == expected_epochs and config["patience"] == 0,
                    "Full E1 configuration is not the complete 300-epoch protocol")
            expected = reference_full
        require(config["save_period"] == 1, "Every-epoch checkpoints must be retained")
        save_json(run / "requested_config.json", config)
        save_json(run / "reference_e1_protocol.json", {k: expected[k] for k in PROTOCOL_KEYS if k in expected})
        shutil.copy2(root / E1_FULL / "training/args.yaml", run / "e1_full_args.yaml")

        model = YOLO(str(run / "initial_weights.pt"))
        def check_optimizer(trainer):
            m = trainer.model
            require(type(m) is E2DetectionModel, "Trainer rebuilt the model without E2")
            assert_encoder_exact(m, load_encoder_export(root))
            require(sum(p.numel() for p in m.parameters()) == 4918204,
                    "Unexpected E2 parameter count")
            require(m.e2_matched_yolo_tensors == 685,
                    "Original YOLO pretrained transfer differs from E1")
            ids = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
            groups = {}
            for prefix in ("same_encoder.", "same_fusions.", "ssa_blocks."):
                branch = [(n, p) for n, p in m.named_parameters() if n.startswith(prefix)]
                missing = [n for n, p in branch if not p.requires_grad or id(p) not in ids]
                require(branch and not missing, f"Missing optimizer parameters for {prefix}: {missing}")
                groups[prefix] = {"parameter_tensors": len(branch),
                                  "parameters": sum(p.numel() for _, p in branch)}
            mixes = [b.mix_logit.sigmoid().detach().item() for b in m.ssa_blocks]
            require(len(mixes) == 3 and all(abs(x-0.02) < 1e-5 for x in mixes),
                    "SSA initial residual gate differs from verified architecture")
            save_json(run / "optimizer_verification.json", {
                "status": "PASSED", "groups": groups, "initial_ssa_mix": mixes,
                "initial_yolo_matched_tensors": m.e2_matched_yolo_tensors,
                "same_encoder_exact": True, "total_parameters_unfused": sum(p.numel() for p in m.parameters()),
            })
            print("E2 OPTIMIZER MEMBERSHIP AND EXACT INITIALIZATION PASSED", flush=True)

        model.add_callback("on_train_start", check_optimizer)
        model.train(trainer=E2Trainer, data=str(run / "data.yaml"), project=str(run),
                    name="training", exist_ok=False, **config)

        training = run / "training"
        actual = yaml_read(training / "args.yaml")
        diff = differences(expected, actual, PROTOCOL_KEYS)
        save_json(run / "protocol_comparison.json", {"status": "PASSED" if not diff else "DIFFERENT", "differences": diff})
        # Full must match the E1 full protocol. Pilot defaults may differ from full,
        # but the E1 pilot configuration itself is always enforced below.
        if mode == "full":
            require(not diff, f"Resolved full E2 protocol differs from E1: {diff}")
        else:
            explicit_diff = differences(config, actual, config.keys())
            require(not explicit_diff, f"Resolved pilot settings differ from E1 pilot: {explicit_diff}")
        require(js(run / "optimizer_verification.json")["status"] == "PASSED",
                "Optimizer verification missing")
        with (training / "results.csv").open() as f:
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
        require(len(rows) == expected_epochs and int(float(rows[-1]["epoch"])) == expected_epochs,
                "Training did not complete the requested epochs")
        periodics = sorted((training / "weights").glob("epoch*.pt"))
        require(len(periodics) == expected_epochs, "Periodic checkpoint count mismatch")
        best = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
        epoch = int(float(best["epoch"]))
        selected = training / "weights" / f"epoch{epoch-1}.pt"
        require(selected.is_file(), "Best mAP50 periodic checkpoint missing")
        ckpt = torch.load(selected, map_location="cpu", weights_only=False)
        require(ckpt["epoch"] == epoch-1, "Periodic checkpoint and CSV epoch mismatch")
        selected_model = ckpt.get("ema")
        if selected_model is None:
            selected_model = ckpt.get("model")
        require(type(selected_model) is E2DetectionModel and hasattr(selected_model, "ssa_blocks"),
                "Selected checkpoint does not contain E2")
        p, r = float(best["metrics/precision(B)"]), float(best["metrics/recall(B)"])
        chosen = run / "selected_map50" / timestamp()
        chosen.mkdir(parents=True, exist_ok=False)
        target = chosen / f"best_map50_epoch{epoch:03d}.pt"
        shutil.copy2(selected, target)
        selected_sha = sha(target)
        require(selected_sha == sha(selected), "Selected checkpoint copy corrupted")
        selection = {"model": "E2_YOLOv12n_SAME_SSA", "training_epochs": expected_epochs,
                     "selection_metric": "validation mAP50", "selected_epoch": epoch,
                     "precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0,
                     "map50": float(best["metrics/mAP50(B)"]),
                     "map50_95": float(best["metrics/mAP50-95(B)"]),
                     "selected_ssa_mix": [b.mix_logit.float().sigmoid().item() for b in selected_model.ssa_blocks],
                     "sha256": selected_sha, "checkpoint": str(target), "test_evaluated": False}
        save_json(chosen / "selection_report.json", selection)
        completion = {"status": "PASSED", "mode": mode, "epochs": expected_epochs,
                      "selected_epoch": epoch, "best_validation_map50": selection["map50"],
                      "best_epoch_row": best, "periodic_checkpoints": len(periodics),
                      "selection_report": str(chosen / "selection_report.json"),
                      "source_sha256": current_source_sha, "verification_sha256": sha(report_path),
                      "test_evaluated": False}
        save_json(run / "completion.json", completion)
        print(f"E2 {mode.upper()} COMPLETED:", run, flush=True)
        print(json.dumps(selection, indent=2), flush=True)
    except BaseException as exc:
        save_json(run / "training_failure.json", {"status": "FAILED", "error": repr(exc),
                                                 "traceback": traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "full"])
    parser.add_argument("--verification-run", required=True, type=Path)
    parser.add_argument("--pilot-run", type=Path)
    args = parser.parse_args()
    train(Path.cwd().resolve(), args.mode, args.verification_run, args.pilot_run)


if __name__ == "__main__":
    main()
'''


def main():
    root = Path.cwd()
    pkg = root / 's2shipnet_stage2_e2_v1'
    arch = pkg / 'models/e2.py'
    if not arch.is_file() or hashlib.sha256(arch.read_bytes()).hexdigest() != EXPECTED_ARCH_SHA:
        raise SystemExit('Run in S2-ShipNet-Code with the verified E2 v1 architecture installed; architecture hash mismatch.')
    verified = root / 'results/stage2_e2_v1/verification/20261226T031857915067Z/verification_report.json'
    import json
    if not verified.is_file() or json.loads(verified.read_text())['status'] != 'PASSED':
        raise SystemExit('Corrected E2 verification report is missing or has not passed.')
    files = {pkg / 'scripts/trainer.py': TRAINER.lstrip(),
             pkg / 'scripts/run_e2.py': RUNNER.lstrip()}
    for path, code in files.items():
        if path.exists():
            raise SystemExit(f'Refusing to overwrite {path}')
        compile(code, str(path), 'exec')
    for path, code in files.items():
        with path.open('x', encoding='utf-8') as f:
            f.write(code)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    archive = root / 'reproducibility/installers' / (stamp + '_install_s2shipnet_e2_training_v1.py')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open('xb') as f:
        f.write(Path(__file__).read_bytes())
    print('E2 TRAINING RUNNER CREATED:', pkg / 'scripts/run_e2.py')
    print('E2 TRAINER CREATED:', pkg / 'scripts/trainer.py')
    print('INSTALLER SNAPSHOT:', archive)
    print('No E0/E1 or original E2 code modified. No training performed.')
    print('Next: python -m s2shipnet_stage2_e2_v1.scripts.run_e2 pilot --verification-run results/stage2_e2_v1/verification/20261226T031857915067Z')


if __name__ == '__main__':
    main()
