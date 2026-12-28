"""E1 verification and five-epoch pilot; never modify previous runs."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path
import shutil
import time
import traceback

from s2shipnet_stage2_e1_v1.scripts.common import (PACKAGE, PILOT, BASELINE, STAGE1, require, sha, js, save_json,
                     new_run, verify_inputs, load_encoder_export, source_digest)


def tensors(obj):
    import torch
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values(): yield from tensors(value)
    elif isinstance(obj, (list,tuple)):
        for value in obj: yield from tensors(value)


def gradient_group(model, prefix):
    import torch
    ps=[p for n,p in model.named_parameters() if n==prefix or n.startswith(prefix+".")]
    require(ps, f"No parameters: {prefix}")
    grads=[p.grad for p in ps if p.grad is not None]
    require(grads and all(torch.isfinite(g).all().item() for g in grads), f"Absent/nonfinite gradients: {prefix}")
    norm=sum(float(g.detach().float().square().sum()) for g in grads)**0.5
    require(norm>0, f"Zero gradient: {prefix}")
    return {"norm":norm,"parameters_with_gradient":len(grads),"parameter_tensors":len(ps)}


def assert_encoder_exact(model, export):
    import torch
    actual=model.same_encoder.state_dict()
    require(set(actual)==set(export["encoder"]),"Encoder state keys differ")
    for k,v in actual.items():
        require(v.dtype==torch.float32 and torch.equal(v.detach().cpu(),export["encoder"][k]),
                f"Encoder changed or quantized: {k}")


def verify(root):
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from s2shipnet_stage2_e1_v1.models.e1 import E1DetectionModel
    from s2shipnet_stage1_architecture_v2.scripts.data import load_array
    from s2shipnet_stage1_architecture_v2.scripts.common import save_runtime, runtime_info
    run=new_run(root,"verification")
    print("E1 VERIFICATION RUN:",run,flush=True)
    try:
        require(torch.cuda.is_available(),"WSL CUDA required")
        require(ultralytics.__version__=="8.4.257","Ultralytics release differs from verified E0")
        save_runtime(run)
        records,provenance=verify_inputs(root)
        save_json(run/"provenance.json",provenance)
        torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        # Same original YOLO initialization used by E0, not trained E0 checkpoint.
        original=YOLO(str(root/PILOT/"initial_weights.pt")).model.float()
        model=E1DetectionModel(deepcopy(original.yaml),ch=3,nc=1,verbose=False)
        model.load(original)
        source=original.state_dict(); target=model.state_dict()
        matched=[k for k in source if k in target and source[k].shape==target[k].shape]
        require(matched and all(torch.equal(source[k],target[k]) for k in matched),
                "Matching original YOLO initialization tensors not exactly transferred")
        del original,source,target
        export=load_encoder_export(root)
        model.install_same(export)
        assert_encoder_exact(model,export)
        model.cuda().eval()
        require(tuple(int(v) for v in model.stride.tolist())==(8,16,32),"Invalid head strides")
        real=[r for r in records if r["source_type"]=="real"][:2]
        syn=[r for r in records if r["source_type"]=="synthetic"][:2]
        chosen=real+syn
        require(len(chosen)==4,"Could not choose two real and two synthetic records")
        x=torch.from_numpy(np.stack([load_array(r,1024) for r in chosen])).repeat(1,3,1,1).cuda()
        info={"neck_layer_indices":list(model.same_layer_indices),
              "neck_channels":list(model.same_layer_channels),
              "head_strides":[int(v) for v in model.stride.tolist()],
              "transferred_yolo_tensors":len(matched),
              "transferred_same_tensors":len(export["encoder"]),
              "encoder_parameters":sum(p.numel() for p in model.same_encoder.parameters()),
              "total_parameters_unfused":sum(p.numel() for p in model.parameters()),
              "images":[r["record_id"] for r in chosen]}
        print("Architecture:",info,flush=True)
        # Zero-gate parity: with the new residual contribution zero, original
        # detector forward must be recovered with precisely the same YOLO weights.
        gates=[v.gate for v in model.same_fusions.values()]
        with torch.no_grad():
            initial=[g.item() for g in gates]
            model.same_branch_enabled=False
            base=list(tensors(model(x[:1])))
            model.same_branch_enabled=True
            for g in gates:g.zero_()
            zero=list(tensors(model(x[:1])))
            require(len(base)==len(zero) and len(base)>0,"Prediction contract changed")
            errors=[]
            for a,b in zip(base,zero):
                require(a.shape==b.shape and torch.isfinite(b).all().item(),"Invalid zero-gate tensor")
                require(torch.allclose(a,b,rtol=1e-5,atol=1e-6),"Zero-gate parity failed")
                errors.append(float((a-b).abs().max()))
            for g,v in zip(gates,initial):g.fill_(v)
        del base,zero
        info["zero_gate_parity_max_abs_error"]=max(errors)
        print("Zero-gate forward parity: PASSED",flush=True)
        # Test standard training batch with the same AMP setting as E0.
        # Diagnostic gradients only, no labels/optimizer updates.
        model.train();model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            output=model(x)
            items=[t for t in tensors(output) if t.is_floating_point() and t.requires_grad]
            require(items and all(torch.isfinite(t).all().item() for t in items),"Nonfinite training predictions")
            # This is a gradient probe, not detection loss or model training.
            probe=sum(t.float().square().mean() for t in items)/len(items)
        probe.backward()
        groups=["same_encoder.patch_embed","same_encoder.position","same_encoder.same",
                "model."+str(len(model.model)-1)]
        groups += ["same_fusions."+str(i) for i in model.same_layer_indices]
        info["gradient_norms"]={g:gradient_group(model,g) for g in groups}
        torch.cuda.synchronize()
        info["batch4_peak_cuda_mib"]=torch.cuda.max_memory_allocated()/2**20
        info["batch4_forward_backward_seconds"]=time.perf_counter()-start
        model.zero_grad(set_to_none=True)
        del output,items,probe
        assert_encoder_exact(model,export)
        print("Batch-4 AMP forward/backward and exact SAME weights: PASSED",flush=True)
        # Validator may cast the detector to half and use rectangular batches.
        # Check that SAME stays FP32 and that dense features align to those shapes.
        model.eval().half()
        assert_encoder_exact(model,export)
        with torch.no_grad():
            pred=list(tensors(model(x[:1,:,:512,:].half())))
            require(pred and all(torch.isfinite(t).all().item() for t in pred),"FP16 rectangular inference failed")
        del pred
        assert_encoder_exact(model,export)
        info["rectangular_half_inference"]="PASSED"
        save_json(run/"verification_report.json",{
            "status":"PASSED","provenance":provenance,"runtime":runtime_info(),
            "architecture":info,"labels_opened":False,"optimizer_updates":0,
            "train_val_test_image_hash_audit":True,"holdout_images_used_for_model":False,
            "note":"Diagnostic only: no detection accuracy or detector training claimed."
        })
        print("E1 ARCHITECTURE VERIFICATION PASSED:",run,flush=True)
        print(json_pretty(info),flush=True)
    except BaseException as exc:
        save_json(run/"verification_failure.json",{"status":"FAILED","error":repr(exc),"traceback":traceback.format_exc()})
        raise


def json_pretty(obj):
    import json
    return json.dumps(obj,indent=2,allow_nan=False)


def train(root, verification):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from s2shipnet_stage2_e1_v1.models.e1 import E1DetectionModel
    from s2shipnet_stage2_e1_v1.scripts.trainer import E1Trainer
    from s2shipnet_stage1_architecture_v2.scripts.common import save_runtime
    verified=(root/verification).resolve()
    require(verified.parent==(root/"results/stage2_e1_v1/verification").resolve(),"Invalid verification run")
    run=new_run(root,"full")
    print("E1 PILOT RUN:",run,flush=True)
    try:
        require(ultralytics.__version__=="8.4.257","Ultralytics version changed")
        report=js(verified/"verification_report.json")
        require(report["status"]=="PASSED" and report["provenance"]["source_sha256"]==source_digest(),
                "Architecture verification missing or code changed")
        _,provenance=verify_inputs(root)
        require(provenance==report["provenance"],"Input provenance changed since verification")
        save_runtime(run);save_json(run/"provenance.json",provenance)
        save_json(run/"verification_link.json",{"path":str(verified),"report_sha256":sha(verified/"verification_report.json")})
        config=js(PACKAGE/"configs/pilot.json")
        config.update(epochs=300, patience=0)
        shutil.copy2(Path(__file__),run/"full_training_source.py")
        save_json(run/"pilot_config.json",config)
        shutil.copy2(root/BASELINE/"baseline_data.yaml",run/"data.yaml")
        shutil.copy2(root/PILOT/"initial_weights.pt",run/"initial_weights.pt")
        require(sha(run/"initial_weights.pt")==provenance["initial_yolo_sha256"],"Copied YOLO weights differ")
        model=YOLO(str(run/"initial_weights.pt"))
        def check_optimizer(trainer):
            m=trainer.model
            require(isinstance(m,E1DetectionModel),"Trainer did not instantiate E1")
            assert_encoder_exact(m,load_encoder_export(root))
            ids={id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
            branch=[(n,p) for n,p in m.named_parameters() if n.startswith(("same_encoder.","same_fusions."))]
            missing=[n for n,p in branch if not p.requires_grad or id(p) not in ids]
            require(branch and not missing,f"SAME parameters missing from optimizer: {missing}")
            save_json(run/"optimizer_verification.json",{
                "status":"PASSED","branch_parameter_tensors":len(branch),
                "branch_parameters":sum(p.numel() for _,p in branch),
                "trainable_parameters":sum(p.numel() for p in m.parameters() if p.requires_grad),
                "neck_indices":list(m.same_layer_indices),"neck_channels":list(m.same_layer_channels)})
            print("E1 OPTIMIZER MEMBERSHIP AND EXACT INITIALIZATION PASSED",flush=True)
        model.add_callback("on_train_start",check_optimizer)
        model.train(trainer=E1Trainer,data=str(run/"data.yaml"),project=str(run),name="training",**config)
        results=run/"training/results.csv"
        with results.open() as f:
            rows=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
        require(len(rows)==300,"Pilot did not finish five epochs")
        weights=sorted((run/"training/weights").glob("epoch*.pt"))
        require(len(weights)==300,"Missing periodic pilot checkpoints")
        best=max(rows,key=lambda r:float(r["metrics/mAP50(B)"]))
        save_json(run/"completion.json",{"status":"PASSED","epochs":len(rows),
            "best_validation_map50":float(best["metrics/mAP50(B)"]),
            "selected_epoch":int(float(best["epoch"])),"best_epoch_row":best,
            "periodic_checkpoints":len(weights),"test_evaluated":False})
        print("E1 PILOT COMPLETED:",run,flush=True)
        print(json_pretty(js(run/"completion.json")),flush=True)
    except BaseException as exc:
        save_json(run/"pilot_failure.json",{"status":"FAILED","error":repr(exc),"traceback":traceback.format_exc()})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["verify","pilot"])
    parser.add_argument("--verification-run",type=Path)
    args=parser.parse_args()
    root=Path.cwd().resolve()
    if args.mode=="verify":verify(root)
    elif args.verification_run:train(root,args.verification_run)
    else:parser.error("--verification-run is required for pilot")


if __name__=="__main__":main()
