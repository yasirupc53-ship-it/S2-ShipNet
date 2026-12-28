#!/usr/bin/env python3
"""Table 7 -- matched teacher-assisted pseudo-label quality comparison.
Run in the original S2-ShipNet WSL project. No detector/encoder training,
no new pseudo-label release, and no validation/test inference. Reuse the
exact 64 calibration and 192 training-parent diagnostic photometric views.
Methods: intensity-threshold region support, detector Grad-CAM region support,
original SGPLG; teacher-confidence-only is an additional control.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import traceback
import time

GEN = Path("results/stage2_e3_v1/sgplg_pilot/20261226T070158127754Z_060eefd3")
EV = GEN / "evaluation/20261226T070425890282Z_219c6778"
OUT = Path("results/table7_pseudo_comparison_v1")
APPROVED_SHA = "50c30a3918cf06cbf650894ba3f0d52aa73ffd6f4e8882e5decb1dbdc1081550"
E2_ARCH_SHA = "e5c63c91047f143251b5c80ec7b5c9550715f0a3c9525568469d9d60c8eaa853"
EXPECTED_TEACHER = "ce4edbbf19f66e6841b2d20fe2e5b800a732e649a9940fcd8c9700f5c39e4a3b"
SIZE = 1024
METHODS = ("intensity_threshold", "gradcam", "sgplg", "teacher_confidence_only")


def region_mask(saliency):
    import cv2
    import numpy as np
    mask = (saliency > 0.45).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = (stats[:, cv2.CC_STAT_AREA] >= 4) & (stats[:, cv2.CC_STAT_AREA] <= 0.25 * SIZE * SIZE)
    keep[0] = False
    return keep[labels]


def intensity_map(view, g):
    import cv2
    import numpy as np
    plane = view.astype(np.float32)
    if plane.shape != (SIZE, SIZE):
        interp = cv2.INTER_AREA if min(plane.shape) >= SIZE else cv2.INTER_LINEAR
        plane = cv2.resize(plane, (SIZE, SIZE), interpolation=interp)
    return g.percentile_norm(plane, 1, 99.5)


def replace_support(item, saliency, g):
    import numpy as np
    g.require(saliency.shape == (SIZE,SIZE) and np.isfinite(saliency).all(),
              "Invalid saliency plane")
    mask = region_mask(saliency)
    candidates = []
    for p in item["candidates"]:
        x1,y1,x2,y2 = p["xyxy"]
        xa,ya = max(0,math.floor(x1*SIZE)), max(0,math.floor(y1*SIZE))
        xb,yb = min(SIZE,math.ceil(x2*SIZE)), min(SIZE,math.ceil(y2*SIZE))
        g.require(xb > xa and yb > ya, "Invalid original teacher box")
        q = dict(p)
        q["mean_saliency"] = float(saliency[ya:yb,xa:xb].mean())
        q["region_support"] = float(mask[ya:yb,xa:xb].mean())
        q["score"] = float(q["teacher_confidence"]*(0.5+0.5*q["mean_saliency"]))
        candidates.append(q)
    return {**item, "candidates": candidates}


def open_teacher(root, g):
    import torch
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    g.require(torch.cuda.is_available() and torch.__version__ == "2.7.1+cu128",
              "Use the verified WSL GPU environment")
    import ultralytics
    g.require(ultralytics.__version__ == "8.4.257", "Ultralytics version changed")
    g.require(g.sha(root/g.TEACHER)==EXPECTED_TEACHER, "Teacher hash changed")
    checkpoint = torch.load(root/g.TEACHER, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema")
    if model is None:
        model = checkpoint["model"]
    g.require(type(model) is E2DetectionModel, "Not the frozen E2 teacher")
    del checkpoint
    model = model.float().cuda().eval()
    model.requires_grad_(False)
    head = model.model[-1]
    g.require(not getattr(head, "end2end", False),
              "Unexpected end-to-end head; CAM hook needs explicit inspection")
    branches = getattr(head, "cv3", None)
    g.require(branches is not None and len(branches) == 3, "Expected three classification branches")
    g.require(int(head.nc)==1, "Expected single-class detector")
    return model, branches


class GradCAM:
    """Grad-CAM on inputs to the three native classification branches.
    Use the actual class logits, never ground-truth labels or box painting.
    Frozen upstream features are detached at the branches; gradients are
    computed through the actual learned classification subnets.
    """
    def __init__(self, model, branches, g):
        self.model, self.g = model, g
        self.features, self.logits = {}, {}
        self.hooks = []
        for i,b in enumerate(branches):
            self.hooks.append(b.register_forward_pre_hook(self.pre(i)))
            self.hooks.append(b.register_forward_hook(self.post(i)))

    def pre(self, i):
        def hook(_, args):
            x = args[0].detach().requires_grad_(True)
            self.features[i] = x
            return (x, *args[1:])
        return hook

    def post(self, i):
        def hook(_, args, out):
            self.logits[i] = out
        return hook

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.features.clear()
        self.logits.clear()

    def __call__(self, view):
        import cv2
        import numpy as np
        import torch
        import torch.nn.functional as F
        self.features.clear()
        self.logits.clear()
        h,w = view.shape
        # Same square letterbox geometry as teacher.predict(rect=False).
        ratio = min(SIZE/h, SIZE/w)
        nw,nh = round(w*ratio),round(h*ratio)
        left,top = round((SIZE-nw)/2 - 0.1),round((SIZE-nh)/2 - 0.1)
        resized = cv2.resize(view, (nw,nh), interpolation=cv2.INTER_LINEAR)
        plane = np.full((SIZE,SIZE),114,dtype=np.uint8)
        plane[top:top+nh,left:left+nw] = resized
        x = torch.from_numpy(np.repeat(plane[None,None],3,axis=1)).cuda().float()/255.
        maps = []
        with torch.enable_grad(), torch.autocast(device_type="cuda",enabled=False):
            output = self.model(x)
            self.g.require(set(self.features)==set(self.logits)=={0,1,2},
                           "Classification hooks did not execute on all scales")
            scores = []
            for i in range(3):
                z = self.logits[i]
                self.g.require(isinstance(z,torch.Tensor) and z.ndim==4
                               and z.shape[:2]==(1,1) and z.requires_grad,
                               "Unexpected or detached class logits")
                fh,fw = z.shape[-2:]
                gy=(torch.arange(fh,device=z.device)+0.5)*SIZE/fh
                gx=(torch.arange(fw,device=z.device)+0.5)*SIZE/fw
                valid=(gy[:,None]>=top)&(gy[:,None]<top+nh)&(gx[None,:]>=left)&(gx[None,:]<left+nw)
                scores.append(z[0,0][valid])
            z = torch.cat(scores)
            self.g.require(z.numel()>0 and torch.isfinite(z).all().item(),"Invalid CAM target")
            selected = z[z.detach().sigmoid() >= 0.05]
            if selected.numel():
                target = selected.topk(min(300, selected.numel())).values.sum()
                gradients = torch.autograd.grad(target, [self.features[i] for i in range(3)],
                                                allow_unused=True)
                for i,grad in enumerate(gradients):
                    if grad is None:
                        # A scale with no selected class logits contributes zero.
                        continue
                    self.g.require(torch.isfinite(grad).all().item(),"Nonfinite CAM gradients")
                    feature = self.features[i]
                    weights = grad.mean(dim=(2,3), keepdim=True)
                    cam = (weights*feature).sum(1,keepdim=True).relu().detach()
                    cam = F.interpolate(cam,size=(SIZE,SIZE),mode="bilinear",align_corners=False)
                    cam = cam[0,0,top:top+nh,left:left+nw]
                    cam = F.interpolate(cam[None,None],size=(SIZE,SIZE),mode="bilinear",
                                        align_corners=False)[0,0]
                    mx = float(cam.max())
                    if mx>0:
                        maps.append((cam/mx).cpu().numpy())
            n_targets = int(min(selected.numel(),300))
            del output
        self.features.clear()
        self.logits.clear()
        # Strongest scale-local response, after removing letterbox padding.
        result = np.maximum.reduce(maps).astype(np.float32) if maps else np.zeros((SIZE,SIZE),np.float32)
        return result,n_targets,len(maps)


def verify(root, g):
    gr = g.read_json(root/GEN/"generation_report.json")
    ev = g.read_json(root/EV/"evaluation_report.json")
    path = root/GEN/"generation_manifest.json"
    g.require(gr["status"]=="PASSED" and ev["status"]=="PASSED", "Missing verified generation/release")
    g.require(gr["source_sha256"]==g.sha(Path(g.__file__).resolve())==
              g.sha(root/GEN/"generation_source.py"), "SGPLG source changed")
    g.require(gr["teacher_sha256"]==EXPECTED_TEACHER==g.sha(root/g.TEACHER),"Teacher changed")
    g.require(g.sha(root/"s2shipnet_stage2_e2_v1/models/e2.py")==E2_ARCH_SHA,"E2 source changed")
    g.require(gr["manifest_sha256"]==g.sha(path),"Original view manifest changed")
    g.require(g.sha(root/EV/"approved_pseudo_manifest.csv")==APPROVED_SHA==
              ev["approved_manifest_sha256"],"Original approved manifest changed")
    items = g.read_json(path)
    g.require(len(items)==256 and len({i["id"] for i in items})==256,"Expected 256 unique views")
    g.require(sum(i["partition"]=="calibration" for i in items)==64 and
              sum(i["partition"]=="diagnostic" for i in items)==192, "Unexpected group sizes")
    return items,ev,gr


def inputs(root, item, g):
    from PIL import Image
    import numpy as np
    parent=(root/item["parent_path"]).resolve()
    view=(root/item["view_path"]).resolve()
    g.require(parent.parent==(root/g.DATASET/"train/images").resolve()
              and view.parent==(root/GEN/"views/images").resolve(),"Unexpected parent/view path")
    g.require(g.sha(parent)==item["parent_sha256"] and g.sha(view)==item["view_sha256"],
              "Parent/view image hash changed")
    with Image.open(view) as im, Image.open(parent) as original:
        g.require(im.size==original.size and im.size==(item["photometric_transform"]["width"],
                  item["photometric_transform"]["height"]),"Geometry changed")
        arr=np.asarray(im.convert("L"),dtype=np.uint8).copy()
    return arr,parent.parent.parent/"labels"/(parent.stem+".txt")


def evaluate(items,truths,g,teacher_only=False):
    cal=[i for i in items if i["partition"]=="calibration"]
    diag=[i for i in items if i["partition"]=="diagnostic"]
    supports=(0,) if teacher_only else g.SUPPORTS
    grid=[g.evaluate_profile(cal,truths,c,s,teacher_only) for c in g.CONFIDENCES for s in supports]
    choice=g.select(grid)
    diagnostic=g.evaluate_profile(diag,truths,choice["teacher_confidence"],
                                  choice["min_region_support"],teacher_only)
    return {"calibration":choice,"diagnostic":diagnostic,"calibration_grid":grid,
            "calibration_passed_quality_gate":g.passes(choice),
            "diagnostic_passed_quality_gate":g.passes(diagnostic)}


def assert_reproduction(actual, original, g):
    for k in ("images","predicted_boxes","tp","fp","fn","precision","recall","f1",
              "teacher_confidence","min_region_support"):
        g.require(abs(actual[k]-original[k])<1e-10, f"Original SGPLG/control mismatch: {k}")


def main():
    import run_s2shipnet_e3_sgplg_v2 as g
    import numpy as np
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("pilot","full"))
    a=p.parse_args()
    root=Path.cwd().resolve()
    out=root/OUT/a.mode/g.stamp()
    out.mkdir(parents=True,exist_ok=False)
    print("TABLE 7",a.mode.upper(),out,flush=True)
    start=time.perf_counter()
    cam=None
    try:
        shutil.copy2(Path(__file__).resolve(),out/"source_snapshot.py")
        items,old,gr=verify(root,g)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model,branches=open_teacher(root,g)
        cam=GradCAM(model,branches,g)
        pilot=a.mode=="pilot"
        selected=[i for i in items if i["partition"]=="calibration"][:4] if pilot else items
        maps=out/"cam_maps"
        maps.mkdir()
        reports=out/"view_records"
        reports.mkdir()
        by_method={"intensity_threshold":[],"gradcam":[]}
        annotations={}
        nonzero=0
        for n,item in enumerate(selected,1):
            view,label=inputs(root,item,g)
            annotations[item["id"]]=label
            saliency,n_targets,n_scales=cam(view)
            g.require(np.isfinite(saliency).all() and saliency.min()>=0 and saliency.max()<=1.00001,
                      "Invalid Grad-CAM")
            nonzero+=int(saliency.max()>0)
            np.savez_compressed(maps/(item["id"]+".npz"),cam=saliency)
            intensity=replace_support(item,intensity_map(view,g),g)
            gradcam=replace_support(item,saliency,g)
            by_method["intensity_threshold"].append(intensity)
            by_method["gradcam"].append(gradcam)
            g.write_json(reports/(item["id"]+".json"),{"id":item["id"],"partition":item["partition"],
                  "view_sha256":item["view_sha256"],"cam_targets":n_targets,"cam_nonzero_scales":n_scales,
                  "cam_map_sha256":g.sha(maps/(item["id"]+".npz")),
                  "intensity_candidates":intensity["candidates"],"cam_candidates":gradcam["candidates"]})
            if n<=4 or n%8==0 or n==len(selected):
                print(f"{n}/{len(selected)} views | CAM targets={n_targets} nonzero scales={n_scales}",flush=True)
        cam.close()
        cam=None
        g.require(nonzero>0,"All CAM maps zero; investigate before reporting")
        g.require(g.sha(root/g.TEACHER)==EXPECTED_TEACHER,"Teacher file changed")
        meta={"status":"PASSED","mode":a.mode,"views":len(selected),"nonzero_cam_views":nonzero,
              "teacher_sha256":EXPECTED_TEACHER,"source_sha256":g.sha(Path(__file__).resolve()),
              "original_sgplg_source_sha256":gr["source_sha256"],"original_manifest_sha256":gr["manifest_sha256"],
              "original_evaluation_sha256":g.sha(root/EV/"evaluation_report.json"),
              "source_generation":str(GEN),"training_performed":False,"val_test_inference":False,
              "pseudo_labels_released":False,"seconds":time.perf_counter()-start,
              "cam_method":"Grad-CAM on 3 classification-branch inputs, fixed teacher unfused FP32 eval, "
                           "sum of top <=300 valid class logits with sigmoid >=.05; max of normalized "
                           "positive maps after letterbox crop; no ground-truth or box drawing",
              "comparison":"All methods use identical stored teacher box candidates "
                           "(post-NMS teacher predictions), same calibration grid and one-to-one IoU=.50. "
                           "Threshold method uses normalized intensity; CAM replaces saliency; SGPLG original.",
              "scope":"Training-parent photometric views only; not independent acquisitions or held-out test."}
        if pilot:
            g.write_json(out/"completion.json",meta)
            print("TABLE 7 CAM PILOT PASSED",flush=True)
            print("NEXT: python run_s2shipnet_table7_v1.py full",flush=True)
            return
        # Load annotations only after all candidate maps and predictions exist.
        truths={i:g.load_parent_gt(label) for i,label in annotations.items()}
        g.write_json(out/"ground_truth_manifest.json",[
            {"id":i,"label":str(label.relative_to(root)),"sha256":g.sha(label),"boxes":len(truths[i])}
            for i,label in annotations.items()])
        results={
            "intensity_threshold":evaluate(by_method["intensity_threshold"],truths,g),
            "gradcam":evaluate(by_method["gradcam"],truths,g),
            "sgplg":evaluate(items,truths,g),
            "teacher_confidence_only":evaluate(items,truths,g,True)}
        # Ensure the original baseline and SGPLG are exactly reproduced.
        assert_reproduction(results["sgplg"]["diagnostic"],old["selected_diagnostic"],g)
        assert_reproduction(results["sgplg"]["calibration"],old["selected_calibration"],g)
        assert_reproduction(results["teacher_confidence_only"]["diagnostic"],old["teacher_only_diagnostic"],g)
        assert_reproduction(results["teacher_confidence_only"]["calibration"],old["teacher_only_calibration"],g)
        g.write_json(out/"evaluation_report.json",{**meta,"original_profiles_reproduced":True,
              "selection_metric":old["selection_metric"],"quality_gate":old["quality_gate"],"methods":results})
        rows=[]
        for method in METHODS:
            r=results[method]["diagnostic"]
            rows.append({"method":method,**r})
            source=items if method in ("sgplg","teacher_confidence_only") else by_method[method]
            g.write_json(out/(method+"_diagnostic_predictions.json"),[
                {"id":i["id"],"predictions":g.filtered(i,r["teacher_confidence"],
                 r["min_region_support"],method=="teacher_confidence_only")}
                for i in source if i["partition"]=="diagnostic"])
        with (out/"summary.csv").open("x",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        g.write_json(out/"completion.json",{**meta,"summary":str(out/"summary.csv"),
                     "summary_sha256":g.sha(out/"summary.csv"),"original_profiles_reproduced":True})
        print("TABLE 7 TRAINING-POOL DIAGNOSTIC RESULTS (percent)",flush=True)
        print("Method | Images | Pred | TP | FP | FN | P | R | F1",flush=True)
        for r in rows:
            print(f"{r['method']} | {r['images']} | {r['predicted_boxes']} | {r['tp']} | {r['fp']} | {r['fn']} | "
                  f"{100*r['precision']:.2f} | {100*r['recall']:.2f} | {100*r['f1']:.2f}",flush=True)
        print("TABLE 7 COMPLETE:",out,flush=True)
    except BaseException as exc:
        g.write_json(out/"failure.json",{"status":"FAILED","error":repr(exc),"traceback":traceback.format_exc()})
        raise
    finally:
        if cam is not None:
            cam.close()


if __name__=="__main__":
    main()
