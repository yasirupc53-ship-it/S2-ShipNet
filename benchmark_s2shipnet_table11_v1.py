"""Table 11: reproducible inference benchmark for frozen SSTD checkpoints.
Run from S2-ShipNet-Code in the original WSL environment.
No training, label evaluation, or modifications of original artifacts.
"""
from __future__ import annotations
import argparse, csv, gc, json, shutil, statistics, time, traceback
from pathlib import Path
import run_s2shipnet_table2_v1 as t

TEST=t.ROOT/"results/independent_test_table2_v1/20261227T094629416543Z_2573dfeb"
PROTOCOL="e40d2512680da4e16b7794c4fa4a8d4f7b0adf1d238d4bf689c20fa8c0ca7267"
MODELS=("faster_rcnn","yolov11n","rtdetr_l","sar_nano","s2shipnet")
SIZE=1024
CONF=.25
NMS=.7
MAXDET=300

def load_manifest():
    p=TEST/"protocol.json"
    t.require(t.sha(p)==PROTOCOL,"Unexpected test protocol hash")
    protocol=json.loads(p.read_text())
    for n in ("checkpoint_manifest","test_manifest"):
        ext=".json" if n=="checkpoint_manifest" else ".csv"
        t.require(t.sha(TEST/(n+ext))==protocol[n+"_sha256"],n+" hash mismatch")
    complete=json.loads((TEST/"completion.json").read_text())
    t.require(complete["status"]=="PASSED" and complete["images"]==147 and complete["models"]==10 and complete["protocol_sha256"]==PROTOCOL,"Frozen test campaign incomplete")
    records=json.loads((TEST/"checkpoint_manifest.json").read_text())
    if isinstance(records,dict):
        records=records.get("models",records.get("checkpoints",records))
        if isinstance(records,dict):
            records=[dict(v,id=k) for k,v in records.items()]
    records={r["id"]:r for r in records}
    with (TEST/"test_manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        images=list(csv.DictReader(f))
    t.require(len(images)==147,"Expected 147 images")
    return records,images

def image_path(row):
    # Paths can be absolute, project-relative, or relative to frozen test folder.
    raw=Path(row["image"])
    candidates=[raw,t.ROOT/raw,TEST/raw,TEST/"dataset/test/images"/raw.name,
                TEST/"test/images"/raw.name]
    for p in candidates:
        if p.is_file() and t.sha(p)==row["image_sha256"]:
            return p
    # Frozen manifests may reference original image location.
    if row.get("original"):
        raw=Path(row["original"])
        for p in (raw,t.ROOT/raw):
            if p.is_file() and t.sha(p)==row["image_sha256"]: return p
    # Locate a uniquely hash-matching file inside the frozen test campaign.
    for p in TEST.rglob(raw.name):
        if p.is_file() and t.sha(p)==row["image_sha256"]: return p
    raise RuntimeError("Cannot locate verified image: "+str(row["image"]))

def input_tensor(path):
    import torch,numpy as np
    from PIL import Image
    with Image.open(path) as im:
        im=im.convert("RGB")
        w,h=im.size
        scale=min(SIZE/w,SIZE/h)
        nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        im=im.resize((nw,nh),Image.Resampling.BILINEAR)
        canvas=Image.new("RGB",(SIZE,SIZE),(114,114,114))
        canvas.paste(im,((SIZE-nw)//2,(SIZE-nh)//2))
        x=np.array(canvas,copy=True)
    return torch.from_numpy(x).permute(2,0,1).contiguous().unsqueeze(0).to("cuda:0",dtype=torch.float32).div_(255.)

def build(name,record):
    import torch
    from ultralytics import YOLO,RTDETR
    path=t.ROOT/record["checkpoint"]
    t.require(t.sha(path)==record["sha256"],"Checkpoint hash mismatch: "+name)
    if name=="faster_rcnn":
        ck=torch.load(path,map_location="cpu",weights_only=False)
        t.require(ck["epoch"]==record["selected_epoch"] and ck["model_name"]==name,"Custom model metadata mismatch")
        model,_=t.build_custom(name,False,ck["config"])
        model.load_state_dict(ck["state"],strict=True)
        del ck
        model=model.cuda().float().eval()
        model.roi_heads.score_thresh=CONF
        model.roi_heads.nms_thresh=NMS
        model.roi_heads.detections_per_img=MAXDET
        count=sum(p.numel() for p in model.parameters())
        return model,lambda x:model(list(x)),count
    if name=="sar_nano":
        import run_s2shipnet_sar_nano_reimpl_v1
    # Checkpoints load their original custom classes from the preserved project.
    model=(RTDETR if name=="rtdetr_l" else YOLO)(str(path))
    model.model.float().eval()
    count=sum(p.numel() for p in model.model.parameters())
    def infer(x):
        return model.predict(source=x,imgsz=SIZE,device=0,conf=CONF,
                             iou=NMS,max_det=MAXDET,half=False,verbose=False,
                             save=False,stream=False,rect=False,augment=False)
    return model,infer,count

def profile_flops(fn,inputs,folder):
    """Count only FLOPs supported by PyTorch's operator profiler.
    Uncounted ops (e.g. deformable conv and custom scan) are not invented.
    """
    import torch
    values=[]
    for j,x in enumerate(inputs[:3]):
        with torch.inference_mode():
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                  record_shapes=True,with_flops=True) as prof:
                out=fn(x)
                torch.cuda.synchronize()
            del out
        events=[{"operator":e.key,"calls":int(e.count),"counted_flops":int(e.flops or 0)}
                for e in prof.key_averages()]
        t.csvout(folder/f"profile_ops_{j+1}.csv",events)
        val=sum(r["counted_flops"] for r in events)/1e9
        t.require(val>0,"Profiler returned no counted FLOPs")
        values.append(val)
    return statistics.mean(values), min(values), max(values)

def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--images",type=int,default=30)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--warmup",type=int,default=10)
    a=p.parse_args()
    t.require(1<=a.images<=147 and a.repeats>=1 and a.warmup>=1,"Invalid timing settings")
    t.require(len(set(a.models))==len(a.models),"Duplicate model IDs")
    runtime=t.verify_runtime()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    records,rows=load_manifest()
    run=t.ROOT/"results/table11_complexity_v1"/t.stamp()
    run.mkdir(parents=True,exist_ok=False)
    print("TABLE 11 BENCHMARK:",run,flush=True)
    shutil.copy2(Path(__file__).resolve(),run/"source_snapshot.py")
    idx=[i*len(rows)//a.images for i in range(a.images)]
    chosen=[rows[i] for i in idx]
    paths=[image_path(row) for row in chosen]
    t.save(run/"protocol.json",{
        "source_test_protocol_sha256":PROTOCOL,"source_script_sha256":t.sha(Path(__file__)),
        "runtime":runtime,"resolution":[SIZE,SIZE],"batch":1,"dtype":"FP32","tf32":False,
        "conf":CONF,"nms_iou":NMS,"max_det":MAXDET,
        "input":"Identical preloaded square RGB float32 CUDA tensors; letterbox, normalize /255",
        "warmup":a.warmup,"images":a.images,"repeats":a.repeats,
        "sample":[{"image":r["image"],"sha256":r["image_sha256"]} for r in chosen],
        "timing":"Synchronized wall-clock per image, native detector inference and postprocessing including wrapper overhead; excludes disk reading and offline input preparation",
        "parameters":"All parameters before optional inference fusion",
        "flops":"Mean of counted PyTorch profiler operator FLOPs across first three sampled images; unsupported ops excluded, estimate/lower bound, not exact theoretical total",
        "training_performed":False,"accuracy_evaluated":False})
    inputs=[input_tensor(f) for f in paths]
    summary=[]
    for name in a.models:
        folder=run/name;folder.mkdir()
        model=fn=None
        try:
            print("BENCHMARK",name,flush=True)
            model,fn,nparams=build(name,records[name])
            times=[]
            with torch.inference_mode():
                for j in range(a.warmup):
                    out=fn(inputs[j%len(inputs)])
                    del out
                torch.cuda.synchronize()
                for rep in range(a.repeats):
                    for j,x in enumerate(inputs):
                        torch.cuda.synchronize()
                        start=time.perf_counter()
                        out=fn(x)
                        torch.cuda.synchronize()
                        times.append({"repeat":rep+1,"sample":j+1,"milliseconds":(time.perf_counter()-start)*1000})
                        del out
            t.csvout(folder/"timings.csv",times)
            ms=[r["milliseconds"] for r in times]
            mean=statistics.mean(ms)
            profile_error=None
            try:
                flops,flop_min,flop_max=profile_flops(fn,inputs,folder)
            except Exception as e:
                flops=flop_min=flop_max=None
                profile_error=repr(e)
                (folder/"profiling_error.txt").write_text(traceback.format_exc())
            result={"model":name,"method":records[name].get("method",name),
                "checkpoint":records[name]["checkpoint"],"checkpoint_sha256":records[name]["sha256"],
                "parameters":nparams,"params_m":nparams/1e6,
                "estimated_counted_gflops":flops,"gflops_min":flop_min,"gflops_max":flop_max,
                "fps":1000/mean,"mean_ms":mean,"median_ms":statistics.median(ms),
                "timed_images":len(ms),"profiling_error":profile_error,
                "status":"PASSED" if flops is not None else "TIMING_PASSED_FLOPS_UNAVAILABLE"}
            t.save(folder/"result.json",result)
            summary.append(result)
            print(name,"Params(M)",round(nparams/1e6,3),"counted GFLOPs",round(flops,3) if flops is not None else "N/A",
                  "FPS",round(1000/mean,2),flush=True)
        except Exception as exc:
            (folder/"error.txt").write_text(traceback.format_exc())
            print("FAILED:",name,repr(exc),flush=True)
            summary.append({"model":name,"status":"FAILED","error":repr(exc)})
        finally:
            del fn,model
            gc.collect()
            torch.cuda.empty_cache()
    t.save(run/"summary.json",summary)
    fields=["model","method","parameters","params_m","estimated_counted_gflops","fps","mean_ms","median_ms","status"]
    t.csvout(run/"summary.csv",[{k:r.get(k) for k in fields} for r in summary])
    print("\nTABLE 11 RESULTS (estimated counted FLOPs; batch-1 FP32)",flush=True)
    print("Model | Params(M) | GFLOPs | FPS",flush=True)
    for r in summary:
        def fmt(k):
            return "N/A" if r.get(k) is None else f"{r[k]:.2f}"
        print(r["model"],fmt("params_m"),fmt("estimated_counted_gflops"),fmt("fps"),r["status"],flush=True)
    print("RESULTS:",run,flush=True)
    print("NO TRAINING OR ACCURACY EVALUATION PERFORMED.",flush=True)
if __name__=="__main__":
    main()
