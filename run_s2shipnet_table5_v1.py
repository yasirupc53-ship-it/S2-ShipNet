#!/usr/bin/env python3
"""Table 5: real-only SSTD comparison of SSL objectives on a common SAME encoder.

Run from the existing WSL project with the verified virtual environment.
All SSL methods receive 100 epochs on the identical 676 training images.
All downstream detectors have a 100-epoch ceiling, min20/patience15 on val AP50.
MAE-style random masking, SimMIM-style masked-patch L1, and SimCLR-style
contrastive objectives are adaptations to SAME, not original ViT/ResNet models.
No synthetic injection, SSA, SGPLG or held-out test inference in this campaign.
The added native YOLOv12n reference and SAME-no-SSL control are trained afresh.
"""
from __future__ import annotations
import argparse, ast, csv, gc, hashlib, json, math, os, random, shutil, subprocess, sys, time, traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT=Path.cwd().resolve()
SCRIPT=Path(__file__).resolve()
OUT=ROOT/"results/table5_ssl_v1"
ENC_SUITE=ROOT/"results/encoder_comparison_v1/20261226T113106226646Z_4c33b00b"
SSDD=ROOT/"results/ssdd_table_s1_v1/20261227_185546_330476"
SSL=("mae","simmim","simclr","scattering")
ORDER=("yolov12n","same_random")+SSL
NAMES={
    "yolov12n":"YOLOv12n (no SAR SSL)",
    "same_random":"YOLOv12n + SAME (no SAR SSL)",
    "mae":"MAE-style SSL (SAME)",
    "simmim":"SimMIM-style SSL (SAME)",
    "simclr":"SimCLR-style SSL (SAME)",
    "scattering":"Scattering-guided SSL (SAME)",
}
SEED=42
SSL_EPOCHS=100
DETECTOR_EPOCHS=100
PATIENCE=15
MIN_EPOCHS=20
ACCUM=4
SSL_LR=.0001
SSL_WD=.0001
TEMP=.2

def require(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def save(p,obj):
    with Path(p).open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write("\n")
def rows(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        return [{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
def csvout(p,records):
    require(records,"Empty CSV")
    with Path(p).open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def stamp():
    from datetime import datetime,timezone
    import uuid
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid.uuid4().hex[:8]
def copy_checked(src,dst,digest):
    require(not dst.exists() and sha(src)==digest,"Copy source changed or destination exists: "+str(src))
    shutil.copy2(src,dst)
    require(sha(dst)==digest,"Copy hash differs")
def model_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def atomic_torch_save(obj,p):
    import torch
    p=Path(p);require(not p.exists(),"Checkpoint already exists: "+str(p))
    tmp=p.with_name(p.name+"."+stamp()+".tmp")
    torch.save(obj,tmp)
    require(not p.exists(),"Checkpoint appeared during write")
    tmp.rename(p)

def running_ssdd_jobs():
    jobs=[]
    names={"run_s2shipnet_ssdd_comparison_v1.py","run_s2shipnet_ssdd_proposed_v1.py",
           "run_s2shipnet_ssdd_proposed_v2_100epochs.py"}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            if (p/"cwd").resolve()!=ROOT:continue
            args=(p/"cmdline").read_bytes().split(b"\0")
            if not args or not args[0]:continue
            exe=Path(os.fsdecode(args[0])).name.lower()
            if not (exe.startswith("python") or exe.startswith("pypy")):continue
            match=[Path(os.fsdecode(a)).name for a in args[1:] if a]
            ssdd_scripts=[n for n in match if n in names or (n.lower().endswith(".py") and "ssdd" in n.lower() and ("run_" in n.lower() or "train" in n.lower()))]
            if ssdd_scripts: jobs.append((int(p.name),ssdd_scripts[0]))
        except (OSError,UnicodeError):continue
    return jobs
def wait_ssdd():
    previous=None
    while True:
        jobs=running_ssdd_jobs()
        if not jobs:break
        if jobs!=previous:
            print("Waiting for active SSDD training:",jobs,flush=True);previous=jobs
        time.sleep(30)
    print("No active SSDD comparison/proposed runner found.",flush=True)

def finish_ssdd():
    """Queue the already-authorized 100-epoch proposed campaign before Table 5."""
    wait_ssdd()
    runner=ROOT/"run_s2shipnet_ssdd_proposed_v1.py"
    require(runner.is_file(),"Install the updated 100-epoch SSDD proposed runner first.")
    tree=ast.parse(runner.read_text(encoding="utf-8"))
    schedule=[n.value.value for n in tree.body if isinstance(n,ast.Assign) and
              any(isinstance(x,ast.Name) and x.id=="STAGE1_EPOCHS" for x in n.targets)
              and isinstance(n.value,ast.Constant)]
    require(schedule==[100],"The installed SSDD proposed runner is still the 300-epoch version. Replace it.")
    folder=SSDD/"proposed_v2_100epochs"
    campaigns=sorted(folder.glob("*/protocol.json")) if folder.exists() else []
    valid=[]
    for p in campaigns:
        cfg=js(p)
        if cfg.get("source_sha256")==sha(runner) and cfg.get("stage1_epochs")==100:
            valid.append(p.parent)
    for campaign in reversed(valid):
        for final in (campaign/"final").glob("*/completion.json"):
            r=js(final)
            if r.get("status")=="PASSED" and sha(ROOT/r["checkpoint"])==r["sha256"]:
                print("SSDD proposed already complete:",final,flush=True)
                return {"status":"ALREADY_COMPLETED","report":str(final)}
    cmd=[sys.executable,"-u",str(runner),"all"]
    if valid:
        campaign=valid[-1]
        if list((campaign/"sgplg").glob("*/failure.json")) and not list((campaign/"sgplg").glob("*/completion.json")):
            print("SSDD SGPLG previously failed; preserve the report and continue Table 5.",flush=True)
            return {"status":"PREVIOUS_SGPLG_FAILURE","campaign":str(campaign)}
        cmd+=["--run",str(campaign)]
    print("Starting/continuing SSDD proposed before Table 5.",flush=True)
    result=subprocess.run(cmd,cwd=ROOT,check=False)
    print("SSDD runner exit code:",result.returncode,flush=True)
    return {"status":"OK" if result.returncode==0 else "FAILED","returncode":result.returncode}

def seed_ssl():
    import numpy as np,torch
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def deps():
    files=[ROOT/"run_s2shipnet_table2_v1.py",
           ROOT/"s2shipnet_stage1_architecture_v2/configs/stage1.json",
           ROOT/"s2shipnet_stage1_architecture_v2/models/s2shipnet_stage1.py",
           ROOT/"s2shipnet_stage1_architecture_v2/scripts/data.py",
           ROOT/"s2shipnet_stage1_architecture_v2/scripts/train_stage1.py",
           ROOT/"s2shipnet_stage2_v1/models/encoder.py",
           ROOT/"s2shipnet_stage2_e1_v1/models/e1.py",
           ROOT/"s2shipnet_stage2_e1_v1/scripts/trainer.py",
           ROOT/"s2shipnet_encoder_comparison_v1/run.py"]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}
def protocol():
    import run_s2shipnet_table2_v1 as t
    from s2shipnet_encoder_comparison_v1.run import SETTINGS
    return {"source_sha256":sha(SCRIPT),"dependencies":deps(),"runtime":t.verify_runtime(),
        "parent_manifest_sha256":sha(ENC_SUITE/"dataset_manifest.csv"),
        "parent_protocol_sha256":sha(ENC_SUITE/"protocol.json"),
        "initial_yolo_sha256":sha(ENC_SUITE/"initial_weights.pt"),
        "ssl_epochs":SSL_EPOCHS,"detector_max_epochs":DETECTOR_EPOCHS,
        "patience":PATIENCE,"minimum_detector_epochs":MIN_EPOCHS,
        "train_images":676,"validation_images":149,"reserved_test_images":147,
        "synthetic_images":0,"pseudo_images":0,"ssa":False,"sgplg":False,
        "seed":SEED,"ssl_lr":SSL_LR,"ssl_weight_decay":SSL_WD,
        "ssl_effective_images_per_update":ACCUM,"ssl_reconstruction_microbatch":1,
        "simclr_batch":ACCUM,"simclr_views":2,"simclr_temperature":TEMP,
        "mask_ratio":.5,"image_size":1024,"ssl_precision":"FP32",
        "detector_settings":SETTINGS,"selection":"highest validation mAP50, first tie",
        "ssl_selection":"complete fixed 100 epochs, no detector labels for pretraining",
        "methods":NAMES,"test_evaluated":False,
        "note":"SSL objectives adapted to common SAME. Native COCO YOLOv12n reference; all other rows same gated E1 architecture and random or SSL initialization. No claim of exact published baseline architectures."}

def audit_parent():
    from s2shipnet_encoder_comparison_v1.run import audit_suite
    audit_suite(ROOT,ENC_SUITE)
    rr=rows(ENC_SUITE/"dataset_manifest.csv")
    require(Counter(r["split"] for r in rr)=={"train":676,"val":149},"Unexpected SSTD pool")
    holdout=js(ENC_SUITE/"reserved_test_image_hashes.json")
    require(len(holdout)==147 and not set(holdout.values())&{r["image_sha256"] for r in rr},"Test image overlap")
    return rr
def new_campaign(cfg,rr):
    import yaml
    run=OUT/stamp();run.mkdir(parents=True,exist_ok=False)
    print("TABLE 5 CAMPAIGN:",run,flush=True)
    shutil.copy2(SCRIPT,run/"source_snapshot.py")
    save(run/"protocol.json",cfg)
    srcdir=run/"source_dependencies"
    for name,digest in cfg["dependencies"].items():
        p=srcdir/name;p.parent.mkdir(parents=True,exist_ok=True)
        copy_checked(ROOT/name,p,digest)
    for split in ("train","val"):
        (run/"dataset"/split/"images").mkdir(parents=True)
        (run/"dataset"/split/"labels").mkdir()
    for i,r in enumerate(rr,1):
        dst=run/r["image"];lab=run/r["label"]
        require(dst.parent==run/"dataset"/r["split"]/"images" and lab.parent==run/"dataset"/r["split"]/"labels","Unexpected manifest path")
        copy_checked(ENC_SUITE/r["image"],dst,r["image_sha256"])
        copy_checked(ENC_SUITE/r["label"],lab,r["label_sha256"])
        if i%200==0:print("TABLE 5 copied",i,"/825",flush=True)
    csvout(run/"dataset_manifest.csv",rr)
    copy_checked(ENC_SUITE/"initial_weights.pt",run/"initial_weights.pt",cfg["initial_yolo_sha256"])
    with (run/"data.yaml").open("x") as f:
        yaml.safe_dump({"path":str(run/"dataset"),"train":"train/images","val":"val/images","nc":1,"names":{0:"ship"}},f,sort_keys=False)
    save(run/"prepared.json",{"status":"PASSED","manifest_sha256":sha(run/"dataset_manifest.csv"),"data_sha256":sha(run/"data.yaml"),
        "protocol_sha256":sha(run/"protocol.json")})
    return run

def audit_campaign(run,cfg):
    prep=js(run/"prepared.json")
    require(prep["status"]=="PASSED" and js(run/"protocol.json")==cfg and
            prep["protocol_sha256"]==sha(run/"protocol.json") and prep["manifest_sha256"]==sha(run/"dataset_manifest.csv") and
            prep["data_sha256"]==sha(run/"data.yaml") and sha(run/"initial_weights.pt")==cfg["initial_yolo_sha256"],"Campaign source/data changed")
    rr=rows(run/"dataset_manifest.csv")
    for r in rr:
        for k in ("image","label"):require(sha(run/r[k])==r[k+"_sha256"],"Campaign data changed: "+r[k])
    for split in ("train","val"):
        for kind in ("images","labels"):
            actual={p.resolve() for p in (run/"dataset"/split/kind).iterdir() if p.is_file()}
            expected={(run/r["image" if kind=="images" else "label"]).resolve() for r in rr if r["split"]==split}
            # Ultralytics label cache is outside the image/label directories.
            require(actual==expected,"Unexpected campaign data files")
    return rr

def records_for_ssl(run):
    from PIL import Image
    rr=[]
    for r in rows(run/"dataset_manifest.csv"):
        if r["split"]!="train":continue
        p=run/r["image"]
        require(p.parent==run/"dataset/train/images" and sha(p)==r["image_sha256"],"Wrong SSL image")
        with Image.open(p) as im:
            rr.append({"path":p,"width":im.width,"height":im.height,"mode":im.mode,"record_id":p.stem,"source_type":"real"})
    require(len(rr)==676,"Wrong SSL count")
    return rr

def get_ssl_model(method,cfg):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from s2shipnet_stage1_architecture_v2.models.s2shipnet_stage1 import S2ShipNetStage1,patchify,gather_tokens
    seed_ssl()
    # Common initialization for all objectives, including the no-SSL control.
    base=S2ShipNetStage1(cfg)
    class Objective(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg=cfg;self.method=method
            self.patch_embed=base.patch_embed;self.position=base.position;self.same=base.same
            if method in ("mae","scattering"):self.reconstruction=base.reconstruction
            if method=="scattering":self.sgtam=base.sgtam
            if method=="simmim":
                self.mask_token=nn.Parameter(torch.zeros(1,1,cfg.embed_dim))
                nn.init.trunc_normal_(self.mask_token,std=.02)
                self.reconstruction=nn.Linear(cfg.embed_dim,cfg.patch_size**2)
            if method=="simclr":self.project=nn.Sequential(nn.Linear(cfg.embed_dim,cfg.embed_dim),nn.ReLU(),nn.Linear(cfg.embed_dim,128))
        def encode_dense(self,img):
            raw=patchify(img,cfg.patch_size)
            return self.same(self.patch_embed(raw)+self.position).mean(1)
        def augment(self,x):
            out=[]
            for img in x.split(1):
                size=cfg.image_size
                side=int(torch.randint(int(size*.70),size+1,(1,),device="cpu").item())
                y=int(torch.randint(0,size-side+1,(1,),device="cpu").item())
                z=int(torch.randint(0,size-side+1,(1,),device="cpu").item())
                img=F.interpolate(img[:,:,y:y+side,z:z+side],size=(size,size),mode="bilinear",align_corners=False,antialias=True)
                if random.random()<.5:img=img.flip(-1)
                if random.random()<.5:img=img.flip(-2)
                img=(img.clamp(0,1).pow(random.uniform(.80,1.25))*random.uniform(.8,1.2)).clamp(0,1)
                out.append(img)
            return torch.cat(out,0)
        def forward(self,img):
            if method=="simclr":
                n=img.shape[0];require(n==ACCUM,"SimCLR requires full contrastive batches")
                a=self.augment(img);b=self.augment(img)
                za=self.project(torch.cat([checkpoint(self.encode_dense,v,use_reentrant=False) for v in a.split(1)],0))
                zb=self.project(torch.cat([checkpoint(self.encode_dense,v,use_reentrant=False) for v in b.split(1)],0))
                z=F.normalize(torch.cat([za,zb],0).float(),dim=1)
                logits=(z@z.T)/TEMP
                diagonal=torch.eye(2*n,dtype=torch.bool,device=z.device)
                logits=logits.masked_fill(diagonal,float("-inf"))
                target=(torch.arange(2*n,device=z.device)+n)%(2*n)
                return F.cross_entropy(logits,target)
            raw=patchify(img,cfg.patch_size)
            b,n,_=raw.shape
            if method=="scattering":
                sel=self.sgtam(raw);vis=sel["visible_indices"];mask=sel["masked_indices"]
            else:
                order=torch.rand((b,n),device=raw.device).argsort(dim=1)
                k=int(round(n*cfg.keep_ratio))
                vis=order[:,:k].sort(dim=1).values;mask=order[:,k:].sort(dim=1).values
            if method in ("mae","scattering"):
                tokens=self.patch_embed(gather_tokens(raw,vis))+gather_tokens(self.position.expand(b,-1,-1),vis)
                encoded=self.same(tokens)
                pred=self.reconstruction(encoded,vis,mask)
                return F.mse_loss(pred.float(),gather_tokens(raw,mask).float())
            if method=="simmim":
                flag=torch.zeros((b,n),device=raw.device,dtype=torch.bool);flag.scatter_(1,mask,True)
                tokens=torch.where(flag.unsqueeze(-1),self.mask_token,self.patch_embed(raw))+self.position
                encoded=self.same(tokens)
                pred=self.reconstruction(gather_tokens(encoded,mask))
                return F.l1_loss(pred.float(),gather_tokens(raw,mask).float())
            raise ValueError(method)
    return Objective()

def encoder_state(m):
    return {k:v.detach().cpu() for k,v in m.state_dict().items() if k=="position" or k.startswith(("patch_embed.","same."))}
def initial_config():
    from s2shipnet_stage1_architecture_v2.scripts.common import DEFAULT_CONFIG,read_config
    return read_config(DEFAULT_CONFIG)[1]
def export_record(run,method):
    p=run/"ssl"/method/"completion.json"
    if not p.is_file():return None
    r=js(p)
    require(r["status"]=="PASSED" and r["method"]==method and r["epochs"]==(0 if method=="same_random" else SSL_EPOCHS) and
            r["protocol_sha256"]==sha(run/"protocol.json") and sha(ROOT/r["encoder"])==r["encoder_sha256"],"SSL completion hash mismatch")
    return r
def prepare_random(run,cfg):
    done=export_record(run,"same_random")
    if done:return done
    m=get_ssl_model("scattering",cfg);state=encoder_state(m)
    d=run/"ssl/same_random";d.mkdir(parents=True,exist_ok=True)
    f=d/"initial_encoder.pt"
    if not f.exists():atomic_torch_save({"kind":"table5","epoch":0,"method":"same_random","config":asdict(cfg),"encoder":state,"protocol_sha256":sha(run/"protocol.json")},f)
    import torch
    existing=torch.load(f,map_location="cpu",weights_only=True)
    require(existing["epoch"]==0 and existing["method"]=="same_random" and model_hash(existing["encoder"])==model_hash(state),"Random reference changed")
    report={"status":"PASSED","method":"same_random","epochs":0,"encoder":str(f.relative_to(ROOT)),"encoder_sha256":sha(f),
        "initial_encoder_state_sha256":model_hash(state),"protocol_sha256":sha(run/"protocol.json"),"test_evaluated":False}
    save(d/"completion.json",report)
    del m;gc.collect()
    return report

def pretrain(run,method,cfg,records):
    import torch
    from torch.utils.data import DataLoader
    from s2shipnet_stage1_architecture_v2.scripts.data import Stage1Dataset
    from s2shipnet_stage1_architecture_v2.scripts.train_stage1 import rng_state,restore_rng
    done=export_record(run,method)
    if done:
        print("Skip completed SSL",method,flush=True);return done
    d=run/"ssl"/method;d.mkdir(parents=True,exist_ok=True)
    checkpoints=d/"checkpoints";checkpoints.mkdir(exist_ok=True)
    m=get_ssl_model(method,cfg)
    initial=model_hash(encoder_state(m))
    require(initial==prepare_random(run,cfg)["initial_encoder_state_sha256"],"Different initial encoder")
    m=m.cuda().float();opt=torch.optim.Adam(m.parameters(),lr=SSL_LR,weight_decay=SSL_WD)
    dataset=Stage1Dataset(records,cfg.image_size)
    ph=sha(run/"protocol.json")
    saved=sorted(checkpoints.glob("epoch_???.pt"))
    start_epoch=1
    if saved:
        z=torch.load(saved[-1],map_location="cpu",weights_only=False)
        ep=int(z["epoch"])
        require(z["method"]==method and z["protocol_sha256"]==ph and z["initial_encoder_state_sha256"]==initial and
            z["config"]==asdict(cfg) and saved[-1].name==f"epoch_{ep:03d}.pt" and 1<=ep<=SSL_EPOCHS,"Resume checkpoint mismatch")
        require([p.name for p in saved]==[f"epoch_{i:03d}.pt" for i in range(1,ep+1)],"Missing checkpoint")
        m.load_state_dict(z["model"],strict=True);opt.load_state_dict(z["optimizer"]);restore_rng(z["rng"])
        start_epoch=ep+1;del z
    attempt=d/("attempt_"+stamp());attempt.mkdir()
    print("TABLE 5 SSL",method,"start epoch",start_epoch,"of",SSL_EPOCHS,flush=True)
    try:
        with (attempt/"epochs.csv").open("x",newline="") as log:
            w=csv.writer(log);w.writerow(["epoch","mean_loss","seconds","peak_cuda_mib","images","optimizer_steps"]);log.flush()
            for ep in range(start_epoch,SSL_EPOCHS+1):
                m.train();start=time.perf_counter();total=0.;count=0;updates=0
                gen=torch.Generator().manual_seed(SEED+ep)
                batch=ACCUM if method=="simclr" else 1
                dl=DataLoader(dataset,batch_size=batch,shuffle=True,generator=gen,num_workers=0,pin_memory=True)
                torch.cuda.reset_peak_memory_stats();opt.zero_grad(set_to_none=True)
                for step,(x,ids) in enumerate(dl,1):
                    x=x.cuda(non_blocking=True)
                    loss=m(x)
                    require(torch.isfinite(loss).item(),f"{method}: nonfinite loss at {ep}/{step}")
                    (loss if method=="simclr" else loss/ACCUM).backward()
                    n=x.shape[0];count+=n;total+=float(loss.detach())*n
                    if count%ACCUM==0:
                        grads=[p.grad for p in m.parameters() if p.requires_grad]
                        require(grads and all(g is not None for g in grads),"Missing SSL gradient")
                        require(torch.stack([torch.isfinite(g).all() for g in grads]).all().item(),"Nonfinite SSL gradient")
                        opt.step();opt.zero_grad(set_to_none=True);updates+=1
                    if step==1 or count%100==0 or count==676:
                        print(f"{method} epoch {ep}/{SSL_EPOCHS} images {count}/676 loss={float(loss.detach()):.6f}",flush=True)
                require(count==676 and updates==169,"Wrong images or optimizer steps per SSL epoch")
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                metrics=[ep,total/count,elapsed,torch.cuda.max_memory_allocated()/2**20,count,updates]
                atomic_torch_save({"kind":"table5_ssl_full","method":method,"epoch":ep,"protocol_sha256":ph,
                    "initial_encoder_state_sha256":initial,"config":asdict(cfg),"model":m.state_dict(),"optimizer":opt.state_dict(),"rng":rng_state(),
                    "epoch_metrics":metrics},checkpoints/f"epoch_{ep:03d}.pt")
                w.writerow(metrics);log.flush()
                print(f"SSL {method} epoch {ep}/{SSL_EPOCHS} mean_loss={total/count:.7f} seconds={elapsed:.1f}",flush=True)
        final=d/"encoder_final.pt"
        state=encoder_state(m)
        if not final.is_file():
            atomic_torch_save({"kind":"table5","method":method,"epoch":SSL_EPOCHS,"config":asdict(cfg),"encoder":state,"protocol_sha256":ph},final)
        else:
            data=torch.load(final,map_location="cpu",weights_only=True)
            require(data["epoch"]==SSL_EPOCHS and data["method"]==method and data["protocol_sha256"]==ph and model_hash(data["encoder"])==model_hash(state),"Existing export differs")
        report={"status":"PASSED","method":method,"epochs":SSL_EPOCHS,"encoder":str(final.relative_to(ROOT)),"encoder_sha256":sha(final),
            "initial_encoder_state_sha256":initial,"protocol_sha256":ph,"test_evaluated":False}
        save(d/"completion.json",report);print(json.dumps(report,indent=2),flush=True)
        return report
    except BaseException as e:
        save(attempt/"failure.json",{"error":repr(e),"traceback":traceback.format_exc()});raise
    finally:
        del m,opt;gc.collect();torch.cuda.empty_cache()

def transfer_encoder(export):
    import torch
    from s2shipnet_stage1_architecture_v2.models.s2shipnet_stage1 import Stage1Config
    from s2shipnet_stage2_v1.models.encoder import TransferredSAME
    require(export["kind"]=="table5" and export["epoch"]==(0 if export["method"]=="same_random" else SSL_EPOCHS),"Invalid Table 5 export")
    state=export["encoder"]
    require(state and all(torch.isfinite(v).all().item() for v in state.values()),"Nonfinite encoder")
    enc=TransferredSAME(Stage1Config(**export["config"]))
    enc.load_state_dict(state,strict=True)
    require(model_hash(enc.state_dict())==model_hash(state),"Encoder transfer mismatch")
    return enc
def install_encoder(model,export):
    from types import SimpleNamespace
    from unittest.mock import patch
    import s2shipnet_stage2_e1_v1.models.e1 as e1
    from s2shipnet_stage2_v1.models.encoder import TransferredSAME
    require(e1.TransferredSAME is TransferredSAME,"Original encoder class changed")
    with patch.object(e1,"TransferredSAME",SimpleNamespace(from_export=transfer_encoder)):
        model.install_same(export)
    require(type(model.same_encoder) is TransferredSAME,"Unexpected encoder type")
def detector_done(run,method):
    reports=list((run/"detectors"/method).glob("*/completion.json"))
    require(len(reports)<=1,"Multiple completed detector attempts")
    if not reports:return None
    r=js(reports[0])
    require(r["status"]=="PASSED" and r["method_id"]==method and r["protocol_sha256"]==sha(run/"protocol.json") and
            sha(ROOT/r["checkpoint"])==r["sha256"],"Detector report mismatch")
    return r
def train_detector(run,method):
    import torch
    import run_s2shipnet_table2_v1 as t
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from s2shipnet_stage2_e1_v1.models.e1 import E1DetectionModel
    from s2shipnet_stage2_e1_v1.scripts.run_e1 import assert_encoder_exact
    from s2shipnet_encoder_comparison_v1.run import SETTINGS
    done=detector_done(run,method)
    if done:print("Skip completed detector",method,flush=True);return done
    if method=="yolov12n":export=None;enc_sha=None
    else:
        r=export_record(run,method);require(r is not None,"Missing encoder export")
        export=torch.load(ROOT/r["encoder"],map_location="cpu",weights_only=True)
        require(export["method"]==method and export["protocol_sha256"]==sha(run/"protocol.json"),"Encoder provenance differs")
        enc_sha=r["encoder_sha256"]
    class SSLTrainer(DetectionTrainer):
        def get_model(self,cfg=None,weights=None,verbose=True):
            require(weights is not None,"Expected original COCO pretrained YOLO")
            m=self.set_model_names_for_load(E1DetectionModel(cfg,nc=self.data["nc"],ch=self.data.get("channels",3),verbose=verbose))
            m.load(weights)
            source,target=weights.state_dict(),m.state_dict()
            matched=[k for k in source if k in target and source[k].shape==target[k].shape]
            require(len(matched)==685 and all(torch.equal(source[k].detach().cpu(),target[k].detach().cpu()) for k in matched),"COCO weight transfer differs")
            install_encoder(m,export);assert_encoder_exact(m,export)
            m.table5_method=method;return m
    d=run/"detectors"/method/stamp();d.mkdir(parents=True,exist_ok=False)
    print("TABLE 5 DETECTOR",method,d,flush=True)
    cfg=dict(SETTINGS);cfg["epochs"]=DETECTOR_EPOCHS
    require(cfg["patience"]==0 and cfg["save_period"]==1,"Expected custom early stop and per-epoch saving")
    save(d/"requested_config.json",cfg)
    expected={split:{str((run/r["image"]).resolve()) for r in rows(run/"dataset_manifest.csv") if r["split"]==split} for split in ("train","val")}
    beststate={"best":-1.,"epoch":0,"seen":0};check={}
    t.seed()
    model=YOLO(str(run/"initial_weights.pt"))
    require(len(model.names)==80,"Detector initialization is not the original COCO model")
    def on_start(tr):
        m=tr.model
        require(next(m.parameters()).is_cuda,"GPU detector required")
        require({str(Path(p).resolve()) for p in tr.train_loader.dataset.im_files}==expected["train"] and
                {str(Path(p).resolve()) for p in tr.test_loader.dataset.im_files}==expected["val"],"Loader differs")
        if export is not None:
            require(type(m) is E1DetectionModel and m.table5_method==method,"Incorrect detector class")
            assert_encoder_exact(m,export)
            ids={id(p) for g in tr.optimizer.param_groups for p in g["params"]}
            branch=[p for k,p in m.named_parameters() if k.startswith(("same_encoder.","same_fusions."))]
            require(branch and all(p.requires_grad and id(p) in ids for p in branch),"SAME branch missing from optimizer")
            common=model_hash({k:v for k,v in m.state_dict().items() if k.startswith(("model.","same_fusions."))})
            for p in (run/"detectors").glob("*/*/optimizer_verification.json"):
                if p.parent==d or not (p.parent/"completion.json").is_file():continue
                r=js(p)
                if r.get("common_initialization_sha256"):
                    require(r["common_initialization_sha256"]==common,"Detector/fusion initializations differ")
        else:
            require(not hasattr(m,"same_encoder"),"Native control unexpectedly has encoder")
            common=None
        check.update(status="PASSED",train=676,val=149,parameters=sum(p.numel() for p in m.parameters()),common_initialization_sha256=common)
        save(d/"optimizer_verification.json",check)
    def on_epoch(tr):
        ep=int(tr.epoch)+1
        if ep<=beststate["seen"]:return
        beststate["seen"]=ep;ap=float(tr.metrics["metrics/mAP50(B)"])
        require(math.isfinite(ap),"Nonfinite validation mAP50")
        if ap>beststate["best"]:beststate.update(best=ap,epoch=ep)
        if ep>=MIN_EPOCHS and ep-beststate["epoch"]>=PATIENCE:
            tr.stop=True;print(f"EARLY STOP {method} epoch={ep} best={beststate['epoch']} AP50={beststate['best']:.6f}",flush=True)
    model.add_callback("on_train_start",on_start);model.add_callback("on_fit_epoch_end",on_epoch)
    try:
        kwargs={} if export is None else {"trainer":SSLTrainer}
        model.train(data=str(run/"data.yaml"),project=str(d),name="training",**cfg,**kwargs)
        require(check.get("status")=="PASSED","Missing optimizer check")
        rr=rows(d/"training/results.csv");actual=len(rr)
        require(1<=actual<=DETECTOR_EPOCHS and [int(float(r["epoch"])) for r in rr]==list(range(1,actual+1)),"Epoch history incomplete")
        for r in rr:t.metric_row(r)
        best=max(rr,key=lambda r:float(r["metrics/mAP50(B)"]));ep=int(float(best["epoch"]))
        require(actual==DETECTOR_EPOCHS or (actual>=MIN_EPOCHS and actual-ep>=PATIENCE),"Unexpected termination")
        source=d/"training/weights"/f"epoch{ep-1}.pt"
        require(source.is_file(),"Best periodic checkpoint missing")
        z=torch.load(source,map_location="cpu",weights_only=False)
        saved=z.get("ema");saved=z.get("model") if saved is None else saved
        require(z["epoch"]==ep-1 and saved is not None,"Wrong checkpoint epoch")
        if export is not None:require(type(saved) is E1DetectionModel and saved.table5_method==method,"Wrong saved detector")
        require(all(not v.is_floating_point() or torch.isfinite(v).all().item() for v in saved.state_dict().values()),"Nonfinite saved detector")
        del z,saved
        selected=d/"selected_map50";selected.mkdir()
        dest=selected/f"best_map50_epoch{ep:03d}.pt";copy_checked(source,dest,sha(source))
        report={"status":"PASSED","method_id":method,"method":NAMES[method],"training_epochs":actual,"planned_epochs":DETECTOR_EPOCHS,
            "selected_epoch":ep,**t.metric_row(best),"checkpoint":str(dest.relative_to(ROOT)),"sha256":sha(dest),"encoder_sha256":enc_sha,
            "ssl_epochs":SSL_EPOCHS if method in SSL else 0,"protocol_sha256":sha(run/"protocol.json"),"backend":"ultralytics","test_evaluated":False,
            "training_status":"EARLY_STOPPED" if actual<DETECTOR_EPOCHS else "COMPLETED_BUDGET"}
        save(d/"completion.json",report);print(json.dumps(report,indent=2),flush=True);return report
    except BaseException as e:
        save(d/"failure.json",{"error":repr(e),"traceback":traceback.format_exc()});raise
    finally:
        del model;gc.collect();torch.cuda.empty_cache()

def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("all",),default="all",nargs="?")
    p.add_argument("--after-ssdd",action="store_true",help="Wait for existing SSDD jobs and finish updated SSDD proposed training before Table 5")
    p.add_argument("--run",type=Path,help="Resume this exact Table 5 campaign")
    a=p.parse_args()
    require((ROOT/"run_s2shipnet_table2_v1.py").is_file(),"Run from S2-ShipNet-Code")
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/".runner.lock").open("a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("A Table 5 overnight runner is already active")
    queue_note=None
    if a.after_ssdd:
        try:queue_note=finish_ssdd()
        except Exception as e:
            queue_note={"status":"FAILED","error":repr(e)}
            print("SSDD queue issue; preserved, continuing Table 5:",repr(e),flush=True)
    else:wait_ssdd()
    rr=audit_parent();cfg=protocol()
    if a.run:
        run=a.run.resolve();require(run.parent==OUT.resolve(),"Wrong campaign path")
    else:
        valid=[p.parent for p in sorted(OUT.glob("*/prepared.json")) if js(p.parent/"protocol.json")==cfg]
        run=valid[-1] if valid else new_campaign(cfg,rr)
    audit_campaign(run,cfg);print("TABLE 5 CAMPAIGN:",run,flush=True)
    if queue_note:save(run/("ssdd_queue_"+stamp()+".json"),queue_note)
    config=initial_config();record=records_for_ssl(run)
    failures={};completed=[]
    prepare_random(run,config)
    for method in ORDER:
        try:
            if method in SSL:pretrain(run,method,config,record)
            completed.append(train_detector(run,method))
        except Exception as e:
            failures[method]=repr(e)
            print("METHOD FAILED; preserved artifacts, continuing independent methods:",method,repr(e),flush=True)
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    summary=run/("validation_summary_"+stamp()+".json")
    save(summary,{"status":"PASSED" if not failures else "PARTIAL","completed":completed,"failed":failures,"test_evaluated":False})
    if completed:
        keys=["method_id","method","ssl_epochs","training_epochs","selected_epoch","precision","recall","f1","map50","map50_95","checkpoint","sha256"]
        csvout(summary.with_suffix(".csv"),[{k:r[k] for k in keys} for r in completed])
    print("\nTABLE 5 VALIDATION SUMMARY")
    for r in completed:print(r["method_id"],r["selected_epoch"],*(f"{100*r[k]:.2f}" for k in ("precision","recall","f1","map50","map50_95")))
    print("Completed:",len(completed),"/",len(ORDER),"Failed:",failures,flush=True)
    print("Report:",summary,flush=True)
    print("NO TEST EVALUATION. Freeze the selected checkpoints for the independent 147-image test.",flush=True)
    if failures:sys.exit(1)

if __name__=="__main__":main()
