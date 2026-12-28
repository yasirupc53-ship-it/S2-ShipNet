#!/usr/bin/env python3
"""Read-only consistency audit; Python standard library only. No inference."""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path

METRICS = ("precision", "recall", "f1", "map50", "map50_95")
PCT = tuple(k + "_pct" for k in METRICS)
SUITE = "results/table2_comparison_v1/20261226T220047163471Z_ab954ed2"
SSL = "results/table5_ssl_v1/20261227T184901624023Z_d36b76e2"
SYN = "results/table6_synthetic_ablation_v1/20261226T153832803270Z_94df9bd3"

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def safe(root, rel):
    p = (root / rel).resolve()
    require(p.is_relative_to(root), "Path outside root: " + str(rel))
    require(p.is_file(), "Missing source: " + str(rel))
    return p

def readcsv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def readj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def close(a, b, tol, name):
    x, y = float(a), float(b)
    require(math.isfinite(x) and math.isfinite(y) and abs(x-y) <= tol,
            f"{name}: released {a}, source {b}")

def index(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        require(k not in out, f"Duplicate key: {k}")
        out[k] = row
    return out

def compare(released, original, rkey, okey, pairs, tol=0.011):
    r, o = index(released, rkey), index(original, okey)
    require(r.keys() == o.keys(), f"Row IDs differ: {set(r) ^ set(o)}")
    for key, row in r.items():
        for a, b in pairs:
            if a == "checkpoint_sha256":
                require(row[a] == o[key][b], f"{key}: checkpoint hash differs")
            else:
                close(row[a], o[key][b], 0 if a in
                      ("selected_epoch", "images", "predictions", "tp", "fp", "fn", "training_epochs") else tol,
                      f"{key} {a}")

def native(rows):
    out = []
    for r in rows:
        require(r.get("test_evaluated") is not True, "Test record in validation report")
        out.append({**r, **{k+"_pct":float(r[k])*100 for k in METRICS}})
    return out

def nested(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from nested(v)
    elif isinstance(x, list):
        for v in x:
            yield from nested(v)

def validation_records(project, records):
    cache = {}
    for row in records:
        src = row["source_report"]
        if src not in cache:
            p = safe(project, src)
            cache[src] = sha(p), readj(p)
        digest, data = cache[src]
        require(digest == row["source_sha256"], f"Report hash differs: {src}")
        matched = False
        for d in nested(data):
            if not all(k in d for k in (*METRICS, "selected_epoch", "training_epochs")):
                continue
            if d.get("sha256", d.get("checkpoint_sha256")) != row["checkpoint_sha256"]:
                continue
            if d.get("test_evaluated") is True or d.get("status") == "FAILED":
                continue
            if int(d["selected_epoch"]) != int(row["selected_epoch"]) or int(d["training_epochs"]) != int(row["training_epochs"]):
                continue
            if all(abs(float(d[k])*100-float(row[k+"_pct"])) <= 0.00011 for k in METRICS):
                matched = True
                break
        require(matched, f"Validation metrics/checkpoint mismatch: {src}, {row['method_id']}")

def audit_table(project, meta, rows, records):
    name, src = meta["table"], meta["source"]
    key = lambda r: r["method_id"]
    pairs = [(k,k) for k in ("selected_epoch", *PCT)]
    def csvfile(rel): return readcsv(safe(project, rel))
    def jsonfile(rel): return readj(safe(project, rel))
    if meta["status"] == "MATCHED_LOCAL_SUMMARY_CSV":
        p = safe(project, src)
        require(sha(p) == meta["source_sha256"], "Original CSV checksum changed")
        original = readcsv(p)
        for table in (3,4,5,6):
            if name.startswith(f"table{table}_"):
                original = [r for r in original if r.get("table", f"Table{table}") == f"Table{table}"]
        compare(rows, original, key, lambda r:r["id"], pairs+[("checkpoint_sha256","checkpoint_sha256")], 0.00011)
    elif name == "table7_training_pool_diagnostic":
        originals = csvfile(src + "/summary.csv")
        originals = [{**r, **{k+"_pct":100*float(r[k]) for k in METRICS[:3]}} for r in originals]
        compare(rows, originals, lambda r:r["method"], lambda r:r["method"],
                [(k,k) for k in ("images","tp","fp","fn",*PCT[:3])]+[("predictions","predicted_boxes")])
    elif name in ("table8_sstd_test","table9_sstd_test"):
        scene = name.startswith("table8")
        groups = ("Offshore","Harbor","Dense Clutter") if scene else ("small","medium","large")
        compare(rows, csvfile(src + ("/table8.csv" if scene else "/table9.csv")), lambda r:r["method"], lambda r:r["model"],
                [(k.lower().replace(" ","_")+"_map50_pct", k+"_AP50_pct") for k in groups])
    elif name == "table10_cross_dataset_test":
        k = lambda r:(r["training_dataset"],r["testing_dataset"])
        compare(rows,csvfile(src),k,k,pairs)
    elif name == "table11_complexity_fp32_batch1":
        original = csvfile(src+"/summary.csv")
        require(all(r["status"]=="PASSED" for r in original),"Benchmark failure")
        compare(rows,original,lambda r:r["method"],lambda r:r["model"],
                [("parameters_m","params_m"),("counted_gflops","estimated_counted_gflops"),("fps","fps")])
    else:
        if name == "table2_sstd_validation_reported_subset":
            original = jsonfile(SUITE+"/recovery_v2/20261227T051306244234Z_fef2dcc6/recovery_summary.json")["models"]
            original += [jsonfile(SUITE+"/detr_stable_retry_v2/20261227T051723381303Z_c92c595a/completion.json"),
                         {**jsonfile(SUITE+"/msfa_reimplementation_v2/full/20261227T092123030331Z_fbe4f837/completion.json"),"model":"msfa"}]
            original_key = lambda r:r["model"]
        elif name == "table5_sstd_validation":
            original = jsonfile(SSL+"/validation_summary_20261227T220329326600Z_7603b141.json")["completed"]
            original_key = key
        elif name == "table6_sstd_validation":
            source_rows = [r for r in records if r["campaign"]=="table6_synthetic_ablation_v1"]
            original = [jsonfile(r["source_report"]) for r in source_rows]
            original_key = lambda r:r["variant"]
        elif name == "table_s1_ssdd_validation_comparators":
            original = jsonfile(src+"/summary.json")["successful"]
            original_key = lambda r:r["model"]
        else:
            raise ValueError("Unrecognized table: "+name)
        compare(rows,native(original),key,original_key,pairs)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,help="Original complete experiment project")
    p.add_argument("--release-root",type=Path,default=Path.cwd())
    p.add_argument("--archive-only",action="store_true",help="Only inspect the released records; original reports not verified")
    a=p.parse_args()
    if not a.archive_only and a.project_root is None:
        p.error("Specify --project-root or --archive-only")
    release=a.release_root.resolve()
    project=a.project_root.resolve() if a.project_root else None
    errors=[]
    def check(label, f):
        try:
            f()
            print("PASS",label)
        except Exception as exc:
            errors.append(label)
            print("FAIL",label,":",exc)
    manifest=readj(safe(release,"source_manifest.json"))
    def sources():
        require(len(manifest)==142,"Unexpected historical source count")
        for r in manifest:
            path=safe(release,r["path"])
            require(sha(path)==r["sha256"] and path.stat().st_size==r["bytes"],f"Source changed: {r['path']}")
            if path.suffix==".py": ast.parse(path.read_bytes(),filename=r["path"])
    check("142 historical source files and Python syntax",sources)
    provenance=readj(safe(release,"metrics/provenance.json"))
    records=readcsv(safe(release,"metrics/validation_records_from_local_reports.csv"))
    require(len(provenance)==15 and len(records)==30,"Unexpected table/validation record count")
    def sanity(rows):
        for r in rows:
            for k,v in r.items():
                if k.endswith("_pct"):
                    require(0<=float(v)<=100 and math.isfinite(float(v)),f"Invalid metric: {k}")
            if all(k in r for k in PCT[:3]):
                p,rcl,f=(float(r[k]) for k in PCT[:3])
                close(f,2*p*rcl/(p+rcl) if p+rcl else 0,0.025,"F1")
    check("30 released validation records: metric ranges/arithmetic",lambda:sanity(records))
    for meta in provenance:
        def task():
            rows=readcsv(safe(release,"metrics/"+meta["table"]+".csv"))
            require(len(rows)==meta["rows"],"Wrong row count")
            sanity(rows)
            if not a.archive_only: audit_table(project,meta,rows,records)
        check(meta["table"],task)
    if not a.archive_only:
        check("30 original validation report hashes and matching metrics",lambda:validation_records(project,records))
    print("NO TRAINING, TEST INFERENCE, DATA COPYING OR GITHUB UPLOAD.")
    if a.archive_only:
        print("ARCHIVE CHECK ONLY: original experiment reports NOT verified.")
    print("AUDIT", "FAILED" if errors else "PASSED",f"({len(errors)} failures)")
    return int(bool(errors))

if __name__=="__main__":
    raise SystemExit(main())
