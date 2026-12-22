"""Read-only ADC inspection of a validated planned-train baseline snapshot.
Run from project root: python -m src.signal_processing.adc_review --run-dir PATH
No filtering, deletion, interpolation, or changes to signal/metadata files.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

SPECS = {
    "material_fsr": ("material", "_material_fsr.csv", "fsr", ("rub_settle", "rub")),
    "stiffness": ("stiffness", "_stiffness_combined.csv", "fsr", ("squeeze",)),
    "content": ("content", "_content.csv", "piezo", ("shake", "shake_stop")),
}
MAX_ADC = 16383

def require(ok, message):
    if not ok:
        raise ValueError(message)

def rows(payload):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
            "Invalid CSV header")
    result = list(reader)
    require(all(None not in r and all(v is not None for v in r.values()) for r in result),
            "Malformed CSV")
    return result

def digest(payload):
    return hashlib.sha256(payload).hexdigest()

def classify(value, near_fraction):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "INVALID", None
    if not math.isfinite(v) or not v.is_integer() or not 0 <= v <= MAX_ADC:
        return "INVALID", None
    v = int(v)
    if v in (0, MAX_ADC):
        return "RAIL", v
    if v >= MAX_ADC * (1-near_fraction):
        return "NEAR_RAIL", v
    return "IN_RANGE", v

def audit(run_dir, near_fraction=.025):
    require(0 <= near_fraction < .5, "near fraction must be in [0, 0.5)")
    root = Path(run_dir).resolve()
    config = json.loads((root/"run_config.json").read_text(encoding="utf-8-sig"))["config"]
    require(config["profile"] == "baseline" and
            not any(op["enabled"] for ds in config["datasets"].values() for op in ds.values()),
            "Use an untransformed baseline run")
    ctx = json.loads((root/"experiment_context.json").read_text(encoding="utf-8-sig"))
    ids = ctx["trial_ids"]
    require(ctx["selection_mode"] == "PLANNED_TRAIN_DEVELOPMENT" and ids and
            len(ids) == len(set(ids)) and all(re.fullmatch(r"[A-Za-z0-9_-]+", t) for t in ids),
            "Require explicit planned-train snapshot")
    cr = ctx["rows"]
    require(len(cr)==len(ids) and {r["trial_id"] for r in cr}==set(ids) and
            all(r["planned_split"]=="train" and r["context_status"]=="VERIFIED_LINKS" for r in cr),
            "Unverified or non-train context")
    inventory = rows((root/"input_manifest_before.csv").read_bytes())
    require(inventory == rows((root/"input_manifest_after_processing.csv").read_bytes()) ==
            rows((root/"input_manifest_after_validation.csv").read_bytes()),
            "Input inventory changed during run")
    inspection = rows((root/"dataset_inspection.csv").read_bytes())
    keys = [(r["trial_id"], r["dataset"]) for r in inspection]
    require(len(keys)==len(set(keys)), "Duplicate inspection records")
    manifest = {(r["trial_id"], r["dataset"]): r for r in inspection}
    source = {(r["trial_id"], r["dataset"]): r for r in inventory}
    summaries, candidates = [], []
    for trial in ids:
        for ds, (folder, suffix, col, phases) in SPECS.items():
            r = manifest.get((trial,ds))
            require(r is not None, f"Missing inspection record: {trial}/{ds}")
            path = root/folder/(trial+suffix)
            if r["inspection_status"] not in ("AVAILABLE","REVIEW"):
                summaries.append(dict(trial_id=trial,dataset=ds,phase="",
                    status="UNAVAILABLE",samples=0,minimum="",maximum="",invalid=0,rail=0,near_rail=0))
                continue
            require(r["processing_status"] in ("PASS","WARN") and r["validation_status"] in ("PASS","WARN"),
                    f"Unvalidated output: {trial}/{ds}")
            payload = path.read_bytes()
            require(digest(payload)==r["output_sha256"]==r["source_sha256"]==source[(trial,ds)]["sha256"],
                    f"Baseline/hash mismatch: {trial}/{ds}")
            data = rows(payload)
            require(data and all(x["trial_id"]==trial and x["phase"] in phases for x in data),
                    f"Invalid trial or phase: {trial}/{ds}")
            for phase in phases:
                group = [(i,x) for i,x in enumerate(data) if x["phase"]==phase]
                require(group, f"Missing phase: {trial}/{ds}/{phase}")
                count = dict(INVALID=0, RAIL=0, NEAR_RAIL=0, IN_RANGE=0)
                valid=[]
                for i,x in group:
                    kind,v=classify(x[col],near_fraction)
                    count[kind]+=1
                    if v is not None:
                        valid.append(v)
                    if kind != "IN_RANGE":
                        candidates.append(dict(trial_id=trial,dataset=ds,phase=phase,
                            source_row_index=i,arduino_time_us=x["arduino_time_us"],
                            value=x[col],reason=kind))
                summaries.append(dict(trial_id=trial,dataset=ds,phase=phase,
                    status="INVALID" if count["INVALID"] else "REVIEW" if count["RAIL"]+count["NEAR_RAIL"] else "IN_RANGE",
                    samples=len(group),minimum=min(valid) if valid else "",maximum=max(valid) if valid else "",
                    invalid=count["INVALID"],rail=count["RAIL"],near_rail=count["NEAR_RAIL"]))
    return summaries, candidates

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path)
    p.add_argument("--near-fraction",type=float,default=.025,
                   help="Provisional distance from upper ADC rail; not a deletion threshold")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        checks=[(0,"RAIL"),(16383,"RAIL"),(16384,"INVALID"),(-1,"INVALID"),
                ("NaN","INVALID"),("abc","INVALID"),(490,"IN_RANGE"),(15996,"NEAR_RAIL"),
                (1,"IN_RANGE"),(490.5,"INVALID"),(7200,"IN_RANGE")]
        for val, expected in checks:
            require(classify(val,.025)[0]==expected,f"Test failed: {val}")
        print(f"Self-test PASS | {len(checks)} checks")
        return
    if a.run_dir is None:
        p.error("--run-dir required")
    s,c=audit(a.run_dir,a.near_fraction)
    print(f"ADC inspection only | range 0..{MAX_ADC} | upper near-rail fraction {a.near_fraction:g}")
    for ds in SPECS:
        rr=[r for r in s if r["dataset"]==ds]
        print(f"{ds}: samples={sum(r['samples'] for r in rr)} | invalid={sum(r['invalid'] for r in rr)}"
              f" | rail={sum(r['rail'] for r in rr)} | near_rail={sum(r['near_rail'] for r in rr)}"
              f" | unavailable={sum(r['status']=='UNAVAILABLE' for r in rr)}")
    for r in c:
        print(f"{r['trial_id']}/{r['dataset']}/{r['phase']} row={r['source_row_index']} "
              f"us={r['arduino_time_us']} value={r['value']} {r['reason']}")
    print("No source or output files changed. Review candidates are not deletion decisions.")
    if any(r["invalid"] for r in s):
        raise SystemExit(1)

if __name__=="__main__":
    main()
