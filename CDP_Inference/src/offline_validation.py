"""STEP04 offline integration checks. Archived measurements only, in temporary fixtures.
Never creates a production acquisition receipt or writes to user raw/result.
The fixture receipts are test harness metadata, not proof of a new physical capture.
"""
import copy
import csv
import math
import shutil
import tempfile
import time
from pathlib import Path
from src.model_loader import ROOT, TARGETS, digest, read_json, require
from src.acquisition.capture import atomic_json, inspect_robot
from src.inference_pipeline import Engine, bind, infer_trial, save_result, replay_verify, FILES

def same(t, result, expected):
    return result["status"]=="PREDICTED" and (
        result["value"]==expected if t in ("material","content","stiffness")
        else math.isclose(result["value"],expected,rel_tol=1e-8,abs_tol=1e-6))

def fixture(path, case, archive, sensor):
    """Make a private partial fixture. Never assert physical provenance."""
    source=archive/case["path"]
    shutil.copytree(source,path)
    (path/"robot").mkdir(exist_ok=True)
    # Content archive contains real new-placement data. Only shift host timestamps
    # in the test COPY to exercise the integrated schedule adapter.
    if case.get("standalone"):
        f=path/FILES["content"].format(t=path.name)
        with f.open(encoding="utf-8-sig",newline="") as h:
            r=csv.DictReader(h); fields=r.fieldnames; rows=list(r)
        for row in rows:row["time_ms"]=str(int(row["time_ms"])+91800)
        with f.open("w",encoding="utf-8",newline="") as h:
            w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
    raw={}
    for rel0 in FILES.values():
        rel=rel0.format(t=path.name)
        if (path/rel).is_file():raw[rel]=digest(path/rel)
    atomic_json(path/"acquisition_receipt.json",{
        "fixture_only":True,"trial_id":path.name,"state":"WAITING_ROBOT",
        "capture_completed":True,"protocol_id":sensor["protocol_id"],
        "schedule_sha256":sensor["schedule_sha256"],"piezo_channel":sensor["piezo_channel"],
        "piezo_placement":sensor["piezo_placement"],"duration_s":sensor["duration_s"],
        "robot_synchronized":False,"raw_sha256":raw})
    return path

def exercise(engine, cfg, archive, manifest, scratch):
    checks={}; timings={}
    def run(name,fn):
        started=time.perf_counter()
        try:
            detail=fn()
            checks[name]={"ok":True,"detail":detail}
        except Exception as e:
            checks[name]={"ok":False,"reason":f"{type(e).__name__}: {e}"}
        timings[name]=round(time.perf_counter()-started,4)
    sensor=read_json(ROOT/"configs/sensor_contract.json")
    schedule=read_json(ROOT/"configs/experiment_schedule.json")
    core=next(c for c in manifest["cases"] if c["group"]=="core" and set(c["targets"])==set(TARGETS)-{"content"})
    content=next(c for c in manifest["cases"] if c.get("standalone") and c["group"]=="content")
    cp=fixture(scratch/"core"/Path(core["path"]).name,core,archive,sensor)
    pp=fixture(scratch/"content"/Path(content["path"]).name,content,archive,sensor)
    def predict_expected(path, case, expect):
        r=infer_trial(engine,path)
        actual={t for t,v in r["targets"].items() if v["status"]=="PREDICTED"}
        require(actual==set(expect),f"Unexpected predicted targets: {actual}; {r['targets']}")
        for t in expect:
            require(same(t,r["targets"][t],case["targets"][t]["prediction"]),f"Prediction mismatch: {t}")
        return r
    def no_robot():
        r=predict_expected(cp,core,("temperature","material"))
        require("robot" in r["diagnostics"]["sensor_errors"],"Missing Robot error")
        return "Temperature/Material predict; Content/Stiffness/Weight abstain."
    run("missing_robot_partial_prediction",no_robot)
    def robot_import():
        r=inspect_robot(cp,schedule)
        require(r["status"]=="ROBOT_ACCEPTED","Robot not accepted")
        return "Archived Robot file accepted in isolated test fixture; no physical identity claim."
    run("robot_import",robot_import)
    results=[]
    def repeat():
        r=predict_expected(cp,core,tuple(core["targets"]))
        w=engine.get("core");pid=w.proc.pid
        r2=predict_expected(cp,core,tuple(core["targets"]))
        require(engine.get("core").proc.pid==pid,"Worker restarted")
        results.extend((r,r2))
        return {"worker_reused":True,"predicted_targets":4,"content":"ABSTAIN (no new-placement data in this trial)"}
    run("core_repeat_and_worker_reuse",repeat)
    def content_adapter():
        r=predict_expected(pp,content,("content",))
        x=r["_feature_vectors"]["content"];y=content["targets"]["content"]["x"]
        require(len(x)==len(y) and all(math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8) for a,b in zip(x,y)),"Shifted Content feature mismatch")
        return "Real new-placement waveform, shifted test copy only; seven features and prediction reproduce."
    run("content_integrated_clock_adapter",content_adapter)
    def tamper_imu():
        f=cp/FILES["material_imu"].format(t=cp.name);old=f.read_bytes()
        try:
            f.write_bytes(old+b"\\n")
            r=predict_expected(cp,core,("stiffness","weight"))
            require("material_imu" in r["diagnostics"]["sensor_errors"],"Tamper not recorded")
            require("MATERIAL_UNAVAILABLE" in r["targets"]["temperature"]["reason"],"Temperature did not abstain with Material")
        finally:f.write_bytes(old)
        return "IMU hash error blocks Material and Temperature only (Content absent)."
    run("tamper_and_material_dependency",tamper_imu)
    def incomplete():
        f=cp/"acquisition_receipt.json";old=f.read_bytes()
        try:
            r=read_json(f);r["capture_completed"]=False;atomic_json(f,r)
            try:infer_trial(engine,cp)
            except ValueError as exc:
                require("Capture incomplete" in str(exc),"Unexpected error: "+str(exc))
            else:raise AssertionError("Incomplete capture accepted")
        finally:f.write_bytes(old)
        return "Incomplete capture rejected."
    run("incomplete_capture_blocked",incomplete)
    out_cfg=copy.deepcopy(cfg)
    out_cfg["output"]["result_directory"]=str(scratch/"results")
    out_cfg["output"]["save_summary"]=True
    def save():
        require(len(results)==2,"Repeat prerequisite failed")
        a,b=[save_result(out_cfg,r) for r in results]
        require(a!=b and all((p/"prediction.json").is_file() and (p/"diagnostics.json").is_file() and (p/"prediction.csv").is_file() for p in (a,b)),"Result files missing")
        with (scratch/"results/summary.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
        require(len(rows)==2 and rows[0]["run_id"]!=rows[1]["run_id"],"Summary duplication or overwrite")
        return "Two separate run folders and two summary rows."
    run("repeat_result_storage",save)
    def lock():
        require(len(results)==2,"Repeat prerequisite failed")
        loc=scratch/"results";summary=loc/"summary.csv"
        before=summary.read_bytes();flag=loc/".summary.lock";flag.write_text("test lock")
        try:
            report=copy.deepcopy(results[0])
            dest=save_result(out_cfg,report)
            require(dest.is_dir() and report.get("summary_error") and flag.exists() and summary.read_bytes()==before,"Summary lock mishandled")
        finally:flag.unlink(missing_ok=True)
        return "A summary lock preserves the committed run and produces a warning."
    run("summary_lock_preserves_result",lock)
    return checks,timings

def validate(overrides=None):
    archive=ROOT/"references/replay_cases"
    manifest=read_json(archive/"manifest.json")
    for rel,h in manifest["raw_sha256"].items():bind(archive,rel,h)
    cfg=read_json(ROOT/"configs/inference.json")
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="cdp_step04_") as scratch:
        with Engine(cfg,overrides=overrides) as engine:
            parity=replay_verify(engine)
            checks,timings=exercise(engine,cfg,archive,manifest,Path(scratch))
    for rel,h in manifest["raw_sha256"].items():bind(archive,rel,h)
    return {"scope":"ARCHIVED_OFFLINE_INTEGRATION_NOT_NEW_PHYSICAL_ACCURACY",
            "ok":parity["ok"] and all(c["ok"] for c in checks.values()),
            "archived_parity":parity,"integration_checks":checks,"elapsed_seconds":round(time.perf_counter()-started,3),
            "integration_seconds":timings,"hardware_verified":False,"deployment_authorized":False}
