"""CDP Inference: capture, frozen prediction and archived replay."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from src.model_loader import ROOT, audit, verify_group, read_json, GROUPS

def emit(obj):
    print(json.dumps(obj,ensure_ascii=True,indent=2,allow_nan=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--capture",action="store_true",help="Acquisition-only validation")
    modes.add_argument("--replay",metavar="TRIAL",help="Predict a previously captured and confirmed trial")
    modes.add_argument("--verify-replay",action="store_true",help="Check archived raw-to-prediction parity without Arduino")
    modes.add_argument("--validate-offline",action="store_true",help="STEP04 isolated archived-data integration checks, no hardware")
    modes.add_argument("--offline",action="store_true",help="Open GUI without Arduino; choose a confirmed trial")
    modes.add_argument("--serve",choices=GROUPS,help=argparse.SUPPRESS)
    modes.add_argument("--check",action="store_true",help="Check artifact hashes and schedule, no deserialization")
    modes.add_argument("--verify-models",action="store_true",help="Run model checks in the exact recorded runtimes")
    modes.add_argument("--worker",choices=GROUPS,help=argparse.SUPPRESS)
    p.add_argument("--core-python",help="Absolute path to existing core python.exe")
    p.add_argument("--content-python",help="Absolute path to existing content python.exe")
    a=p.parse_args()
    if a.serve:
        from src.runtime_worker import serve
        return serve(a.serve)
    if a.validate_offline:
        from src.offline_validation import validate
        try:
            report=validate({"core":a.core_python,"content":a.content_python})
            emit(report)
            print("STEP 04 OFFLINE VALIDATION: "+("PASS" if report["ok"] else "FAIL"))
            return 0 if report["ok"] else 2
        except Exception as exc:
            print("Offline validation blocked:",type(exc).__name__,str(exc))
            return 2
    if a.verify_replay or a.replay:
        from src.inference_pipeline import Engine, replay_verify, infer_trial, save_result, trial_dir
        try:
            with Engine(overrides={"core":a.core_python,"content":a.content_python}) as engine:
                if a.verify_replay:
                    report=replay_verify(engine)
                    emit(report)
                    print("STEP 03 ARCHIVED REPLAY: "+("PASS" if report["ok"] else "FAIL"))
                    return 0 if report["ok"] else 2
                report=infer_trial(engine,trial_dir(a.replay,engine.cfg))
                dest=save_result(engine.cfg,report)
                emit({k:v for k,v in report.items() if k not in ("diagnostics","_feature_vectors")})
                print("Saved:",dest)
                return 0 if report["coverage"] else 2
        except Exception as exc:
            print("Inference blocked:",type(exc).__name__,str(exc))
            return 2
    if a.capture or a.offline or not (a.check or a.verify_models or a.worker):
        try:
            import PySide6, pyqtgraph
        except ImportError:
            gui=ROOT/".venv-gui/Scripts/python.exe"
            if gui.is_file() and Path(sys.executable).resolve()!=gui.resolve():
                return subprocess.call([str(gui),str(ROOT/"main.py"),*sys.argv[1:]],cwd=ROOT)
            print("Install GUI environment: .venv-gui with requirements-gui.txt")
            return 2
        from src.gui.main_window import run
        return run(capture_only=a.capture,offline=a.offline)
    if a.worker:
        r=verify_group(a.worker)
        emit(r)
        return 0 if r["ok"] else 2
    r=audit()
    emit(r)
    if not r["static_ok"]:
        print("STATIC CHECK: FAIL")
        return 2
    print("STATIC CHECK: PASS | Deployment authorized: False")
    if a.check:
        try:
            from src.inference_pipeline import verify_kernels
            print(f"STEP03 kernel hash check: {verify_kernels()} files PASS")
        except Exception as exc:
            print("STEP03 kernel hash check failed:",str(exc))
            return 2
        print("Use --verify-replay to check archived raw-to-prediction parity.")
        return 0
    cfg=read_json(ROOT/"configs/inference.json")
    checks={}
    for group,override in (("core",a.core_python),("content",a.content_python)):
        path=Path(override or cfg["runtime"][group+"_python"]).expanduser()
        if not path.is_absolute():
            path=ROOT/path
        if not path.is_file():
            checks[group]={"ok":False,"reason":"Python executable not found: "+str(path)}
            continue
        try:
            proc=subprocess.run([str(path),str(ROOT/"main.py"),"--worker",group],
                                cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=120)
            obj=json.loads(proc.stdout)
            checks[group]=obj
            if proc.returncode!=0:
                checks[group]["ok"]=False
            if proc.stderr.strip():
                checks[group]["stderr"]=proc.stderr[-4000:]
        except (OSError,ValueError,subprocess.TimeoutExpired) as e:
            checks[group]={"ok":False,"reason":str(e)}
    ok=all(checks[k].get("ok") is True for k in GROUPS)
    emit({"model_runtime_check":checks,"ok":ok,"deployment_authorized":False})
    print("STEP 01 MODEL RUNTIME CHECK: "+("PASS" if ok else "BLOCKED"))
    return 0 if ok else 2

if __name__=="__main__":
    raise SystemExit(main())
