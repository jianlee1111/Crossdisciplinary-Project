"""STEP03 orchestration. No training, no implicit fallback, no Robot control."""
import csv, json, math, os, re, sys, uuid, queue, threading, subprocess
from pathlib import Path, PurePosixPath
from collections import deque
from datetime import datetime, timezone
from src.model_loader import ROOT, GROUPS, TARGETS, read_json, digest, require, audit
from src.acquisition.capture import atomic_json

def utc(): return datetime.now(timezone.utc).isoformat()
def verify_kernels():
    manifest=read_json(ROOT/"references/inference_kernel_manifest.json")
    for rel,item in manifest.items():
        p=(ROOT/"src/kernels"/rel).resolve()
        require(p.is_relative_to((ROOT/"src/kernels").resolve()) and digest(p)==item["vendored_sha256"],"Kernel mismatch: "+rel)
    return len(manifest)

class Worker:
    def __init__(self,group,exe):
        self.group=group;self.exe=Path(exe);self.proc=None;self.lines=queue.Queue();self.stderr=deque(maxlen=40)
        self.ready=None
    def start(self):
        if self.proc is not None:return
        require(self.exe.is_file(),"Python executable not found: "+str(self.exe))
        self.proc=subprocess.Popen([str(self.exe),"-u",str(ROOT/"main.py"),"--serve",self.group],cwd=ROOT,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace",
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0) if os.name=="nt" else 0,
            env={**os.environ,"PYTHONIOENCODING":"utf-8"})
        def read_stdout():
            try:
                for line in self.proc.stdout:self.lines.put(line)
            finally:self.lines.put(None)
        def read_stderr():
            for line in self.proc.stderr:self.stderr.append(line.rstrip()[-1000:])
        threading.Thread(target=read_stdout,daemon=True).start()
        threading.Thread(target=read_stderr,daemon=True).start()
        try:
            self.ready=self.receive(120)
            require(self.ready.get("type")=="ready" and self.ready.get("ok") is True and self.ready.get("group")==self.group,
                    "Worker start failed: "+str(self.ready))
        except Exception:
            self.close()
            raise
    def receive(self,timeout):
        try:line=self.lines.get(timeout=timeout)
        except queue.Empty:raise TimeoutError(self.group+" worker timeout")
        if line is None:raise RuntimeError(self.group+" worker ended: "+" | ".join(self.stderr))
        return json.loads(line)
    def predict(self,path,robot,targets,standalone=False):
        self.start()
        rid=uuid.uuid4().hex
        req={"action":"predict","id":rid,"path":str(Path(path).resolve()),"robot":str(Path(robot).resolve()) if robot else None,
             "targets":list(targets),"standalone":standalone}
        try:
            self.proc.stdin.write(json.dumps(req,ensure_ascii=True)+"\n");self.proc.stdin.flush()
            res=self.receive(120)
            require(res.get("type")=="result" and res.get("id")==rid and res.get("ok") is True,
                    "Worker request failed: "+str(res))
            require(set(res["features"])==set(targets) and set(res["predictions"])==set(targets),"Worker target mismatch")
            return res
        except Exception:
            self.close()
            raise
    def close(self):
        p=self.proc
        if p is None:return
        try:
            if p.poll() is None:
                try:p.stdin.write('{"action":"close"}\n');p.stdin.flush()
                except (OSError,ValueError):pass
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=3)
        except Exception:
            try:p.kill();p.wait(timeout=2)
            except Exception:pass
        finally:
            for f in (p.stdin,p.stdout,p.stderr):
                try:f.close()
                except Exception:pass
            self.proc=None;self.ready=None

class Engine:
    def __init__(self,cfg=None,overrides=None):
        self.cfg=cfg or read_json(ROOT/"configs/inference.json")
        self.overrides=overrides or {}
        report=audit()
        require(report["static_ok"],"Static audit failed")
        verify_kernels()
        self.workers={}
    def get(self,group):
        if group not in self.workers:
            path=Path(self.overrides.get(group) or self.cfg["runtime"][group+"_python"]).expanduser()
            if not path.is_absolute():path=ROOT/path
            self.workers[group]=Worker(group,path)
        return self.workers[group]
    def predict_group(self,group,path,robot,targets,standalone=False):
        # Do not retry a broken worker implicitly. Next explicit trial may create a new one.
        try:return self.get(group).predict(path,robot,targets,standalone)
        except Exception:
            if group in self.workers:self.workers.pop(group).close()
            raise
    def close(self):
        for w in self.workers.values():w.close()
        self.workers.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

FILES={"temperature":"temperature/{t}_temperature.csv","material_imu":"material/{t}_material_imu.csv",
       "material_fsr":"material/{t}_material_fsr.csv","stiffness_fsr":"stiffness/{t}_stiffness_fsr.csv","content":"content/{t}_content.csv"}
DEPS={"temperature":("temperature","material_imu","material_fsr"),"material":("material_imu","material_fsr"),
      "content":("content",),"stiffness":("stiffness_fsr","robot"),"weight":("robot",)}
def abstain(reason):return {"status":"ABSTAIN","reason":str(reason)}
def trial_dir(tid,cfg):
    require(re.fullmatch(r"T\d+",tid) is not None,"Use a Trial ID such as T001")
    raw=(ROOT/cfg["output"]["raw_directory"]).resolve()
    path=(raw/tid).resolve()
    require(path.parent==raw and path.is_dir(),"Trial folder missing or redirected")
    return path

def bind(path,rel,h):
    rel=rel.replace("\\","/")
    q=PurePosixPath(rel)
    require(not q.is_absolute() and ".." not in q.parts and ":" not in rel,"Unsafe receipt path")
    f=(path/rel).resolve()
    require(f.is_relative_to(path.resolve()) and f.is_file(),"File missing: "+rel)
    require(digest(f)==h,"SHA256 mismatch: "+rel)
    return f

def inspect_capture(path):
    path=Path(path).resolve();tid=path.name
    ac=read_json(path/"acquisition_receipt.json")
    sen=read_json(ROOT/"configs/sensor_contract.json")
    require(ac.get("trial_id")==tid and ac.get("capture_completed") is True and ac.get("state")=="WAITING_ROBOT",
            "Capture incomplete or wrong Trial ID")
    require(ac.get("protocol_id")==sen["protocol_id"] and ac.get("schedule_sha256")==sen["schedule_sha256"] and
            ac.get("piezo_channel")==sen["piezo_channel"] and ac.get("piezo_placement")==sen["piezo_placement"],
            "Capture protocol or placement mismatch")
    require(math.isclose(float(ac["duration_s"]),float(sen["duration_s"]),abs_tol=1e-8),"Duration mismatch")
    raw_hash={str(k).replace("\\","/"):v for k,v in ac["raw_sha256"].items()}
    bad={};bound={path/"acquisition_receipt.json":digest(path/"acquisition_receipt.json")}
    for d,rel0 in FILES.items():
        rel=rel0.format(t=tid)
        try:
            require(rel in raw_hash,"Sensor not recorded or receipt missing")
            f=bind(path,rel,raw_hash[rel]);bound[f]=raw_hash[rel]
        except Exception as e:bad[d]=str(e)
    robot=None;robinfo=None
    try:
        rp=path/"robot_receipt.json";robinfo=read_json(rp)
        require(robinfo.get("manual_identity_confirmation") is True and robinfo.get("status")=="ROBOT_ACCEPTED",
                "Robot CSV not confirmed")
        rel=robinfo["file"].replace("\\","/")
        require(PurePosixPath(rel).parent.as_posix()=="robot" and rel.lower().endswith(".csv"),"Unexpected Robot path")
        robot=bind(path,rel,robinfo["sha256"])
        require(len(list((path/"robot").glob("*.csv")))==1,"Robot CSV is ambiguous")
        bound[rp]=digest(rp);bound[robot]=robinfo["sha256"]
    except Exception as e:bad["robot"]=str(e);robot=None
    return ac,robinfo,robot,bad,bound

def infer_trial(engine,path):
    path=Path(path).resolve();ac,robinfo,robot,bad,bound=inspect_capture(path)
    outputs={};features={};worker_runtime={}
    for t in TARGETS:
        causes=[f"{d}: {bad[d]}" for d in DEPS[t] if d in bad]
        if causes:outputs[t]=abstain("; ".join(causes))
    for group,group_targets in GROUPS.items():
        targets=[t for t in group_targets if t not in outputs]
        if not targets:continue
        try:
            obj=engine.predict_group(group,path,robot,targets)
            outputs.update(obj["predictions"]);features.update(obj["features"])
            worker_runtime[group]=engine.get(group).ready["runtime"]
        except Exception as e:
            for t in targets:outputs[t]=abstain(f"{group} runtime: {e}")
    # Recheck all sources read: changed input invalidates this run, not merely a warning.
    for f,h in bound.items():require(digest(f)==h,"Input changed during inference: "+str(f))
    for t in TARGETS:
        outputs.setdefault(t,abstain("Unavailable"))
    if outputs["material"]["status"]!="PREDICTED":
        outputs["temperature"]=abstain("MATERIAL_UNAVAILABLE; "+outputs["temperature"].get("reason",""))
    registry=read_json(ROOT/"models/model_registry.json")
    for t in TARGETS:
        outputs[t]["model_sha256"]=registry["targets"][t]["sha256"]
        ct=read_json(ROOT/f"models/{t}/contract.json")
        outputs[t]["research_status"]=ct["status"]
    return {"trial_id":path.name,"time_utc":utc(),"targets":outputs,
            "coverage":sum(v["status"]=="PREDICTED" for v in outputs.values()),
            "deployment_authorized":False,
            "diagnostics":{"source_hashes":{str(f.relative_to(path)):h for f,h in bound.items()},
                "sensor_errors":bad,"features":{t:{k:v for k,v in x.items() if k!="x"} for t,x in features.items()},
                "capture":ac,"robot":robinfo,"worker_runtime":worker_runtime,"physical_synchronization_verified":False},
            "_feature_vectors":{t:x.get("x") for t,x in features.items()}}

def save_result(cfg,report):
    # Unique immutable run directory; never overwrite a prior inference.
    result=(ROOT/cfg["output"]["result_directory"]).resolve()
    result.mkdir(parents=True,exist_ok=True)
    tid=report["trial_id"];require(re.fullmatch(r"T\d+",tid) is not None,"Invalid trial ID")
    parent=result/tid;parent.mkdir(exist_ok=True)
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_"+uuid.uuid4().hex[:8]
    dest=parent/"runs"/run_id;dest.parent.mkdir(exist_ok=True)
    tmp=dest.parent/(".partial_"+run_id);tmp.mkdir()
    result_json={k:v for k,v in report.items() if k not in ("diagnostics","_feature_vectors")}
    result_json["run_id"]=run_id
    atomic_json(tmp/"prediction.json",result_json)
    diag=report["diagnostics"].copy()
    if cfg["output"].get("debug") or cfg["output"].get("save_intermediate"):
        diag["feature_vectors"]=report["_feature_vectors"]
    atomic_json(tmp/"diagnostics.json",diag)
    fields=["trial_id","run_id","time_utc","coverage"]+[c for t in TARGETS for c in (t,t+"_status")]
    row={"trial_id":tid,"run_id":run_id,"time_utc":report["time_utc"],"coverage":report["coverage"]}
    for t in TARGETS:
        v=report["targets"][t]
        row[t]=v.get("label",v.get("value","")) if v["status"]=="PREDICTED" else ""
        row[t+"_status"]=v["status"]
    with (tmp/"prediction.csv").open("x",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow(row)
    tmp.rename(dest)
    if cfg["output"].get("save_summary"):
        lock=result/".summary.lock"
        summary=result/"summary.csv";sp=result/(".summary_"+run_id+".tmp")
        acquired=False
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            acquired=True
            os.close(fd)
            previous=[]
            if summary.exists():
                with summary.open(encoding="utf-8-sig",newline="") as f:
                    r=csv.DictReader(f);require(r.fieldnames==fields,"Existing summary schema mismatch");previous=list(r)
            with sp.open("x",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(previous);w.writerow(row)
            sp.replace(summary)
        except Exception as e:
            report["summary_error"]=str(e)
        finally:
            sp.unlink(missing_ok=True)
            if acquired:lock.unlink(missing_ok=True)
    return dest

def replay_verify(engine):
    root=ROOT/"references/replay_cases"
    mf=read_json(root/"manifest.json")
    for rel,h in mf["raw_sha256"].items():bind(root,rel,h)
    rows=[];maxerr={t:0.0 for t in TARGETS}
    for c in mf["cases"]:
        path=(root/c["path"]).resolve()
        require(path.is_relative_to(root.resolve()),"Invalid archived case")
        robot=path/c["robot"] if c.get("robot") else None
        try:
            obj=engine.predict_group(c["group"],path,robot,list(c["targets"]),c.get("standalone",False))
            for t,ex in c["targets"].items():
                f=obj["features"][t];p=obj["predictions"][t]
                x=f.get("x",[]);y=ex["x"]
                mask_ok=len(x)==len(y) and all((a is None)==(b is None) for a,b in zip(x,y))
                pairs=[(a,b) for a,b in zip(x,y) if a is not None and b is not None]
                ferr=max((abs(a-b) for a,b in pairs),default=0.)
                maxerr[t]=max(maxerr[t],ferr)
                feature_ok=f["status"]=="READY" and mask_ok and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8) for a,b in pairs)
                expected=ex["prediction"]
                prediction_ok=p["status"]=="PREDICTED" and (
                    p["value"]==expected if t in ("material","content","stiffness") else math.isclose(p["value"],expected,rel_tol=1e-8,abs_tol=1e-6))
                rows.append({"case":c["case"],"target":t,"feature_ok":feature_ok,"prediction_ok":prediction_ok,
                             "feature_max_abs_error":ferr,"expected_prediction":expected,"actual_prediction":p.get("value"),
                             "reason":p.get("reason",f.get("reason",""))})
        except Exception as e:
            for t in c["targets"]:rows.append({"case":c["case"],"target":t,"feature_ok":False,"prediction_ok":False,"reason":str(e)})
    for rel,h in mf["raw_sha256"].items():bind(root,rel,h)
    summary={t:{"cases":sum(r["target"]==t for r in rows),
                "feature_pass":sum(r["target"]==t and r["feature_ok"] for r in rows),
                "prediction_pass":sum(r["target"]==t and r["prediction_ok"] for r in rows),
                "feature_max_abs_error":maxerr[t]} for t in TARGETS}
    return {"scope":"ARCHIVED_REPLAY_PARITY_NOT_NEW_ACCURACY","ok":bool(rows) and all(r["feature_ok"] and r["prediction_ok"] for r in rows),
            "targets":summary,"failures":[r for r in rows if not (r["feature_ok"] and r["prediction_ok"])],
            "deployment_authorized":False}
