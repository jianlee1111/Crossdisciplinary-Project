"""STEP02 acquisition only. Arduino clock alignment follows the research collector.
GUI is a consumer of bounded display snapshots, never the recorder.
"""
import csv
import hashlib
import json
import math
import re
import threading
import time
from collections import Counter, deque
from pathlib import Path
from datetime import datetime, timezone
from src.model_loader import ROOT, read_json, digest
from .csv_writer import CSVWriter

RATES = {"A":50,"B":200,"C":500,"T":4}
AXES = {"A":("fsr",),"B":("ax","ay","az","gx","gy","gz"),
        "C":("piezo1","piezo2"),"T":("temp_C",)}
MOD = 2**32

def utc():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def allocate_trial(raw):
    raw=Path(raw); raw.mkdir(parents=True,exist_ok=True)
    ids=[int(x.name[1:]) for x in raw.iterdir() if re.fullmatch(r"T\d+",x.name)]
    n=max(ids,default=0)+1
    while True:
        path=raw/f"T{n:03d}"
        try:
            path.mkdir()
            break
        except FileExistsError:
            n+=1
    (path/"robot").mkdir()
    return path

class Clock:
    def __init__(self):
        self.last=None; self.wraps=0; self.resets=0
    def update(self, raw):
        if self.last is not None and raw<self.last:
            back=self.last-raw
            if back>MOD//2: self.wraps+=1
            elif back>2_000_000: self.resets+=1; self.wraps=0
        self.last=raw
        return (raw+self.wraps*MOD)/1e6

class Recorder:
    def __init__(self, path, start, offset, contract, initial_stats=None):
        self.path=Path(path);self.start=start;self.offset=offset
        self.contract=contract;self.writer=CSVWriter(self.path.name,raw_dir=self.path)
        self.phase_counts=Counter();self.received=Counter()
        self.begin_stats=initial_stats or {};self.started=utc();self.done=False
        self.windows=contract["windows"];self.invalid_temp=0
        self.stats_latest={}
        self.write_receipt("ACQUIRING",{})
    def write_receipt(self,state,extra):
        atomic_json(self.path/"acquisition_receipt.json",{
            "trial_id":self.path.name,"state":state,"protocol_id":self.contract["protocol_id"],
            "schedule_sha256":self.contract["schedule_sha256"],"duration_s":self.contract["duration_s"],
            "piezo_channel":self.contract["piezo_channel"],"piezo_placement":self.contract["piezo_placement"],
            "clock_basis":"arduino_unwrapped_plus_minimum_pc_arrival_offset",
            "robot_synchronized":False,"started_utc":self.started,**extra})
    def accept(self,data,unwrapped_s):
        elapsed=unwrapped_s+self.offset-self.start
        stream=data["sensor_type"]
        if stream not in RATES or not 0<=elapsed<self.contract["duration_s"]: return
        self.received[stream]+=1
        for output in self.writer.write_sensor_data(data,elapsed):
            for w in self.windows:
                if w["output"]==output and w["stream"]==stream and w["start_s"]<=elapsed<w["end_s"]:
                    self.phase_counts[(output,w["phase"])]+=1
    def finish(self,complete,stats,reason="",clock_resets=0,latest=None):
        if self.done: return
        self.done=True
        try: self.writer.close()
        except Exception as e: complete=False; reason=f"CSV close: {e}"
        coverage=[]
        for w in self.windows:
            count=self.phase_counts[(w["output"],w["phase"])]
            nominal=w["nominal_samples"]
            coverage.append({**w,"actual_samples":count,"coverage":count/nominal,
                "status":"PASS" if count==nominal else "WARN" if .95<=count/nominal<=1.05 else "REVIEW"})
        errors={k:int(stats.get(k,0))-int(self.begin_stats.get(k,0)) for k in ("crc_errors","sequence_gaps","resync_bytes")}
        if clock_resets: complete=False; reason=reason or "Arduino clock reset during capture"
        raw_files={str(f.relative_to(self.path)):digest(f) for f in sorted(self.path.rglob("*.csv"))}
        self.write_receipt("WAITING_ROBOT" if complete else "INCOMPLETE",{
            "finished_utc":utc(),"capture_completed":complete,"reason":reason,
            "received":dict(self.received),"saved":self.writer.get_counts(),
            "invalid_temperature_skipped":self.writer.invalid_temperature_skipped,
            "windows":coverage,"decoder_delta":errors,"clock_resets":clock_resets,
            "latest_firmware_stats":latest or {},"raw_sha256":raw_files,
            "quality_policy":"Counts are diagnostics only; model-specific gating is STEP03."})
        return complete

class CaptureSession:
    """Single owner thread for serial and disk; GUI never waits on serial reads."""
    def __init__(self,cfg,contract):
        ac=cfg["acquisition"];vis=cfg["visualization"]
        if not isinstance(ac["port"],str) or not ac["port"].strip():
            raise ValueError("Arduino port is empty")
        if not 1<=float(ac["precheck_seconds"])<=60:
            raise ValueError("precheck_seconds must be 1 to 60")
        if not 1<=float(vis["window_seconds"])<=30 or not 1<=float(vis["refresh_hz"])<=50:
            raise ValueError("Invalid waveform window or refresh rate")
        self.cfg=cfg;self.contract=contract;self.lock=threading.Lock()
        self.stop=threading.Event();self.state="INITIALIZING";self.error=""
        self.counts=Counter();self.buffers={k:deque(maxlen=math.ceil(cfg["visualization"]["window_seconds"]*v*1.25)+8) for k,v in RATES.items()}
        self.latest={};self.stats={};self.clock=Clock();self.best=None;self.record=None
        self.request=False;self.path=None;self.start_at=None;self.finished_at=None;self.saved={};self.precheck_rates={}
        self.worker=threading.Thread(target=self._run,daemon=True)
    def start(self): self.worker.start()
    def begin(self):
        with self.lock:
            if self.state!="READY" or self.request: return False
            self.request=True
            self.start_at=time.perf_counter()
            self.state="STARTING"
            return True
    def snapshot(self):
        with self.lock:
            return {"state":self.state,"error":self.error,"path":str(self.path) if self.path else "",
                    "elapsed":max(0,(self.finished_at or time.perf_counter())-self.start_at) if self.start_at else 0,
                    "buffers":{k:list(v) for k,v in self.buffers.items()},
                    "counts":dict(self.counts),"saved":dict(self.saved),"stats":dict(self.stats),
                    "rates":dict(self.precheck_rates)}
    def close(self):
        self.stop.set()
        if self.worker.is_alive(): self.worker.join(timeout=4)
        return not self.worker.is_alive()
    def _run(self):
        conn=None; last_stats=0.;initial=None; prestart=None; resets=0
        try:
            from .arduino_serial import connect_arduino,read_sensor_data,get_receiver_stats
            ac=self.cfg["acquisition"]
            conn=connect_arduino(ac["port"],ac["baud_rate"])
            prestart=time.perf_counter()
            while not self.stop.is_set():
                now=time.perf_counter()
                with self.lock: requested=self.request; start_at=self.start_at
                if requested and self.record is None:
                    if self.best is None: raise RuntimeError("No clock anchor")
                    path=allocate_trial(ROOT/self.cfg["output"]["raw_directory"])
                    self.record=Recorder(path,start_at,self.best,self.contract,get_receiver_stats(conn))
                    resets=self.clock.resets
                    with self.lock: self.path=path;self.state="ACQUIRING";self.request=False
                if self.record and now>=self.record.start+self.contract["duration_s"]+.3:
                    ok=self.record.finish(True,get_receiver_stats(conn),clock_resets=self.clock.resets-resets,latest=self.latest)
                    with self.lock:
                        self.saved=self.record.writer.get_counts()
                        self.finished_at=now
                        self.stats=get_receiver_stats(conn)
                        self.state="WAITING_ROBOT" if ok else "ERROR"
                        if not ok:self.error="Capture incomplete; see receipt."
                    break
                data=read_sensor_data(conn)
                if data is not None:
                    k=data["sensor_type"];previous_resets=self.clock.resets;t=self.clock.update(data["time_us"])
                    if self.clock.resets!=previous_resets and self.record is None:self.best=None
                    if k in RATES:
                        offset=data["receive_time_s"]-t
                        if self.record is None and (self.best is None or offset<self.best): self.best=offset
                        with self.lock:
                            self.counts[k]+=1
                            self.buffers[k].append((t,tuple(data.get(a) for a in AXES[k])))
                        if self.record:
                            self.record.accept(data,t)
                    elif k in {"S","D","E"}:
                        key=str(data.get("stream","?")) if k=="S" else k
                        self.latest[key]={x:v for x,v in data.items() if isinstance(v,(str,int,float,bool,type(None)))}
                if now-last_stats>=.25:
                    stats=get_receiver_stats(conn)
                    with self.lock:
                        self.stats=stats
                        if self.record:self.saved=self.record.writer.get_counts()
                    last_stats=now
                if self.record is None and now-prestart>=ac["precheck_seconds"]:
                    with self.lock:
                        if self.state=="INITIALIZING":
                            self.precheck_rates={k:self.counts[k]/max(now-prestart,.01) for k in RATES}
                            missing=[k for k in RATES if not self.counts[k]]
                            if missing: raise RuntimeError("Missing sensor streams: "+", ".join(missing))
                            self.state="READY"
        except Exception as e:
            with self.lock:self.error=f"{type(e).__name__}: {e}";self.state="ERROR";self.finished_at=time.perf_counter()
        finally:
            if self.record and not self.record.done:
                try:self.record.finish(False,get_receiver_stats(conn) if conn else {},self.error or "User stopped",self.clock.resets-resets,self.latest)
                except Exception as e:
                    with self.lock:self.error+=f"; receipt: {e}"
            if conn:
                try:conn.close()
                except Exception:pass

def inspect_robot(path, schedule):
    path=Path(path)
    files=sorted((path/"robot").glob("*.csv"))
    if len(files)!=1: raise ValueError("Place exactly one Robot CSV in robot/ (found %d)"%len(files))
    f=files[0];before=f.stat(); sha=digest(f)
    required={"t_rel","phase"}
    phases={"squeeze","regrip_hold","lift","lift_hold"}
    counts=Counter();valid=Counter();last=None;phase_last=-1
    ordered=[x["phase"] for x in schedule["steps"]]
    with f.open(encoding="utf-8-sig",newline="") as fh:
        r=csv.DictReader(fh)
        headers=r.fieldnames or []
        if not required.issubset(headers) or len(headers)!=len(set(headers)):raise ValueError("Invalid Robot CSV header: t_rel, phase required")
        for row in r:
            if None in row or any(v is None for v in row.values()):raise ValueError("Malformed Robot CSV row")
            phase=row["phase"].strip()
            if phase not in phases:continue
            try:t=float(row["t_rel"])
            except ValueError:raise ValueError("Invalid Robot t_rel")
            if not math.isfinite(t) or t<0 or (last is not None and t<=last):raise ValueError("Robot timestamp not finite/increasing")
            idx=ordered.index(phase)
            if idx<phase_last:raise ValueError("Robot phase order invalid")
            last=t;phase_last=idx;counts[phase]+=1
            cols=["gripper_joint_1_pos","gripper_joint_1_vel","gripper_joint_1_eff"] if phase=="squeeze" else ["joint4_eff"]
            try:
                if all(math.isfinite(float(row[c])) for c in cols):valid[phase]+=1
            except (ValueError,KeyError,TypeError):pass
    after=f.stat()
    if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns or sha!=digest(f):raise ValueError("Robot file changed during read; wait for copy to complete")
    if not counts:raise ValueError("No required Robot phases")
    for other in path.parent.glob("T*/robot_receipt.json"):
        if other.parent!=path and read_json(other).get("sha256")==sha:raise ValueError("Robot CSV duplicates a previous trial")
    receipt=read_json(path/"acquisition_receipt.json")
    if receipt.get("state")!="WAITING_ROBOT" or not receipt.get("capture_completed"):raise ValueError("Capture is not complete")
    for rel,h in receipt["raw_sha256"].items():
        if digest(path/rel)!=h:raise ValueError("Arduino raw file changed: "+rel)
    result={"file":str(f.relative_to(path)),"sha256":sha,"imported_utc":utc(),"manual_identity_confirmation":True,
            "robot_synchronized":False,"phase_counts":dict(counts),"finite_required_channel_counts":dict(valid),
            "status":"ROBOT_ACCEPTED","warnings":[f"{k}: {valid[k]}/{counts[k]} finite required channel rows" for k in sorted(phases) if counts[k]==0 or valid[k]!=counts[k]],
            "prediction_authorized":False}
    atomic_json(path/"robot_receipt.json",result)
    return result
