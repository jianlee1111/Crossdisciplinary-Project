"""Frozen raw-to-feature computation. Core and Content run in isolated processes."""
from pathlib import Path
import csv, math, tempfile, contextlib, io
from src.model_loader import ROOT, read_json, require

FILES = {
    "temperature": ("temperature","temperature"), "material_imu": ("material","material_imu"),
    "material_fsr": ("material","material_fsr"), "stiffness_fsr": ("stiffness","stiffness_fsr"),
    "content": ("content","content")
}
def raw_path(path, dataset):
    folder, suffix = FILES[dataset]
    return Path(path)/folder/f"{Path(path).name}_{suffix}.csv"

def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        r=csv.DictReader(f)
        require(r.fieldnames and len(r.fieldnames)==len(set(r.fieldnames)), "Missing or duplicate CSV fields")
        rows=list(r)
    require(rows and all(None not in x and all(v is not None for v in x.values()) for x in rows),"Empty or malformed CSV")
    return rows

def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def ordered(target, values, diagnostics=None):
    ct=read_json(ROOT/f"models/{target}/contract.json")
    x=[]
    for k in ct["input_columns"]:
        v=values.get(k)
        x.append(float(v) if v is not None and math.isfinite(float(v)) else None)
    missing=[k for k in ct["required_columns"] if x[ct["input_columns"].index(k)] is None]
    return {"status":"ABSTAIN" if missing else "READY","reason":"Missing required features: "+", ".join(missing) if missing else "",
            "columns":ct["input_columns"],"x":x,"diagnostics":diagnostics or {}}

def checked(target, fn):
    buf=io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            values, diagnostics=fn()
        return ordered(target,values,diagnostics)
    except Exception as exc:
        return {"status":"ABSTAIN","reason":f"{type(exc).__name__}: {exc}","diagnostics":{"reference_log":buf.getvalue()[-2000:]}}

def phase_windows(rows, output, tid, standalone=False):
    contract=read_json(ROOT/"configs/sensor_contract.json")
    ww=[w for w in contract["windows"] if w["output"]==output]
    expected=[w["phase"] for w in ww]
    require(list(dict.fromkeys(r["phase"] for r in rows))==expected,"Missing/reversed phase")
    require(all(r["trial_id"]==tid for r in rows),"Trial mismatch")
    offset=91800 if standalone else 0
    for w in ww:
        a=[r for r in rows if r["phase"]==w["phase"]]
        lo=round(w["start_s"]*1000)-offset; hi=round(w["end_s"]*1000)-offset
        require(all(lo<=int(r["time_ms"])<=hi for r in a),"Sample outside frozen phase window")
        require(len(a)>=2,"Insufficient samples")
    return {w["phase"]:sum(r["phase"]==w["phase"] for r in rows) for w in ww}

def core_features(path, robot_path, targets=("temperature","material","stiffness","weight")):
    import numpy as np
    from src.kernels.core.configs import signal_config as sc, feature_config as fc
    from src.kernels.core.src.preprocessing import temperature as tp, material as mp, stiffness as sp, robot_csv_importer as ri, quality_checks as qc
    from src.kernels.core.src.signal_processing import common as sig, validate_signals as vs, alternative_core as ac
    from src.kernels.core.src.feature_extraction import common as cm
    from src.kernels.core.src.feature_extraction.time_axis import phase_microseconds
    path=Path(path);tid=path.name
    cfg=sc.resolve_config()
    fcfg=fc.resolve_config({"profile":"domain_development","feature_set":"extended"})
    require(cfg["profile"]=="baseline" and not any(op["enabled"] for d in cfg["datasets"].values() for op in d.values()),"Baseline profile changed")
    def read(d):
        f=raw_path(path,d); rows=csv_rows(f); phase_windows(rows,d,tid);return rows
    def validate_adc(rows,col):
        require(not any(ac.classify(float(r[col]),.025)[0]=="INVALID" for r in rows),"Invalid 14-bit ADC")
    def phases(dataset, rows):
        spec=sc.DATASETS[dataset]
        t=np.array([float(r[spec["timestamp"]]) for r in rows])/spec["timestamp_divisor"]
        p=np.array([r["phase"] for r in rows])
        cols=set(spec["measured_columns"])|set(spec["derived_columns"])
        if dataset=="stiffness": cols|={"time_gap_ms","robot_time_ms"}
        vals={c:np.array([float(r[c]) if str(r[c]).strip() else np.nan for r in rows]) for c in cols}
        source=sig.SourceDataset(dataset,tid,t,p,{c:vals[c] for c in spec["measured_columns"]},Path("."),tuple(rows[0]),rows)
        # The research baseline is pass-through. Replay checks derived columns and source clocks.
        result,headers,expected=vs.replay(source,cfg)
        require(not result.requires_rebuild_derived and expected==rows,"Unexpected baseline transform")
        if dataset=="stiffness":
            from src.kernels.core.src.signal_processing.stiffness import matching_report
            match=matching_report(source)
            require(not any(match[k] for k in ("over_limit_matches","backward_robot_matches","match_gap_mismatches")),"Invalid robot matches")
        readiness={r["phase"]:r for r in vs.readiness(t,p,result,cfg)}
        out={}
        for ph,a,b in sig.phase_segments(p,spec["phases"]):
            rr=readiness[ph]
            out[ph]=cm.build_phase(trial_id=tid,dataset=dataset,phase=ph,t=t[a:b],
                relative=phase_microseconds([r[spec["timestamp"]] for r in rows[a:b]]) if dataset=="temperature" else None,
                columns={c:v[a:b] for c,v in vals.items()},rows=np.arange(a,b),segments=result.segment_id[a:b],
                generated=result.generated[a:b],interpolated=np.zeros(b-a,bool),fft_status=rr["fft_grid_status"],
                fft_reasons=rr["fft_review_reasons"],review=["Upstream time-domain review"] if rr["time_domain_status"]=="REVIEW" else [],
                gap_factor=fcfg["diagnostics"]["gap_factor"])
        return out
    def eval_selected(target,loaded):
        wanted=read_json(ROOT/f"models/{target}/contract.json")["input_columns"]
        values={}; diag={}
        for f in fc.selected_features(fcfg,target):
            k=fc.feature_key(f).split(".",1)[1]
            if k in wanted:
                rr=cm.evaluate(tid,f,loaded,fcfg)
                values[k]=rr.value;diag[k]={"status":rr.status,"reason":rr.reason}
        require(set(values)==set(wanted),"Frozen feature registry mismatch")
        return values,diag
    def robot_rows(phases, columns):
        require(robot_path is not None,"Robot CSV missing or unconfirmed")
        rows=csv_rows(robot_path)
        t=np.array([float(r["t_rel"]) for r in rows])
        require(len(t)>1 and np.isfinite(t).all() and t[0]>=0 and np.all(np.diff(t)>0),"Invalid Robot clock")
        rows=[r for r in rows if r["phase"].strip() in phases]
        require(list(dict.fromkeys(r["phase"].strip() for r in rows))==list(phases),"Missing/reversed Robot phases")
        for ph in phases:
            sub=[r for r in rows if r["phase"].strip()==ph]
            require(len(sub)>=2,"Insufficient Robot phase samples")
        require(all(math.isfinite(float(r[c])) for r in rows for c in columns),"Invalid Robot channels")
        return rows
    with tempfile.TemporaryDirectory(prefix="cdp_feature_") as scratch:
        tmp=Path(scratch)
        def temperature():
            rows=read("temperature")
            tp.RAW_DIR=path/"temperature";tp.PROCESSED_DIR=tmp/"temperature"
            rows=tp.preprocess_temperature(tid)
            # Match serialized processed representation, including decimal rounding.
            rows=csv_rows(tp.PROCESSED_DIR/f"{tid}_temperature.csv")
            return eval_selected("temperature",{"temperature":phases("temperature",rows)})
        def material():
            loaded={};rr={}
            for d,ss in (("material_imu","imu"),("material_fsr","fsr")):
                rows=read(d)
                if ss=="fsr":validate_adc(rows,"fsr")
                qc.require_input(raw_path(path,d),tid,d)
                mp.RAW_DIR=path/"material";mp.PROCESSED_DIR=tmp/"material"
                mp.preprocess_material_sensor(tid,ss,input_checked=True)
                rr[d]=csv_rows(mp.PROCESSED_DIR/f"{tid}_{d}.csv")
                loaded[d]=phases(d,rr[d])
            for ph in ("rub_settle","rub"):
                a,b=[loaded[d][ph].absolute_time for d in ("material_imu","material_fsr")]
                require(min(a[-1],b[-1])>max(a[0],b[0]),"Material sensor pair does not overlap")
            values,diag=ac.imu_time(rr["material_imu"])
            return values,diag
        def stiffness():
            rows=read("stiffness_fsr");validate_adc(rows,"fsr")
            rrows=robot_rows(("squeeze",),("gripper_joint_1_pos","gripper_joint_1_vel","gripper_joint_1_eff"))
            rr=[dict(trial_id=tid,time_ms=round(float(r["t_rel"])*1000),robot_time_s=float(r["t_rel"]),phase="squeeze",
                     gripper_position=float(r["gripper_joint_1_pos"]),gripper_velocity=float(r["gripper_joint_1_vel"]),gripper_effort=float(r["gripper_joint_1_eff"])) for r in rrows]
            fs=ri.read_fsr_csv(raw_path(path,"stiffness_fsr"),tid)
            combined,unmatched=ri.combine_stiffness(fs,rr,80.0)
            require(unmatched==0,"Incomplete stiffness matching (80 ms limit)")
            sp.RAW_DIR=tmp/"combined";sp.PROCESSED_DIR=tmp/"stiffness"
            write_rows(sp.RAW_DIR/f"{tid}_stiffness_combined.csv",combined)
            sp.preprocess_stiffness(tid)
            rows=csv_rows(sp.PROCESSED_DIR/f"{tid}_stiffness_combined.csv")
            values,diag=eval_selected("stiffness",{"stiffness":phases("stiffness",rows)})
            diag["alignment"]={"offset_ms":0,"max_abs_gap_ms":max(abs(float(r["time_gap_ms"])) for r in rows),"physical_synchronization_verified":False}
            return values,diag
        def weight():
            rr=robot_rows(("regrip_hold","lift","lift_hold"),("joint4_eff",))
            rr=[dict(phase=r["phase"].strip(),robot_time_s=float(r["t_rel"]),gripper_effort=float(r["joint4_eff"])) for r in rr]
            vals,cov=ac.weight_features(rr)
            cov["support_threshold_used"]=0.8
            cov["demo_relaxation_used"]=False
            if not cov["smoothing_support_valid"]:
                # Only relax the observed gap-related support risk, not phase
                # presence, raw counts, clock integrity or model features.
                nominal={"regrip_hold":100,"lift":300,"lift_hold":150}
                counts={k:sum(x["phase"]==k for x in rr) for k in nominal}
                require(all(counts[k]>=0.9*nominal[k] for k in nominal),
                        "Insufficient Robot phase samples for relaxed Weight support (90% nominal)")
                require(all(cov[k]>=0.75 for k in nominal),
                        "Insufficient RAW_MATCHED support (75% absolute floor)")
                vals,cov=ac.weight_features(rr,min_support=0.75)
                cov.update(support_threshold_used=0.75,demo_relaxation_used=True,
                           quality_status="WARN",quality_reason="Relaxed Weight support; exploratory demo prediction",
                           nominal_phase_samples=nominal,actual_phase_samples=counts)
            require(cov["smoothing_support_valid"],"Insufficient RAW_MATCHED support")
            return {"joint4_"+k.removeprefix("gripper_"):v for k,v in vals["WEIGHT_RAW_MATCHED"].items()},cov
        return {t:checked(t,{"temperature":temperature,"material":material,"stiffness":stiffness,"weight":weight}[t]) for t in targets}

def content_features(path, standalone=False):
    from src.kernels.content.src.preprocessing.content import preprocess
    from src.kernels.content.src.feature_extraction.content_math import extract
    path=Path(path);tid=path.name
    def content():
        rows=csv_rows(raw_path(path,"content"));phase_windows(rows,"content",tid,standalone)
        # The new-content QC uses 47.5s/51s/53s. Translate ONLY the copied host clock
        # for the integrated protocol; physical Arduino timestamp and waveform stay unchanged.
        corrections=[]
        if not standalone:
            # The capture writer can round a valid last sample to the exact
            # integer-ms end boundary. The frozen training QC is half-open.
            # Do not relax phase_windows, Arduino clock, or waveform checks.
            host_ms=[int(r["time_ms"]) for r in rows]
            require(all(a<=b for a,b in zip(host_ms,host_ms[1:])),
                    "Invalid clock before Content host-clock translation")
            rows=[dict(r,time_ms=str(t-91800)) for r,t in zip(rows,host_ms)]
            ends={"shake":51000,"shake_stop":53000}
            for i,r in enumerate(rows):
                end=ends[r["phase"]]
                if int(r["time_ms"])==end:
                    require(i+1==len(rows) or rows[i+1]["phase"]!=r["phase"],
                            "Repeated or non-terminal Content phase endpoint")
                    r["time_ms"]=str(end-1)
                    corrections.append({"phase":r["phase"],"row_index":i,
                                        "original_host_ms":host_ms[i],
                                        "translated_host_ms":end,
                                        "adjusted_host_ms":end-1})
        rules=read_json(ROOT/"references/content/configs/content_research.json")
        d,audit=preprocess(rows,tid,{"sample_hz":500},rules)
        require(not any(a["status"]=="BLOCKED" for a in audit),"Content QC blocked: "+str(audit))
        views,diag,errors=extract(d,rules,only="reference_rf7")
        require("reference_rf7" in views,"RF7 unavailable: "+str(errors))
        return views["reference_rf7"],{"quality":audit,"spectrum":diag,"host_clock_shift_ms":0 if standalone else -91800,
                                         "host_clock_boundary_corrections":corrections}
    return {"content":checked("content",content)}
