"""STEP 01: hash-checked model staging and isolated-runtime verification.
Only load trusted, user-supplied frozen artifacts. No fitting, fallback or capture.
"""
from pathlib import Path
import hashlib
import json
import math
import platform
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("temperature", "material", "content", "stiffness", "weight")
CHOICES = dict(temperature="material", material="rbf_svm", content="new_rf7",
               stiffness="random_forest", weight="joint4")
COUNTS = dict(temperature=9, material=2, content=7, stiffness=12, weight=6)
GROUPS = {"core": ("temperature", "material", "stiffness", "weight"), "content": ("content",)}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def local_versions():
    result = {"python": platform.python_version()}
    for k in ("numpy", "pandas", "scipy", "sklearn", "joblib"):
        try:
            result[k] = version("scikit-learn" if k == "sklearn" else k)
        except PackageNotFoundError:
            result[k] = "NOT_INSTALLED"
    return result

def runtime_diff(expected, actual):
    return {k: {"expected": str(v).split()[0] if k == "python" else v,
                "actual": actual.get(k, "NOT_REPORTED")}
            for k,v in expected.items()
            if actual.get(k) != (str(v).split()[0] if k == "python" else v)}

def inside(root, rel, base=None):
    p = (root / rel).resolve()
    require(p.is_relative_to((root / base).resolve() if base else root), "Unsafe artifact path")
    return p

def audit(root=ROOT):
    root = Path(root).resolve()
    report = dict(stage="STEP01_STAGED", static_ok=False, deployment_ready=False,
                  targets={}, runtime=local_versions(), errors=[])
    try:
        reg = read_json(root / "models/model_registry.json")
        cfg = read_json(root / "configs/inference.json")
        require(reg["schema_version"] == 2 and reg["deployment_authorized"] is False, "Unexpected registry")
        require(set(reg["targets"]) == set(TARGETS), "Unexpected target set")
        require(cfg["models"] == CHOICES, "Model choices changed")
        require(cfg["execution"]["mode"] == "normal" and cfg["execution"]["fallback"] == "abstain", "Invalid execution policy")
        require(cfg["execution"]["continuous"] is True and cfg["execution"]["manual_robot_import"] is True, "Execution config changed")
        require(set(cfg["execution"]["controls"]) == {"enter","button"}, "Control config changed")
        require(cfg["visualization"]["display_all_sensors"] is True and cfg["output"]["save_summary"] is True, "GUI/output config changed")
        require(cfg["acquisition"]["baud_rate"] == 460800 and cfg["acquisition"]["piezo_channel"] == "piezo1"
                and cfg["acquisition"]["sensor_placement_id"] == "POS_V2", "Acquisition config mismatch")
        require(cfg["acquisition"]["schedule"] == "configs/experiment_schedule.json", "Unexpected schedule path")
        for rel,key in (("configs/experiment_schedule.json","schedule_sha256"),
                        ("configs/sensor_contract.json","sensor_contract_sha256"),
                        ("references/model_check_vectors.json","fixtures_sha256")):
            require(digest(root / rel) == reg[key], "SHA256 mismatch: "+rel)
        sc = read_json(root / cfg["acquisition"]["schedule"])
        sen = read_json(root / "configs/sensor_contract.json")
        require(sen["schedule_sha256"] == reg["schedule_sha256"], "Schedule link mismatch")
        phase = {}
        now = 0.
        for st in sc["steps"]:
            duration = float(st["duration"])
            require(math.isfinite(duration) and duration > 0 and st["phase"] not in phase, "Invalid phase")
            phase[st["phase"]] = (now, now+duration)
            now += duration
        require(math.isclose(now,159.8,abs_tol=1e-8), "Unexpected schedule duration")
        require(len(sc["windows"]) == len(sen["windows"]) == 9, "Unexpected window count")
        actual_stream = dict(temperature="T",material_imu="B",material_fsr="A",stiffness_fsr="A",content="C")
        rates = dict(T=4,A=50,B=200,C=500)
        for w,s in zip(sc["windows"],sen["windows"]):
            start,end=phase[w["phase"]]
            a=start+w["start_offset"]
            b=end if w["end_offset"] is None else start+w["end_offset"]
            require(start <= a < b <= end+1e-8, "Invalid window")
            require((s["output"],s["phase"],s["stream"]) ==
                    (w["output"],w["csv_phase"],actual_stream[w["output"]]), "Window routing mismatch")
            require(math.isclose(a,s["start_s"],abs_tol=1e-8) and math.isclose(b,s["end_s"],abs_tol=1e-8)
                    and s["nominal_samples"] == round((b-a)*rates[s["stream"]]), "Window duration/count mismatch")
        vectors=read_json(root/"references/model_check_vectors.json")
        report["schedule"]={"duration_s":round(now,6),"windows":sen["windows"],
                            "source":sen["source"],"robot_synchronized":False}
        report["runtime_differences"]={k:runtime_diff(v,report["runtime"]) for k,v in reg["runtimes"].items()}
        for target in TARGETS:
            item=reg["targets"][target]
            try:
                model=inside(root,item["model"],"models")
                contract=inside(root,item["contract"],"models")
                require(digest(model)==item["sha256"] and digest(contract)==item["contract_sha256"],"SHA256 mismatch")
                ct=read_json(contract)
                cols=ct["input_columns"]
                require(ct["target"]==target and ct["model_sha256"]==item["sha256"],"Contract link mismatch")
                require(len(cols)==COUNTS[target] and len(set(cols))==len(cols),"Feature order/count mismatch")
                require(set(ct["required_columns"]) <= set(cols) and ct["fallback"]=="abstain","Invalid input policy")
                require(item["runtime_group"]==("content" if target=="content" else "core"),"Runtime group mismatch")
                require(not runtime_diff(ct["runtime"],reg["runtimes"][item["runtime_group"]]),"Runtime contract mismatch")
                require(len(vectors[target])>0 and all(len(v["x"])==len(cols) and all(math.isfinite(x) for x in v["x"]) for v in vectors[target]),"Invalid check vectors")
                if target=="temperature":
                    require(ct["routing"]==dict(source="material",expert_labels=[0,1,2],pooled_allowed=False),"Temperature routing mismatch")
                elif target=="weight":
                    require(ct["processing"]["config"]==dict(combo="W2",profile="RAW_MATCHED",algo="ridge",param=1.0,k=6),"Weight contract mismatch")
                elif target=="content":
                    require(ct["acquisition"]["channel"]=="piezo1" and len(vectors[target])==12
                            and all("expected" in v for v in vectors[target]),"Content contract mismatch")
                report["targets"][target]={"status":"HASH_OK","features":len(cols),"runtime_group":item["runtime_group"],
                                            "source_status":ct["status"],"fixture_cases":len(vectors[target])}
            except (OSError, ValueError, KeyError, TypeError) as e:
                report["targets"][target]={"status":"BLOCKED","reason":str(e)}
        report["static_ok"]=all(report["targets"][t]["status"]=="HASH_OK" for t in TARGETS)
    except (OSError, ValueError, KeyError, TypeError) as e:
        report["errors"].append(str(e))
    return report

def load_group(group, root=ROOT):
    """Runtime gate before deserialization. For future shared inference engine."""
    root=Path(root).resolve()
    report=audit(root)
    require(report["static_ok"],"Static audit failed")
    require(group in GROUPS,"Unknown runtime group")
    require(not report["runtime_differences"][group],
            "Runtime mismatch: "+json.dumps(report["runtime_differences"][group]))
    import joblib
    reg=read_json(root/"models/model_registry.json")
    loaded={}
    for t in GROUPS[group]:
        it=reg["targets"][t]
        path=inside(root,it["model"],"models")
        require(digest(path)==it["sha256"],"Model changed since audit")
        ct=read_json(inside(root,it["contract"],"models"))
        obj=joblib.load(path)
        if ct["format"]=="experts_dict":
            require(list(obj["columns"])==ct["input_columns"],"Temperature feature order mismatch")
            require(set(obj["experts"])=={0,1,2},"Temperature expert keys mismatch")
            # Pooled object is present in original archive; never expose/use it.
            pipes={k:obj["experts"][k] for k in (0,1,2)}
        elif ct["format"]=="pipeline_dict":
            key="input_columns" if t=="weight" else "columns"
            require(list(obj[key])==ct["input_columns"],"Bundle feature order mismatch: "+t)
            if t=="weight":
                require(obj["config"]==ct["processing"]["config"],"Weight frozen config mismatch")
            pipes={None:obj["pipeline"]}
        elif ct["format"]=="pipeline":
            pipes={None:obj}
        else:
            raise ValueError("Unknown model format")
        for pipe in pipes.values():
            require(int(pipe.n_features_in_)==len(ct["input_columns"]),"Fitted input width mismatch: "+t)
            if hasattr(pipe,"feature_names_in_"):
                require(list(pipe.feature_names_in_)==ct["input_columns"],"Fitted column order mismatch: "+t)
            if "labels" in ct:
                require({int(k) for k in pipe.classes_}=={int(k) for k in ct["labels"]},"Class mismatch: "+t)
        loaded[t]=(ct,pipes)
    return loaded

def predict_vector(entry, values, material_label=None):
    """Frozen-vector prediction helper, not a raw-data readiness gate."""
    ct,pipes=entry
    if ct["target"]=="temperature":
        if material_label not in (0,1,2) or isinstance(material_label,bool):
            return {"status":"ABSTAIN","reason":"MATERIAL_UNAVAILABLE"}
        pipe=pipes[material_label]
    else:
        pipe=pipes[None]
    import numpy as np
    arr=np.asarray(values,dtype=float)
    if arr.shape!=(len(ct["input_columns"]),):
        return {"status":"ABSTAIN","reason":"FEATURE_SHAPE"}
    required=[ct["input_columns"].index(k) for k in ct["required_columns"]]
    if np.isinf(arr).any() or not np.isfinite(arr[required]).all():
        return {"status":"ABSTAIN","reason":"REQUIRED_FEATURE_INVALID"}
    x=arr.reshape(1,-1)
    if hasattr(pipe,"feature_names_in_"):
        import pandas as pd
        x=pd.DataFrame(x,columns=ct["input_columns"])
    value=float(pipe.predict(x)[0])
    if not math.isfinite(value):
        return {"status":"ABSTAIN","reason":"NONFINITE_PREDICTION"}
    if "labels" in ct:
        require(value.is_integer() and str(int(value)) in ct["labels"],"Unexpected class")
        value=int(value)
    return {"status":"PREDICTED","value":value}

def verify_group(group, root=ROOT):
    """Only executes in the exact recorded runtime. No evaluation or refit."""
    import warnings
    report={"group":group,"runtime":local_versions(),"ok":False,"targets":{}}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded=load_group(group,root)
            vectors=read_json(Path(root)/"references/model_check_vectors.json")
            for t,entry in loaded.items():
                checks=0
                for case in vectors[t]:
                    labels=(0,1,2) if t=="temperature" else (None,)
                    for label in labels:
                        res=predict_vector(entry,case["x"],label)
                        require(res["status"]=="PREDICTED","Check prediction failed: "+t)
                        if "expected" in case:
                            require(res["value"]==case["expected"],"Archived prediction mismatch: "+case["case"])
                        checks+=1
                if t=="temperature":
                    require(predict_vector(entry,vectors[t][0]["x"],None)["status"]=="ABSTAIN","Fallback is not blocked")
                bad=list(vectors[t][0]["x"]);bad[0]=float("nan")
                require(predict_vector(entry,bad,0 if t=="temperature" else None)["status"]=="ABSTAIN","Missing required feature not blocked")
                report["targets"][t]={"status":"PASS","checks":checks,
                    "scope":"ARCHIVED_PREDICTION_PARITY" if t=="content" else "REAL_FEATURE_SMOKE_ONLY",
                    "abstain_check":True}
            report["ok"]=True
    except Exception as e:
        report["error"]=f"{type(e).__name__}: {e}"
    return report
