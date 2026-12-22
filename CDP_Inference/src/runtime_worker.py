"""Private JSON-lines worker. One frozen model load per runtime process."""
import contextlib, sys, json, traceback, warnings
from pathlib import Path
from src.model_loader import ROOT, GROUPS, load_group, predict_vector, read_json, local_versions
from src.inference_features import core_features, content_features

def process_request(group, loaded, req):
    from src.model_loader import require
    targets=tuple(req["targets"])
    require(len(set(targets))==len(targets) and set(targets)<=set(GROUPS[group]),"Unexpected target request")
    path=Path(req["path"])
    standalone=bool(req.get("standalone",False))
    require(not standalone or group=="content","Standalone content mode only")
    features=core_features(path,req.get("robot"),targets) if group=="core" else content_features(path,standalone)
    predictions={}
    # Routing must use predicted material, not a label or metadata.
    for t in ("material","temperature","content","stiffness","weight"):
        if t not in targets:continue
        f=features[t]
        if f["status"]!="READY":
            predictions[t]={"status":"ABSTAIN","reason":f["reason"]}
            continue
        if t=="temperature" and predictions.get("material",{}).get("status")!="PREDICTED":
            predictions[t]={"status":"ABSTAIN","reason":"MATERIAL_UNAVAILABLE"}
            continue
        try:
            res=predict_vector(loaded[t],f["x"],predictions["material"]["value"] if t=="temperature" else None)
            if t=="temperature" and res["status"]=="PREDICTED":res["material_route"]=predictions["material"]["value"]
            if res["status"]=="PREDICTED":
                ct=loaded[t][0]
                if "labels" in ct:res["label"]=ct["labels"][str(res["value"])]
                if "unit" in ct:res["unit"]=ct["unit"]
            predictions[t]=res
        except Exception as exc:
            predictions[t]={"status":"ABSTAIN","reason":f"{type(exc).__name__}: {exc}"}
    return {"features":features,"predictions":predictions}

def serve(group):
    # Never let original reference print output contaminate the protocol.
    output=sys.stdout
    def send(x):
        print(json.dumps(x,ensure_ascii=True,allow_nan=False),file=output,flush=True)
    try:
        from src.inference_pipeline import verify_kernels
        verify_kernels()
        with contextlib.redirect_stdout(sys.stderr),warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded=load_group(group)
        send({"type":"ready","ok":True,"group":group,"runtime":local_versions()})
    except Exception as exc:
        send({"type":"ready","ok":False,"group":group,"reason":f"{type(exc).__name__}: {exc}"})
        return 2
    for line in sys.stdin:
        req={}
        try:
            req=json.loads(line)
            if req.get("action")=="close":return 0
            if req.get("action")!="predict":raise ValueError("Unknown worker action")
            with contextlib.redirect_stdout(sys.stderr):
                result=process_request(group,loaded,req)
            send({"type":"result","id":req["id"],"ok":True,**result})
        except Exception as exc:
            send({"type":"result","id":req.get("id"),"ok":False,"reason":f"{type(exc).__name__}: {exc}"})
    return 0
