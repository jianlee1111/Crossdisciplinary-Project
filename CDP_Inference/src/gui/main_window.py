"""Single-window acquisition and frozen inference, with optional offline replay."""
import sys
import math
import threading
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from src.model_loader import ROOT, audit, read_json
from src.acquisition.capture import CaptureSession, inspect_robot, AXES, RATES
from src.inference_pipeline import Engine, infer_trial, save_result, trial_dir

class Window(QtWidgets.QMainWindow):
    prediction_done=QtCore.Signal(object,object)
    def __init__(self,capture_only=False,offline=False):
        super().__init__()
        self.cfg=read_json(ROOT/"configs/inference.json")
        self.contract=read_json(ROOT/"configs/sensor_contract.json")
        self.schedule=read_json(ROOT/"configs/experiment_schedule.json")
        self.capture_only=capture_only;self.offline=offline
        self.engine=None;self.busy=False;self.offline_path=None
        self.prediction_done.connect(self.finish_prediction)
        self.setWindowTitle("CDP Inference | "+("Offline" if offline else "Capture" if capture_only else "Capture & Inference"))
        self.resize(1180,850)
        self.session=None;self.accepted=False;self.state="INITIALIZING";self.notice=""
        self.setStyleSheet("QWidget {background:#111827;color:#e5e7eb;font-size:14px} QPushButton {background:#166534;padding:10px;border-radius:5px} QPushButton:disabled {background:#374151;color:#9ca3af} QProgressBar {border:1px solid #475569;text-align:center} QProgressBar::chunk {background:#0d9488}")
        central=QtWidgets.QWidget();self.setCentralWidget(central);layout=QtWidgets.QVBoxLayout(central)
        title=QtWidgets.QLabel("CDP | Offline Inference" if offline else "CDP | Live Acquisition");title.setStyleSheet("font-size:24px;font-weight:bold");layout.addWidget(title)
        self.info=QtWidgets.QLabel();layout.addWidget(self.info)
        self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,round(self.contract["duration_s"]*10));layout.addWidget(self.progress)
        self.metrics=QtWidgets.QLabel();self.metrics.setWordWrap(True);layout.addWidget(self.metrics)
        grids=QtWidgets.QGridLayout();layout.addLayout(grids,1)
        self.plots={};self.curves={}
        colors=["#60a5fa","#34d399","#fbbf24","#c084fc","#f472b6","#e5e7eb"]
        specs=[("T","Temperature (°C)",("temp_C",)),("A","FSR (ADC)",("fsr",)),
               ("B","IMU Acceleration",("ax","ay","az")),("B","IMU Gyroscope",("gx","gy","gz")),
               ("C","Piezo 1 (ADC)",("piezo1",))]
        for i,(stream,name,axes) in enumerate(specs):
            plot=pg.PlotWidget(background="#0b1220");plot.setTitle(name)
            plot.showGrid(x=True,y=True,alpha=.25);plot.setLabel("bottom","Relative time",units="s")
            plot.setXRange(-float(self.cfg["visualization"]["window_seconds"]),0,padding=0)
            plot.addLegend(offset=(5,5));plot.setClipToView(True)
            grids.addWidget(plot,i//2,i%2,1,2 if i==4 else 1)
            curves=[]
            for j,axis in enumerate(axes):
                c=plot.plot(pen=pg.mkPen(colors[j],width=1.3),name=axis)
                curves.append((AXES[stream].index(axis),c))
            self.plots[i]=(stream,name,plot);self.curves[i]=curves
        self.results=QtWidgets.QGroupBox("Inference result")
        result_layout=QtWidgets.QGridLayout(self.results);self.result_labels={}
        for i,(t,title0) in enumerate((("temperature","Temperature (°C)"),("material","Material"),("content","Content"),("stiffness","Stiffness"),("weight","Weight (g)"))):
            card=QtWidgets.QFrame();card.setStyleSheet("QFrame {background:#1f2937;border-radius:5px}")
            cl=QtWidgets.QVBoxLayout(card);cl.addWidget(QtWidgets.QLabel(title0))
            value=QtWidgets.QLabel("N/A");value.setWordWrap(True);value.setStyleSheet("font-size:22px;font-weight:bold");cl.addWidget(value)
            self.result_labels[t]=value;result_layout.addWidget(card,i//3,i%3)
        layout.addWidget(self.results);self.results.hide()
        self.message=QtWidgets.QLabel();self.message.setWordWrap(True);layout.addWidget(self.message)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.primary=QtWidgets.QPushButton("Initializing");self.primary.clicked.connect(self.action);row.addWidget(self.primary,2)
        self.folder=QtWidgets.QPushButton("Open Robot Folder");self.folder.clicked.connect(self.open_folder);row.addWidget(self.folder)
        self.exit=QtWidgets.QPushButton("Exit");self.exit.clicked.connect(self.close);row.addWidget(self.exit)
        self.primary.setAutoDefault(False)
        self.shortcut=QtGui.QShortcut(QtGui.QKeySequence("Return"),self);self.shortcut.setAutoRepeat(False);self.shortcut.activated.connect(self.action)
        self.enter=QtGui.QShortcut(QtGui.QKeySequence("Enter"),self);self.enter.setAutoRepeat(False);self.enter.activated.connect(self.action)
        self.esc=QtGui.QShortcut(QtGui.QKeySequence("Esc"),self);self.esc.activated.connect(self.close)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh)
        if self.offline:
            self.info.setText("OFFLINE | No Arduino connection")
            self.metrics.setText("Choose a previously captured Trial; archived parity: main.py --verify-replay")
            self.progress.hide()
            for _,_,plot in self.plots.values():plot.hide()
            self.folder.setEnabled(False)
            self.primary.setText("Select Trial (Enter)")
            self.message.setText("Select raw/Txxx with its acquisition receipt and Robot CSV. No hardware is opened.")
        else:
            self.new_session();self.timer.start(max(20,round(1000/self.cfg["visualization"]["refresh_hz"])))
    def new_session(self):
        if self.session and not self.session.close():
            self.notice="Previous serial thread still running. Close and restart.";return
        self.results.hide();self.accepted=False;self.notice="";self.session=CaptureSession(self.cfg,self.contract);self.session.start()
    def open_folder(self):
        if self.offline or self.session is None:return
        snap=self.session.snapshot()
        if snap["path"]:QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(Path(snap["path"])/"robot")))
    def action(self):
        if self.busy:return
        if self.offline:
            raw=ROOT/self.cfg["output"]["raw_directory"]
            ids=sorted(p.name for p in raw.iterdir() if p.is_dir() and (p/"acquisition_receipt.json").is_file()) if raw.is_dir() else []
            if not ids:
                self.message.setText("No recorded trials. Run main.py --verify-replay to test archived real data without Arduino.");return
            tid,ok=QtWidgets.QInputDialog.getItem(self,"Offline Trial","Choose Trial ID",ids,0,False)
            if not ok:return
            try:
                path=trial_dir(tid,self.cfg)
                if not (path/"robot_receipt.json").is_file():
                    if QtWidgets.QMessageBox.question(self,"Confirm Robot file","Confirm that the Robot CSV belongs to "+tid+"?")!=QtWidgets.QMessageBox.StandardButton.Yes:return
                    inspect_robot(path,self.schedule)
                self.start_prediction(path)
            except Exception as e:self.message.setText(str(e))
            return
        snap=self.session.snapshot();state=snap["state"]
        if self.accepted or state=="ERROR":
            self.new_session()
        elif state=="READY":
            self.session.begin()
        elif state=="WAITING_ROBOT":
            try:
                path=Path(snap["path"])
                files=list((path/"robot").glob("*.csv"))
                if len(files)!=1:raise ValueError("Place exactly one Robot CSV in robot/")
                # Enter/click is explicit confirmation of matching run.
                self.notice="Checking Robot CSV..."
                receipt=inspect_robot(path,self.schedule)
                if self.capture_only:
                    self.accepted=True
                    self.notice="Robot accepted. Capture-only mode. "+(" | ".join(receipt["warnings"]) or "Required channels present.")
                else:self.start_prediction(path)
            except Exception as e:self.notice=str(e)
        self.refresh()
    def start_prediction(self,path):
        if self.busy:return
        self.busy=True;self.results.hide()
        self.notice="Running fixed preprocessing and frozen model prediction..."
        self.primary.setEnabled(False);self.folder.setEnabled(False);self.message.setText(self.notice)
        self.info.setText("PREDICTING | "+path.name)
        def work():
            try:
                if self.engine is None:self.engine=Engine(self.cfg)
                report=infer_trial(self.engine,path)
                dest=save_result(self.cfg,report)
                self.prediction_done.emit(report,str(dest))
            except Exception as exc:self.prediction_done.emit(None,f"{type(exc).__name__}: {exc}")
        threading.Thread(target=work,daemon=True).start()
    @QtCore.Slot(object,object)
    def finish_prediction(self,report,dest):
        self.busy=False
        if report is None:
            self.notice="Inference blocked: "+str(dest)
        else:
            for t,label in self.result_labels.items():
                v=report["targets"][t]
                if v["status"]=="PREDICTED":
                    text=v.get("label") or f"{v['value']:.3f}"
                    label.setStyleSheet("font-size:22px;font-weight:bold;color:#86efac")
                    label.setToolTip(str(v.get("research_status","")))
                else:
                    text="ABSTAIN";label.setStyleSheet("font-size:20px;font-weight:bold;color:#fbbf24")
                    label.setToolTip(str(v.get("reason","")))
                label.setText(text)
            self.results.show();self.accepted=True
            self.notice=f"Trial {report['trial_id']} | {report['coverage']}/5 predicted | Saved: {dest}"
            if report.get("summary_error"):self.notice+=" | Summary warning: "+report["summary_error"]
            self.notice+=" | Research inference; deployment not authorized."
            print(self.notice,flush=True)
            for t,v in report["targets"].items():print(t,v.get("label",v.get("value",v.get("reason"))),flush=True)
        if self.offline:
            self.primary.setEnabled(True);self.primary.setText("Select Another Trial (Enter)")
            self.message.setText(self.notice);self.info.setText("OFFLINE | "+("RESULT" if report else "BLOCKED"))
        else:self.refresh()
    def refresh(self):
        if self.offline or self.session is None:return
        snap=self.session.snapshot();state=snap["state"];self.state=state
        elapsed=min(snap["elapsed"],self.contract["duration_s"])
        phase="";t=0
        for st in self.schedule["steps"]:
            end=t+st["duration"]
            if t<=elapsed<end:phase=st["phase"];break
            t=end
        if elapsed>=self.contract["duration_s"]:phase="finished"
        active={w["stream"] for w in self.contract["windows"] if w["start_s"]<=elapsed<w["end_s"]} if state=="ACQUIRING" else set()
        self.info.setText(f"{self.cfg['acquisition']['port']} | {'PREDICTING' if self.busy else state if not self.accepted else ('CAPTURE COMPLETE' if self.capture_only else 'RESULT')} | {Path(snap['path']).name if snap['path'] else 'Next trial'} | {elapsed:.1f}/{self.contract['duration_s']} s | {phase}")
        self.progress.setValue(round(elapsed*10))
        rolling={}
        for k,buf in snap["buffers"].items():
            if len(buf)>1 and buf[-1][0]>buf[0][0]:
                rolling[k]=(len(buf)-1)/(buf[-1][0]-buf[0][0])
        self.metrics.setText("Precheck Hz: "+"  ".join(f"{k} {snap['rates'].get(k,0):.1f}/{v}" for k,v in RATES.items())+
            " | CRC "+str(snap["stats"].get("crc_errors",0))+" | Sequence gaps "+str(snap["stats"].get("sequence_gaps",0))+
            "\nLive Hz: "+"  ".join(f"{k} {rolling.get(k,0):.1f}" for k in RATES)+"\nSaved: "+", ".join(f"{k}={v}" for k,v in snap["saved"].items()))
        latest=max((v[-1][0] for v in snap["buffers"].values() if v),default=0)
        window=self.cfg["visualization"]["window_seconds"]
        for i,(stream,name,plot) in self.plots.items():
            data=[(t,vals) for t,vals in snap["buffers"][stream] if latest-window<=t<=latest]
            plot.setTitle(name+(" | SAVING" if stream in active else " | MONITORING"),color="#4ade80" if stream in active else "#cbd5e1")
            for idx,curve in self.curves[i]:
                xy=[(t-latest,float(v[idx])) for t,v in data if v[idx] is not None and math.isfinite(float(v[idx]))]
                curve.setData([x for x,y in xy],[y for x,y in xy])
        self.folder.setEnabled(state=="WAITING_ROBOT" and not self.busy and not self.accepted)
        self.primary.setEnabled(not self.busy and (self.accepted or state in {"READY","WAITING_ROBOT","ERROR"}))
        if self.busy:
            self.primary.setText("Predicting...");msg=self.notice
        elif self.accepted:
            self.primary.setText("Next Trial (Enter)")
            msg=self.notice
        elif state=="READY":
            self.primary.setText("Start Acquisition (Enter)");msg="Start the robot separately as close as possible to Enter. Confirm POS_V2 Piezo placement."
        elif state=="WAITING_ROBOT":
            self.primary.setText("Confirm matching Robot CSV (Enter)" if self.capture_only else "Import & Predict (Enter)")
            msg=f"Place Robot CSV in {Path(snap['path'])/'robot'} then confirm it belongs to this trial. "+self.notice
        elif state=="ERROR":
            self.primary.setText("Retry / New Trial");msg=snap["error"]
        else:
            self.primary.setText("Recording..." if state in {"STARTING","ACQUIRING"} else "Checking sensors...");msg="Capture-only mode." if self.capture_only else "Capture & frozen inference."
        self.message.setText(msg)
    def closeEvent(self,event):
        if self.busy:
            self.message.setText("Prediction is in progress; close after result or error.")
            event.ignore();return
        if self.session and self.session.snapshot()["state"] in {"STARTING","ACQUIRING"}:
            if QtWidgets.QMessageBox.question(self,"Stop capture?","Incomplete capture will be retained. Stop?")!=QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore();return
        self.timer.stop()
        if self.session and not self.session.close():
            self.timer.start();self.notice="Waiting for serial thread to stop.";event.ignore();return
        if self.engine is not None:self.engine.close()
        event.accept()

def run(capture_only=False,offline=False):
    report=audit()
    if not report["static_ok"]:
        print("Static check failed:",report["errors"],report["targets"]);return 2
    app=QtWidgets.QApplication(sys.argv[:1]);w=Window(capture_only=capture_only,offline=offline);w.show()
    return app.exec()
