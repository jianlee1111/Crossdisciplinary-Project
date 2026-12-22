"""Offline STEP02 acquisition tests. No hardware or real raw writes."""
import csv
import tempfile
import unittest
from pathlib import Path
from src.model_loader import ROOT, read_json, audit
from .capture import Recorder, Clock, allocate_trial, inspect_robot

CONTRACT=read_json(ROOT/"configs/sensor_contract.json")
SCHEDULE=read_json(ROOT/"configs/experiment_schedule.json")
RATES={"T":4,"A":50,"B":200,"C":500}
VALUES={"T":{"temp_C":22.0,"valid":True},"A":{"fsr":120},
        "B":{"ax":1,"ay":2,"az":3,"gx":4,"gy":5,"gz":6},"C":{"piezo1":1000,"piezo2":1100}}

class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.raw=Path(self.tmp.name)
        self.path=allocate_trial(self.raw)
    def tearDown(self):self.tmp.cleanup()
    def capture(self,path=None,complete=True):
        path=path or self.path
        rec=Recorder(path,0.,0.,CONTRACT)
        events=[]
        for w in CONTRACT["windows"]:
            k=w["stream"]
            for i in range(w["nominal_samples"]):
                events.append((w["start_s"]+(i+.5)/RATES[k],k))
        for t,k in sorted(events):
            rec.accept({"sensor_type":k,"time_us":round(t*1e6),**VALUES[k]},t)
        rec.finish(complete,{})
        return read_json(path/"acquisition_receipt.json")
    def robot(self,path=None,invalid=False):
        path=path or self.path
        f=path/"robot"/"Robot_export.csv"
        with f.open("w",newline="",encoding="utf-8") as h:
            w=csv.writer(h)
            w.writerow(["t_rel","phase","gripper_joint_1_pos","gripper_joint_1_vel","gripper_joint_1_eff","joint4_eff"])
            for t,phase in [(63,"squeeze"),(129,"regrip_hold"),(131,"lift"),(137,"lift_hold")]:
                w.writerow([t,phase,1,2,3,"nan" if invalid else 4])
        return f
    def test_static(self):self.assertTrue(audit()["static_ok"])
    def test_allocate(self):self.assertEqual(allocate_trial(self.raw).name,"T002")
    def test_rollover(self):
        c=Clock();a=c.update(2**32-100);b=c.update(100)
        self.assertAlmostEqual(b-a,.0002,places=6)
        self.assertEqual(c.wraps,1)
    def test_reset(self):
        c=Clock();c.update(10_000_000);c.update(500);self.assertEqual(c.resets,1)
    def test_nominal_capture(self):
        r=self.capture()
        self.assertEqual(sum(r["saved"].values()),8000)
        self.assertEqual(r["state"],"WAITING_ROBOT")
        for w in r["windows"]:self.assertEqual(w["actual_samples"],w["nominal_samples"])
        f=self.path/"content/T001_content.csv"
        with f.open() as h:
            rd=csv.DictReader(h);self.assertEqual(rd.fieldnames,["trial_id","time_ms","arduino_time_us","phase","piezo"]);rows=list(rd)
        self.assertEqual(len(rows),2750);self.assertTrue(all(x["piezo"]=="1000" for x in rows))
    def test_half_open(self):
        rec=Recorder(self.path,0.,0.,CONTRACT)
        for t in [139.299,139.3,142.799,142.8,144.799,144.8]:
            rec.accept({"sensor_type":"C","time_us":round(t*1e6),**VALUES["C"]},t)
        rec.finish(True,{})
        with (self.path/"content/T001_content.csv").open() as h: rows=list(csv.DictReader(h))
        self.assertEqual(len(rows),4)
        self.assertEqual([x["phase"] for x in rows],["shake","shake","shake_stop","shake_stop"])
    def test_robot_ok(self):
        self.capture();self.robot()
        self.assertEqual(inspect_robot(self.path,SCHEDULE)["status"],"ROBOT_ACCEPTED")
    def test_robot_no_file(self):
        self.capture()
        with self.assertRaises(ValueError):inspect_robot(self.path,SCHEDULE)
    def test_robot_duplicate(self):
        self.capture();self.robot();inspect_robot(self.path,SCHEDULE)
        other=allocate_trial(self.raw);self.capture(other);self.robot(other)
        with self.assertRaises(ValueError):inspect_robot(other,SCHEDULE)
    def test_robot_malformed(self):
        self.capture();f=self.robot();f.write_text("bad,header\n1,2\n")
        with self.assertRaises(ValueError):inspect_robot(self.path,SCHEDULE)
    def test_robot_missing_effort(self):
        self.capture();self.robot(invalid=True)
        self.assertTrue(inspect_robot(self.path,SCHEDULE)["warnings"])
    def test_incomplete(self):
        self.capture(complete=False);self.robot()
        with self.assertRaises(ValueError):inspect_robot(self.path,SCHEDULE)
    def test_raw_tamper(self):
        self.capture();self.robot()
        with (self.path/"content/T001_content.csv").open("a") as h:h.write("tampered")
        with self.assertRaises(ValueError):inspect_robot(self.path,SCHEDULE)
    def test_robot_many_files(self):
        self.capture();self.robot();(self.path/"robot"/"second.csv").write_text("a,b\n")
        with self.assertRaises(ValueError):inspect_robot(self.path,SCHEDULE)
if __name__=="__main__":
    unittest.main()
