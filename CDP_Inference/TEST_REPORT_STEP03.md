# STEP 03 Verification Report

| Target | Actual archived vectors matched | Max absolute feature error |
|---|---:|---:|
| Temperature | 12/12 | 3.552713678800501e-15 |
| Material | 12/12 | 4.440892098500626e-16 |
| Content | 12/12 | 2.842170943040401e-14 |
| Stiffness | 10/10 | 1.4210854715202004e-13 |
| Weight | 20/20 | 7.105427357601002e-15 |

The comparison uses raw CSVs from data(3).zip and data (2).zip and archived
frozen Test, material-temperature and joint-weight evaluation artifacts.
T057/T058 robot-dependent predictions are excluded due to their recorded identity block.

Passed locally:
- Python compilation, static registry/model/config checks and 27 vendor kernel hashes.
- 66 actual archived feature vectors, including all new RF7 Test cases.
- Content integrated-vs-standalone host-clock translation on a test copy of an actual waveform.
- Orchestration with test-only mock estimators; missing IMU blocks Material and Temperature,
  independent models can still predict, no temperature fallback.
- Acquisition and robot receipt checks, input hash mutation detection,
  partial prediction gating and non-overwriting results/summary.
- Incompatible Runtime rejected before model load.
- All 59 STEP02 archive files present; only main.py and src/gui/main_window.py modified
  (the number counts original non-directory entries as applicable).

Not verified here:
- Actual frozen Joblib prediction parity in the exact two recorded Windows Runtime environments.
- Qt STEP03 UI execution, serial stream, hardware collection and manual time alignment.
- Accuracy on new integrated trials after Piezo relocation.

No old fitted model changed. No fitting or new test-based selection performed.
