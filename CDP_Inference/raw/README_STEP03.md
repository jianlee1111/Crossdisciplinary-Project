# CDP Inference STEP 03

## Install
Extract `CDP_Inference_STEP03_Update.zip` into the existing STEP02 project root,
overwriting main.py and src/gui/main_window.py. Keep the existing three environments.
No new pip installation is required if STEP01 and STEP02 passed as previously reported.

## No-Arduino validation (first)
From CDP_Inference in PowerShell:

```powershell
.\.venv-gui\Scripts\python.exe main.py --check
.\.venv-gui\Scripts\python.exe main.py --verify-replay
```

The second command runs the two configured model Python interpreters automatically.
It reads 34 real archived cases (66 target predictions), not a synthetic input,
and compares reconstructed selected features and frozen predictions against archived values.
It never opens a COM port, moves the robot, or writes trial results.
Expected counts: Temperature 12, Material 12, Content 12, Stiffness 10, Weight 20.
T057/T058 have archived robot identity blocks and are excluded from stiffness/weight replay.
Core and new Content archives are separate; their samples are not combined into a fictitious object.
Regression prediction tolerance: absolute 1e-6 and relative 1e-8; class equality is exact.
Feature tolerance: absolute/relative 1e-8 with identical missing-value positions.

`--verify-replay` is a reproducibility check using already evaluated data,
not independent performance validation.

## Later use
```powershell
.\.venv-gui\Scripts\python.exe main.py
.\.venv-gui\Scripts\python.exe main.py --capture
.\.venv-gui\Scripts\python.exe main.py --offline
.\.venv-gui\Scripts\python.exe main.py --replay T001
```

Default mode: Arduino capture, manual Robot CSV confirmation, frozen prediction,
result cards, then Next Trial. `--capture` retains STEP02 acquisition-only mode.
`--offline` never opens Arduino and lets you select an existing raw/Txxx trial.
An acquisition receipt is required; confirm a matching Robot CSV if needed.
`--replay T001` processes an existing sealed trial without GUI or Arduino.
The archived verification fixtures do not masquerade as current captures.

Port and runtime interpreter paths remain in configs/inference.json.
COM16 remains the default. Model workers are loaded on first use and retained
until the GUI is closed. No automatic alternate model or pooled fallback.
Temperature is routed by predicted Material. A missing Material prediction blocks Temperature.
The original material readiness gate requires both IMU and material FSR.
Stiffness uses the original nearest Robot sample rule with 80 ms maximum gap
and zero additional host-clock offset; it does not certify physical synchronization.
Weight uses Joint 4 RAW_MATCHED only.
For integrated Content, the copied host elapsed time is translated by -91800 ms
to match the standalone training QC windows. The raw CSV, Arduino timestamps,
phase durations, waveform, and RF7 calculation are unchanged.

## Output
Each completed inference has a unique `result/Txxx/runs/<run_id>/` directory containing
prediction.json, prediction.csv, diagnostics.json. `result/summary.csv` records runs.
The same trial can be replayed without overwriting prior predictions.
Feature vectors are written only with debug/save_intermediate enabled.
Reference preprocessing for Temperature, Material and Stiffness uses automatically
removed temporary CSVs to reproduce original rounding; no intermediate files are
permanently kept in the project during normal inference.

## Validation status
STEP03 implementation staged. Actual archived raw-to-feature parity passed locally
with 66/66 target vectors. Local model package versions differ from trained versions,
so frozen model deserialization/prediction parity is pending Windows --verify-replay.
Mock estimators were used only in internal orchestration tests.
New GUI execution and actual Arduino/Robot operation are pending STEP04.
Research status remains exploratory for Temperature, Content and Weight.
No deployment approval, model fitting, model parameter changes or new accuracy claims.
