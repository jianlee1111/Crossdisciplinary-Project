# STEP 04 offline validation

Apply this update on top of STEP03. No new dependencies, model training, model
replacement, or changes to the frozen kernels.

From CDP_Inference in PowerShell:
```
.\.venv-gui\Scripts\python.exe main.py --check
.\.venv-gui\Scripts\python.exe main.py --validate-offline
```

The second command uses the two configured model Python executables. It first
repeats archived parity (66 model cases), then exercises the normal input,
prediction and result-writing code using private temporary fixtures. The core
fixture has no Content signal; the new Content fixture has no core signals.
The fixture receipt is test-only metadata, not evidence of actual acquisition.
The Content test translates the host clock of a temporary copy to P002.
No archived input is altered and no production raw/ or result/ is written.

The eight additional checks cover missing Robot, Robot import, repeat
prediction/worker reuse, the integrated Content clock adapter, IMU hash
tampering and temperature dependency, incomplete acquisition, repeat storage,
and a locked summary. A locked summary retains the committed per-run files and
returns a warning; summary reconciliation is not automatic.

Passing this command is an offline software gate, not deployment approval.
Live GUI, serial throughput, capture phase coverage, actual manual Robot
synchronization, physical Piezo placement and new-object performance still
require actual hardware validation. Core and Content measurements in the
archive are distinct experiments and must not be fused into one object.

Local tests on the development host: compile, static hashes (27 kernels),
14 acquisition unit tests and 8 integration checks with real archived feature
computation and a test-only prediction/worker stand-in passed. Exact model
runtime/PID checks require the user's Windows runtimes. No stand-in is
included in the distributed code.
