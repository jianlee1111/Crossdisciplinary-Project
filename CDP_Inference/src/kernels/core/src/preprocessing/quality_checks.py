"""Sensor input quality gate. No raw edits, filtering or interpolation."""
import csv
from src.kernels.core.src.preprocessing.arduino_clock import ArduinoClock, SUPPORTED
import math
import statistics
from pathlib import Path
from uuid import uuid4

AXES = ('ax', 'ay', 'az', 'gx', 'gy', 'gz')
GRIPPER = ('gripper_position', 'gripper_velocity', 'gripper_effort')
# folder, suffix, phases, time column, physical signals
SPECS = {
    'temperature': ('temperature', '_temperature.csv', ('temp_baseline', 'temp_contact'), 'arduino_time_us', ('temp_C',)),
    'material_imu': ('material', '_material_imu.csv', ('rub_settle', 'rub'), 'arduino_time_us', AXES),
    'material_fsr': ('material', '_material_fsr.csv', ('rub_settle', 'rub'), 'arduino_time_us', ('fsr',)),
    'content': ('content', '_content.csv', ('shake', 'shake_stop'), 'arduino_time_us', ('piezo',)),
    'stiffness': ('stiffness', '_stiffness_combined.csv', ('squeeze',), 'arduino_time_us', ('fsr',) + GRIPPER + ('robot_time_ms', 'time_gap_ms')),
    'weight': ('weight', '_weight_robot.csv', ('regrip_hold', 'lift', 'lift_hold'), 'robot_time_s', GRIPPER),
}


def inspect_input(path, trial_id, dataset):
    """Return (level, reason) findings from untouched source CSV."""
    _, _, phases, clock, signals = SPECS[dataset]
    findings = []
    by_phase = {phase: [] for phase in phases}
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            required = {'trial_id', 'phase', 'time_ms', clock, *signals}
            if len(headers) != len(set(headers)) or required - set(headers):
                raise ValueError(f'Missing/duplicate columns: {sorted(required - set(headers))}')
            if dataset == 'weight' and any(c.startswith(('joint4_', 'joint5_')) for c in headers):
                raise ValueError('Legacy weight columns; regenerate Joint 1 CSV')
            previous_t = previous_ms = None
            previous_phase = -1
            rollover = ArduinoClock() if dataset in SUPPORTED else None
            for line, row in enumerate(reader, 2):
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f'Malformed row {line}')
                if row['trial_id'] != trial_id or row['phase'] not in by_phase:
                    raise ValueError(f'Invalid trial/phase at line {line}')
                phase = row['phase']
                phase_idx = phases.index(phase)
                t = int(row[clock]) if clock == 'arduino_time_us' else float(row[clock])
                ms = float(row['time_ms'])
                if rollover is not None:
                    t = rollover.feed(t, ms)
                values = tuple(float(row[c]) for c in signals)
                if not all(math.isfinite(v) for v in (t, ms, *values)) or min(t, ms) < 0:
                    raise ValueError(f'Invalid numeric value/timestamp at line {line}')
                if previous_t is not None and (t <= previous_t or ms < previous_ms or phase_idx < previous_phase):
                    raise ValueError(f'Backward/duplicate authoritative timestamp or reversed phase at line {line}')
                by_phase[phase].append((t, values))
                previous_t, previous_ms, previous_phase = t, ms, phase_idx
            if rollover is not None and rollover.wraps:
                findings.append(('WARN', f'Arduino uint32 rollover: {rollover.wraps}; derived clock normalized'))
    except (OSError, ValueError, TypeError, OverflowError, csv.Error) as exc:
        return [('FAIL', str(exc))]
    for phase, samples in by_phase.items():
        if len(samples) < 2:
            findings.append(('FAIL', f'{phase}: fewer than 2 samples'))
            continue
        dt = [b[0]-a[0] for a,b in zip(samples, samples[1:])]
        median = statistics.median(dt)
        gaps = sum(d > 3*median for d in dt)
        if gaps:
            findings.append(('WARN', f'{phase}: {gaps} large sampling gaps'))
        if dataset == 'material_imu' and phase == 'rub':
            if len({v for _,v in samples}) == 1:
                findings.append(('FAIL', 'Frozen IMU: all six axes identical throughout rub'))
        elif dataset == 'content' and phase == 'shake':
            if len({v for _,v in samples}) == 1:
                findings.append(('FAIL', 'Flat Piezo: no signal variation throughout shake'))
        elif (dataset, phase) in (('temperature','temp_contact'), ('material_fsr','rub'), ('stiffness','squeeze'), ('weight','lift')):
            # These signals may be constant for physical reasons; warn, do not invent limits.
            for j, name in enumerate(signals):
                if name in ('robot_time_ms','time_gap_ms','gripper_velocity'):
                    continue
                if len({v[j] for _,v in samples}) == 1:
                    findings.append(('WARN', f'{phase}: constant {name}; review signal usefulness'))
    if dataset == 'stiffness':
        samples = by_phase['squeeze']
        gaps = [abs(v[signals.index('time_gap_ms')]) for _, v in samples]
        if any(g > 80 for g in gaps):
            findings.append(('WARN','Robot match gap exceeds 80 ms'))
        times = [v[signals.index('robot_time_ms')] for _,v in samples]
        reused = sum(a == b for a,b in zip(times,times[1:]))
        if reused:
            findings.append(('WARN', f'Reused robot matches: {reused}'))
        if any(b < a for a,b in zip(times,times[1:])):
            findings.append(('FAIL', 'Robot matched timestamps reversed'))
    return findings


def require_input(path, trial_id, dataset):
    findings = inspect_input(path, trial_id, dataset)
    for level, reason in findings:
        print(f'[{level}] {trial_id}/{dataset}: {reason}')
    failures = [reason for level, reason in findings if level == 'FAIL']
    if failures:
        raise ValueError('; '.join(failures))
    return 'WARN' if findings else 'PASS'


def quarantine_processed(processed_root, trial_id, dataset):
    """Move only stale/failed derived output, never raw or metadata."""
    folder, suffix, *_ = SPECS[dataset]
    root = Path(processed_root)
    source = root / folder / f'{trial_id}{suffix}'
    if source.is_file():
        dest = root.parent / 'preprocessing_quarantine' / uuid4().hex / folder / source.name
        dest.parent.mkdir(parents=True, exist_ok=False)
        source.rename(dest)
        print(f'[QUARANTINE] {source} -> {dest}')
        return dest
    return None
