
# ============================================================
# CDP - Temperature Data Preprocessing
#
# Raw:       data/raw/temperature/{trial_id}_temperature.csv
# Processed: data/processed/temperature/{trial_id}_temperature.csv
#
# Baseline mean -> T0_C
# Relative phase time / contact time / delta_temp_C
# Raw measurements and row ordering are preserved exactly.
# No interpolation and no fixed sample rate required.
# ============================================================

import argparse
import csv
import math
import os
import re
import statistics
import tempfile
from pathlib import Path
from src.kernels.core.src.preprocessing.arduino_clock import normalize_rows, RAW_CLOCK_COLUMN

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / 'data' / 'raw' / 'temperature'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed' / 'temperature'

REQUIRED_COLUMNS = [
    'trial_id', 'time_ms', 'arduino_time_us', 'phase', 'temp_C'
]
NEW_COLUMNS = [
    'time_in_phase_s', 'contact_time_s', 'T0_C', 'delta_temp_C'
]
PHASE_ORDER = ('temp_baseline', 'temp_contact')
VALID_PHASES = set(PHASE_ORDER)


def check_trial_id(trial_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', str(trial_id)):
        raise ValueError('Invalid Trial ID')
    return str(trial_id)


def load_temperature_data(trial_id):
    """Load raw data, preserving original CSV values for validation."""
    trial_id = check_trial_id(trial_id)
    path = RAW_DIR / f'{trial_id}_temperature.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Raw Temperature CSV not found: {path}')

    rows = []
    with path.open('r', newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        if not headers or len(headers) != len(set(headers)):
            raise ValueError('Missing or duplicated CSV headers')
        missing = set(REQUIRED_COLUMNS) - set(headers)
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}')
        for line, record in enumerate(reader, start=2):
            if None in record or any(v is None for v in record.values()):
                raise ValueError(f'Malformed CSV row at line {line}')
            if record['trial_id'] != trial_id:
                raise ValueError(f'Trial ID mismatch at line {line}')
            if record['phase'] not in VALID_PHASES:
                raise ValueError(f'Invalid phase at line {line}: {record["phase"]}')
            try:
                t_ms = int(record['time_ms'])
                t_us = int(record['arduino_time_us'])
                temp = float(record['temp_C'])
            except (ValueError, TypeError) as error:
                raise ValueError(f'Invalid numeric value at line {line}') from error
            if not math.isfinite(temp):
                raise ValueError(f'Nonfinite temperature at line {line}')
            rows.append(dict(record))

    if not rows:
        raise ValueError('Temperature CSV has no samples')

    rows, wraps = normalize_rows(rows)
    if wraps:
        print(f'[WARN] Arduino uint32 rollover: {wraps}; original clock retained in {RAW_CLOCK_COLUMN}')

    phase_numbers = {p: i for i, p in enumerate(PHASE_ORDER)}
    last_ms = None
    last_us = None
    last_phase = -1
    for index, row in enumerate(rows, start=2):
        t_ms = int(row['time_ms'])
        t_us = int(row['arduino_time_us'])
        phase_index = phase_numbers[row['phase']]
        if last_ms is not None and t_ms <= last_ms:
            raise ValueError(f'Duplicate/backward time_ms at line {index}')
        if last_us is not None and t_us <= last_us:
            raise ValueError(f'Duplicate/backward arduino_time_us at line {index}')
        if phase_index < last_phase:
            raise ValueError(f'Temperature phase order reversed at line {index}')
        last_ms, last_us, last_phase = t_ms, t_us, phase_index

    found = {row['phase'] for row in rows}
    if found != VALID_PHASES:
        raise ValueError(f'Missing temperature phases: {sorted(VALID_PHASES - found)}')
    return rows


def calculate_sampling_info(rows):
    """Estimate per-phase Hz from Arduino timestamps, ignoring phase boundaries."""
    result = {}
    for phase in PHASE_ORDER:
        stamps = [int(row['arduino_time_us']) for row in rows if row['phase'] == phase]
        if len(stamps) < 2:
            result[phase] = None
            continue
        intervals = [b - a for a, b in zip(stamps, stamps[1:])]
        median_us = statistics.median(intervals)
        if median_us <= 0:
            raise ValueError(f'Invalid timestamp interval in {phase}')
        result[phase] = 1_000_000 / median_us
        gaps = sum(dt > 3 * median_us for dt in intervals)
        if gaps:
            print(f'[WARN] {phase}: {gaps} large sampling gaps')
    return result


def save_processed_csv(path, fields, rows):
    """Write complete output to a temporary file, then replace processed output.

    Only processed files may be replaced. Raw CSV files are never touched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', newline='', encoding='utf-8-sig',
            dir=path.parent, prefix=f'.{path.stem}_', suffix='.tmp',
            delete=False
        ) as file:
            temporary_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction='raise')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def preprocess_temperature(trial_id):
    """Preprocess one trial; compatible with src.preprocessing.run_all."""
    trial_id = check_trial_id(trial_id)
    print(f'\n=== Temperature Preprocessing: {trial_id} ===')
    raw_path = RAW_DIR / f'{trial_id}_temperature.csv'
    rows = load_temperature_data(trial_id)
    baseline = [row for row in rows if row['phase'] == 'temp_baseline']
    contact = [row for row in rows if row['phase'] == 'temp_contact']

    t0 = statistics.mean(float(row['temp_C']) for row in baseline)
    starts = {
        'temp_baseline': int(baseline[0]['arduino_time_us']),
        'temp_contact': int(contact[0]['arduino_time_us'])
    }
    processed = []
    for row in rows:
        phase = row['phase']
        phase_time = (int(row['arduino_time_us']) - starts[phase]) / 1_000_000
        delta = float(row['temp_C']) - t0
        processed.append({
            **row,
            'time_in_phase_s': round(phase_time, 6),
            'contact_time_s': round(phase_time, 6) if phase == 'temp_contact' else '',
            'T0_C': round(t0, 6),
            'delta_temp_C': round(delta, 6)
        })

    rates = calculate_sampling_info(rows)
    print(f'Baseline Samples: {len(baseline)}')
    print(f'Contact Samples : {len(contact)}')
    print(f'Baseline T0     : {t0:.4f} C')
    for phase, rate in rates.items():
        print(f'{phase}: {rate:.2f} Hz' if rate is not None else f'{phase}: N/A')

    # Keep additional raw columns, if present, for processed-data preservation checks.
    with raw_path.open('r', newline='', encoding='utf-8-sig') as file:
        original_fields = csv.DictReader(file).fieldnames or []
    if RAW_CLOCK_COLUMN in rows[0]:
        original_fields.append(RAW_CLOCK_COLUMN)
    output_fields = list(original_fields) + [
        field for field in NEW_COLUMNS if field not in original_fields
    ]
    output = PROCESSED_DIR / f'{trial_id}_temperature.csv'
    save_processed_csv(output, output_fields, processed)
    print(f'[PASS] Processed Temperature CSV saved: {output}')
    print(f'Total Samples: {len(processed)}')
    return processed


def preprocess_all_temperature():
    """Run independently for every Raw Temperature Trial."""
    files = sorted(RAW_DIR.glob('*_temperature.csv'))
    result = {'success': [], 'failed': []}
    if not files:
        print('[WARN] No Temperature CSV files found')
        return result
    for path in files:
        trial_id = path.name.removesuffix('_temperature.csv')
        try:
            preprocess_temperature(trial_id)
            result['success'].append(trial_id)
        except (ValueError, TypeError, FileNotFoundError, OSError, csv.Error) as error:
            result['failed'].append((trial_id, str(error)))
            print(f'[FAIL] {trial_id}: {type(error).__name__}: {error}')
    print('\n=== Temperature Batch Summary ===')
    print(f"Success: {len(result['success'])}")
    print(f"Failed : {len(result['failed'])}")
    return result


def main():
    parser = argparse.ArgumentParser(description='CDP Temperature Preprocessing')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--trial', type=str, default=None, help='Specific Trial ID')
    group.add_argument('--all', action='store_true', help='Process all Temperature Trials')
    args = parser.parse_args()
    if args.all:
        preprocess_all_temperature()
    elif args.trial is not None:
        if args.trial.lower() == 'all':
            preprocess_all_temperature()
        else:
            preprocess_temperature(args.trial)
    else:
        print('\n=== CDP Temperature Preprocessing ===')
        while True:
            answer = input('Trial ID (ex. T001 / all): ').strip()
            if answer.lower() == 'all':
                preprocess_all_temperature()
                return
            try:
                check_trial_id(answer)
            except ValueError:
                print('Invalid Trial ID. Try again.')
                continue
            preprocess_temperature(answer)
            return


if __name__ == '__main__':
    main()
