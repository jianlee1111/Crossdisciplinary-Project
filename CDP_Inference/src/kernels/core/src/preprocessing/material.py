
# ============================================================
# CDP - Material Data Preprocessing
#
# Inputs:
#   data/raw/material/{trial_id}_material_imu.csv
#   data/raw/material/{trial_id}_material_fsr.csv
#
# Outputs:
#   data/processed/material/{trial_id}_material_imu.csv
#   data/processed/material/{trial_id}_material_fsr.csv
#
# rub_settle mean baseline -> corrected signals.
# IMU acceleration magnitude is calculated after axis correction.
# Raw columns/values and timestamps are preserved; no interpolation.
# No fixed sample count or sample rate required.
# ============================================================

import argparse
import csv
import math
import os
import re
import statistics
import tempfile
from pathlib import Path

from src.kernels.core.src.preprocessing.quality_checks import require_input, quarantine_processed

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / 'data' / 'raw' / 'material'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed' / 'material'

PHASE_ORDER = ('rub_settle', 'rub')
VALID_PHASES = set(PHASE_ORDER)

COMMON_COLUMNS = [
    'trial_id', 'time_ms', 'arduino_time_us', 'phase'
]

IMU_COLUMNS = [
    'ax', 'ay', 'az', 'gx', 'gy', 'gz'
]

FSR_COLUMNS = ['fsr']

IMU_OUTPUT_COLUMNS = (
    COMMON_COLUMNS + IMU_COLUMNS +
    ['time_in_phase_s', 'rub_time_s'] +
    [f'{axis}_baseline' for axis in IMU_COLUMNS] +
    [f'{axis}_corrected' for axis in IMU_COLUMNS] +
    ['acc_corrected_magnitude']
)

FSR_OUTPUT_COLUMNS = (
    COMMON_COLUMNS + FSR_COLUMNS +
    [
        'time_in_phase_s',
        'rub_time_s',
        'fsr_baseline',
        'fsr_corrected'
    ]
)


# ============================================================
# 1. Trial ID
# ============================================================

def check_trial_id(trial_id):
    trial_id = str(trial_id)

    if not re.fullmatch(r'[A-Za-z0-9_-]+', trial_id):
        raise ValueError(
            'Invalid Trial ID: use letters, numbers, _ or -'
        )

    return trial_id


# ============================================================
# 2. Load and Validate Raw CSV
# ============================================================

def load_material_data(trial_id, sensor_name, signals):
    """
    Validate input while preserving original CSV values.
    """

    trial_id = check_trial_id(trial_id)

    if sensor_name not in ('imu', 'fsr'):
        raise ValueError('sensor_name must be imu or fsr')

    path = (
        RAW_DIR
        / f'{trial_id}_material_{sensor_name}.csv'
    )

    if not path.is_file():
        raise FileNotFoundError(
            f'Raw CSV not found: {path}'
        )

    rows = []

    with path.open(
        'r', newline='', encoding='utf-8-sig'
    ) as f:

        reader = csv.DictReader(f)
        headers = reader.fieldnames or []

        if not headers or len(headers) != len(set(headers)):
            raise ValueError(
                f'{sensor_name}: missing/duplicate CSV headers'
            )

        missing = (
            set(COMMON_COLUMNS + signals) - set(headers)
        )

        if missing:
            raise ValueError(
                f'{sensor_name}: missing columns {sorted(missing)}'
            )

        for line_no, record in enumerate(reader, 2):

            if None in record or any(
                v is None for v in record.values()
            ):
                raise ValueError(
                    f'{sensor_name}: malformed row at line {line_no}'
                )

            if record['trial_id'] != trial_id:
                raise ValueError(
                    f'{sensor_name}: trial_id mismatch '
                    f'at line {line_no}'
                )

            if record['phase'] not in VALID_PHASES:
                raise ValueError(
                    f'{sensor_name}: invalid phase '
                    f'at line {line_no}'
                )

            try:
                t_ms = int(record['time_ms'])
                t_us = int(record['arduino_time_us'])

                if t_ms < 0 or t_us < 0:
                    raise ValueError('negative timestamp')

                for signal in signals:
                    if not math.isfinite(
                        float(record[signal])
                    ):
                        raise ValueError(
                            f'nonfinite {signal}'
                        )

            except (
                ValueError, TypeError, OverflowError
            ) as exc:
                raise ValueError(
                    f'{sensor_name}: invalid numeric '
                    f'row {line_no}: {exc}'
                ) from exc

            rows.append(dict(record))

    if not rows:
        raise ValueError(
            f'{sensor_name}: empty CSV'
        )

    # --------------------------------------------------------
    # Timestamp and Phase Order Validation
    # --------------------------------------------------------

    previous_ms = None
    previous_us = None
    previous_phase_index = -1
    seen = set()

    for line_no, row in enumerate(rows, 2):

        time_ms = int(row['time_ms'])
        time_us = int(row['arduino_time_us'])
        phase_index = PHASE_ORDER.index(row['phase'])

        if (
            previous_ms is not None
            and time_ms < previous_ms
        ):
            raise ValueError(
                f'{sensor_name}: backward time_ms '
                f'at line {line_no}'
            )

        if (
            previous_us is not None
            and time_us <= previous_us
        ):
            raise ValueError(
                f'{sensor_name}: non-increasing '
                f'arduino_time_us at line {line_no}'
            )

        if phase_index < previous_phase_index:
            raise ValueError(
                f'{sensor_name}: phase order reversed '
                f'at line {line_no}'
            )

        seen.add(row['phase'])

        previous_ms = time_ms
        previous_us = time_us
        previous_phase_index = phase_index

    if seen != VALID_PHASES:
        raise ValueError(
            f'{sensor_name}: missing phases '
            f'{sorted(VALID_PHASES - seen)}'
        )

    return rows


# ============================================================
# 3. Sampling Information
# ============================================================

def calculate_sampling_info(rows, sensor_name):
    """
    Calculate sampling frequency for each phase.
    Exclude the transition between different phases.
    """

    result = {}

    for phase in PHASE_ORDER:

        stamps = [
            int(row['arduino_time_us'])
            for row in rows
            if row['phase'] == phase
        ]

        if len(stamps) < 2:
            result[phase] = None
            continue

        intervals = [
            b - a
            for a, b in zip(stamps, stamps[1:])
        ]

        median_us = statistics.median(intervals)

        if median_us <= 0:
            raise ValueError(
                f'{sensor_name}/{phase}: '
                'invalid sample interval'
            )

        result[phase] = 1_000_000.0 / median_us

        large_gaps = sum(
            dt > 3 * median_us
            for dt in intervals
        )

        if large_gaps:
            print(
                f'[WARN] {sensor_name}/{phase}: '
                f'{large_gaps} large sampling gaps'
            )

    return result


# ============================================================
# 4. Preprocess One Sensor
# ============================================================

def preprocess_sensor(trial_id, sensor_name, signals):

    rows = load_material_data(
        trial_id, sensor_name, signals
    )

    settle = [
        row for row in rows
        if row['phase'] == 'rub_settle'
    ]

    rub = [
        row for row in rows
        if row['phase'] == 'rub'
    ]

    print(f'\n--- {sensor_name.upper()} ---')
    print(f'Baseline Samples: {len(settle)}')
    print(f'Rub Samples     : {len(rub)}')

    if len(settle) < 5:
        print(
            '[WARN] Fewer than 5 baseline samples'
        )

    # --------------------------------------------------------
    # Baseline Mean
    # --------------------------------------------------------

    baselines = {
        signal: statistics.mean(
            float(row[signal])
            for row in settle
        )
        for signal in signals
    }

    for signal in signals:
        print(
            f'{signal} Baseline: '
            f'{baselines[signal]:.6f}'
        )

    # --------------------------------------------------------
    # Relative Time
    # --------------------------------------------------------

    phase_starts = {
        'rub_settle': int(
            settle[0]['arduino_time_us']
        ),
        'rub': int(
            rub[0]['arduino_time_us']
        )
    }

    processed_rows = []

    for row in rows:

        phase = row['phase']

        elapsed = (
            int(row['arduino_time_us'])
            - phase_starts[phase]
        ) / 1_000_000.0

        new_row = dict(row)

        new_row['time_in_phase_s'] = round(
            elapsed, 6
        )

        new_row['rub_time_s'] = (
            round(elapsed, 6)
            if phase == 'rub'
            else ''
        )

        # ----------------------------------------------------
        # Baseline Correction
        # ----------------------------------------------------

        for signal in signals:

            base = baselines[signal]

            new_row[f'{signal}_baseline'] = round(
                base, 6
            )

            new_row[f'{signal}_corrected'] = round(
                float(row[signal]) - base, 6
            )

        # ----------------------------------------------------
        # Corrected Acceleration Magnitude
        # ----------------------------------------------------

        if sensor_name == 'imu':

            magnitude = math.sqrt(
                sum(
                    (
                        float(row[axis])
                        - baselines[axis]
                    ) ** 2
                    for axis in ('ax', 'ay', 'az')
                )
            )

            new_row[
                'acc_corrected_magnitude'
            ] = round(magnitude, 6)

        processed_rows.append(new_row)

    # --------------------------------------------------------
    # Sampling Rate
    # --------------------------------------------------------

    sampling_info = calculate_sampling_info(
        rows, sensor_name
    )

    for phase, hz in sampling_info.items():

        if hz is None:
            print(
                f'{sensor_name}/{phase}: N/A'
            )
        else:
            print(
                f'{sensor_name}/{phase}: '
                f'{hz:.2f} Hz'
            )

    return processed_rows


# ============================================================
# 5. Safe CSV Writing
# ============================================================

def _prepare_temp_csv(output_path, columns, rows):

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            newline='',
            encoding='utf-8-sig',
            dir=output_path.parent,
            prefix=f'.{output_path.stem}_',
            suffix='.tmp',
            delete=False
        ) as f:

            temp_path = Path(f.name)

            writer = csv.DictWriter(
                f,
                fieldnames=columns,
                extrasaction='raise'
            )

            writer.writeheader()
            writer.writerows(rows)

        return temp_path

    except Exception:

        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        raise


def save_processed_data(
    trial_id, sensor_name, rows, output_columns
):
    """
    Save processed CSV without modifying Raw CSV.
    """

    trial_id = check_trial_id(trial_id)

    raw_path = (
        RAW_DIR
        / f'{trial_id}_material_{sensor_name}.csv'
    )

    with raw_path.open(
        'r', newline='', encoding='utf-8-sig'
    ) as f:

        original_columns = (
            csv.DictReader(f).fieldnames or []
        )

    columns = original_columns + [
        c for c in output_columns
        if c not in original_columns
    ]

    output_path = (
        PROCESSED_DIR
        / f'{trial_id}_material_{sensor_name}.csv'
    )

    temp_path = _prepare_temp_csv(
        output_path, columns, rows
    )

    try:
        os.replace(temp_path, output_path)

    finally:
        temp_path.unlink(missing_ok=True)

    print(f'[PASS] Saved: {output_path}')
    print(f'Total Samples: {len(rows)}')

    return output_path


# ============================================================
# 6. Material Trial Preprocessing
# ============================================================

def preprocess_material_sensor(trial_id, sensor_name, *, input_checked=False):
    trial_id = check_trial_id(trial_id)
    if sensor_name not in ('imu', 'fsr'):
        raise ValueError('Invalid material sensor')
    dataset = 'material_' + sensor_name
    signals, columns = (IMU_COLUMNS, IMU_OUTPUT_COLUMNS) if sensor_name == 'imu' else (FSR_COLUMNS, FSR_OUTPUT_COLUMNS)
    try:
        if not input_checked:
            require_input(RAW_DIR / f'{trial_id}_{dataset}.csv', trial_id, dataset)
        rows = preprocess_sensor(trial_id, sensor_name, signals)
        save_processed_data(trial_id, sensor_name, rows, columns)
        return rows
    except Exception:
        quarantine_processed(PROCESSED_DIR.parent, trial_id, dataset)
        raise


def preprocess_material(trial_id):
    """Attempt both sensors independently, then fail if either failed."""
    result, errors = {}, []
    for sensor in ('imu', 'fsr'):
        try:
            result[sensor] = preprocess_material_sensor(trial_id, sensor)
        except Exception as exc:
            errors.append(f'{sensor}: {exc}')
            print(f'[FAIL] {trial_id}/material_{sensor}: {exc}')
    if errors:
        raise ValueError('; '.join(errors))
    return result


# ============================================================
# 7. Batch Processing
# ============================================================

def preprocess_all_material():

    trial_ids = set()

    for suffix in (
        '_material_imu.csv',
        '_material_fsr.csv'
    ):
        trial_ids.update(
            p.name.removesuffix(suffix)
            for p in RAW_DIR.glob(f'*{suffix}')
        )

    results = {
        'success': [],
        'failed': []
    }

    if not trial_ids:
        print(
            '[WARN] No Material CSV files found'
        )
        return results

    print(
        f'\nMaterial Trials Found: {len(trial_ids)}'
    )

    for trial_id in sorted(trial_ids):

        try:
            preprocess_material(trial_id)
            results['success'].append(trial_id)

        except (
            ValueError,
            TypeError,
            FileNotFoundError,
            OSError,
            csv.Error
        ) as error:

            print(
                f'[FAIL] {trial_id}: '
                f'{type(error).__name__}: {error}'
            )

            results['failed'].append(
                (trial_id, str(error))
            )

    print('\n=== Material Batch Summary ===')
    print(
        f"Success: {len(results['success'])}"
    )
    print(
        f"Failed : {len(results['failed'])}"
    )

    return results


# ============================================================
# 8. Command Line Execution
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description='CDP Material Preprocessing'
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        '--trial',
        default=None,
        help='Trial ID, e.g. T001'
    )

    group.add_argument(
        '--all',
        action='store_true',
        help='Process all Trials'
    )

    args = parser.parse_args()

    if (
        args.all
        or (
            args.trial is not None
            and args.trial.lower() == 'all'
        )
    ):
        preprocess_all_material()

    elif args.trial is not None:
        preprocess_material(args.trial)

    else:
        print(
            '\n=== CDP Material Preprocessing ==='
        )

        while True:

            answer = input(
                'Trial ID (ex. T001 / all): '
            ).strip()

            if answer.lower() == 'all':
                preprocess_all_material()
                return

            try:
                check_trial_id(answer)

            except ValueError:
                print(
                    'Invalid Trial ID. Try again.'
                )
                continue

            preprocess_material(answer)
            return


if __name__ == '__main__':
    main()
