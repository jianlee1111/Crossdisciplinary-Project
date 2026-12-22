
# ============================================================
# CDP - Stiffness Data Preprocessing
#
# Input:
#   data/raw/stiffness/{trial_id}_stiffness_combined.csv
#
# Output:
#   data/processed/stiffness/{trial_id}_stiffness_combined.csv
#
# The first squeeze sample defines the FSR, position, and effort
# reference values. The original measurements are not changed.
# No interpolation, resampling, or fixed rate is applied.
# ============================================================

import argparse
import csv
import math
import os
import re
import statistics
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw" / "stiffness"
PROCESSED_DIR = BASE_DIR / "data" / "processed" / "stiffness"

MAX_GAP_MS = 80.0  # Must agree with the robot importer configuration.

REQUIRED_COLUMNS = [
    "trial_id", "time_ms", "arduino_time_us", "phase", "fsr",
    "robot_time_ms", "time_gap_ms", "gripper_position",
    "gripper_velocity", "gripper_effort",
]

NUMERIC_COLUMNS = [
    "time_ms", "arduino_time_us", "fsr", "robot_time_ms",
    "time_gap_ms", "gripper_position", "gripper_velocity",
    "gripper_effort",
]

NEW_COLUMNS = [
    "squeeze_time_s", "fsr_baseline", "fsr_delta",
    "gripper_position_baseline", "gripper_position_delta",
    "gripper_effort_baseline", "gripper_effort_delta",
]


def check_trial_id(trial_id):
    value = str(trial_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Invalid Trial ID: use letters, digits, _ or -")
    return value


def load_stiffness_data(trial_id):
    """Validate the combined raw CSV; retain all original string values."""
    trial_id = check_trial_id(trial_id)
    path = RAW_DIR / f"{trial_id}_stiffness_combined.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Combined CSV not found: {path}")

    rows = []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        if not headers or len(headers) != len(set(headers)):
            raise ValueError("Missing or duplicate CSV headers")
        missing = [name for name in REQUIRED_COLUMNS if name not in headers]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        conflicts = [name for name in NEW_COLUMNS if name in headers]
        if conflicts:
            raise ValueError(f"Raw CSV contains derived columns: {conflicts}")

        prev_us = None
        prev_ms = None
        for line_no, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row at line {line_no}")
            if row["trial_id"] != trial_id:
                raise ValueError(f"Trial ID mismatch at line {line_no}")
            if row["phase"] != "squeeze":
                raise ValueError(f"Invalid phase at line {line_no}: {row['phase']}")

            try:
                # Arduino microseconds must be integer timestamps.
                current_us = int(row["arduino_time_us"])
                values = {name: float(row[name]) for name in NUMERIC_COLUMNS
                          if name != "arduino_time_us"}
                if current_us < 0 or any(not math.isfinite(v) for v in values.values()):
                    raise ValueError("Negative Arduino timestamp or nonfinite number")
                current_ms = values["time_ms"]
                if current_ms < 0:
                    raise ValueError("Negative time_ms")
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(
                    f"Invalid numeric value at line {line_no}: {error}"
                ) from error

            if prev_us is not None and current_us <= prev_us:
                raise ValueError(
                    f"Duplicate/backward arduino_time_us at line {line_no}"
                )
            # Millisecond-resolution timestamp may repeat, but cannot move backwards.
            if prev_ms is not None and current_ms < prev_ms:
                raise ValueError(f"Backward time_ms at line {line_no}")
            prev_us = current_us
            prev_ms = current_ms
            rows.append(dict(row))

    if not rows:
        raise ValueError("Stiffness Combined CSV is empty")
    return rows


def check_data_quality(rows, max_gap_ms=MAX_GAP_MS):
    """Report sample gaps, matching gaps, and repeated nearest-neighbor matches."""
    if not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
        raise ValueError("max_gap_ms must be positive and finite")

    timestamps = [int(row["arduino_time_us"]) for row in rows]
    if len(timestamps) >= 2:
        intervals = [b - a for a, b in zip(timestamps, timestamps[1:])]
        median_us = statistics.median(intervals)
        if median_us <= 0:
            raise ValueError("Invalid Arduino sampling interval")
        print(f"Estimated Arduino Rate: {1_000_000.0 / median_us:.2f} Hz")
        large_gaps = sum(delta > 3 * median_us for delta in intervals)
        if large_gaps:
            print(f"[WARN] Large sampling gaps: {large_gaps}")
    else:
        print("Estimated Arduino Rate: N/A")

    match_gaps = [abs(float(row["time_gap_ms"])) for row in rows]
    print(f"Maximum Reported Match Gap: {max(match_gaps):.3f} ms")
    excessive = sum(gap > max_gap_ms for gap in match_gaps)
    if excessive:
        # Keep this a warning to preserve the original preprocessing behavior.
        print(f"[WARN] {excessive} matches exceed {max_gap_ms:.1f} ms")

    robot_times = [float(row["robot_time_ms"]) for row in rows]
    repeated = sum(a == b for a, b in zip(robot_times, robot_times[1:]))
    backward = sum(b < a for a, b in zip(robot_times, robot_times[1:]))
    if repeated:
        print(f"[WARN] Reused robot matches: {repeated}")
    if backward:
        print(f"[WARN] Robot matched timestamps moved backward: {backward}")
    print("[NOTE] Reported match gaps do not prove actual clock synchronization")


def _save_processed_csv(output_path, columns, rows):
    """Replace only a processed output after a complete temporary write."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8-sig",
            dir=output_path.parent, prefix=f".{output_path.stem}_",
            suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def preprocess_stiffness(trial_id):
    """Preprocess a single Trial, keeping run_all.py compatibility."""
    trial_id = check_trial_id(trial_id)
    print(f"\n=== Stiffness Preprocessing: {trial_id} ===")
    rows = load_stiffness_data(trial_id)
    print(f"Squeeze Samples: {len(rows)}")
    check_data_quality(rows)

    first = rows[0]
    start_us = int(first["arduino_time_us"])
    fsr_baseline = float(first["fsr"])
    position_baseline = float(first["gripper_position"])
    effort_baseline = float(first["gripper_effort"])

    print(f"Initial FSR: {fsr_baseline:.6f}")
    print(f"Initial Position: {position_baseline:.6f}")
    print(f"Initial Effort: {effort_baseline:.6f}")

    processed_rows = []
    for row in rows:
        # Original definition preserved: closing is positive when position falls.
        processed_rows.append({
            **row,
            "squeeze_time_s": round(
                (int(row["arduino_time_us"]) - start_us) / 1_000_000.0, 6
            ),
            "fsr_baseline": round(fsr_baseline, 6),
            "fsr_delta": round(float(row["fsr"]) - fsr_baseline, 6),
            "gripper_position_baseline": round(position_baseline, 9),
            "gripper_position_delta": round(
                position_baseline - float(row["gripper_position"]), 9
            ),
            "gripper_effort_baseline": round(effort_baseline, 6),
            "gripper_effort_delta": round(
                float(row["gripper_effort"]) - effort_baseline, 6
            ),
        })

    # Input columns are preserved, including any additional import metadata.
    columns = list(rows[0].keys()) + NEW_COLUMNS
    output_path = PROCESSED_DIR / f"{trial_id}_stiffness_combined.csv"
    _save_processed_csv(output_path, columns, processed_rows)
    print(f"[PASS] Processed Stiffness CSV saved: {output_path}")
    print(f"Total Samples: {len(processed_rows)}")
    print("[NOTE] Robot effort unit is not yet confirmed")
    return processed_rows


def preprocess_all_stiffness():
    files = sorted(RAW_DIR.glob("*_stiffness_combined.csv"))
    result = {"success": [], "failed": []}
    if not files:
        print("[WARN] No Stiffness Combined CSV files found")
        return result
    print(f"\nStiffness Trials Found: {len(files)}")
    for path in files:
        trial_id = path.name.removesuffix("_stiffness_combined.csv")
        try:
            preprocess_stiffness(trial_id)
            result["success"].append(trial_id)
        except (ValueError, TypeError, FileNotFoundError, OSError, csv.Error) as error:
            print(f"[FAIL] {trial_id}: {type(error).__name__}: {error}")
            result["failed"].append((trial_id, str(error)))
    print("\n=== Stiffness Batch Summary ===")
    print(f"Success: {len(result['success'])}")
    print(f"Failed : {len(result['failed'])}")
    return result


def main():
    parser = argparse.ArgumentParser(description="CDP Stiffness Preprocessing")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--trial", help="Specific Trial ID, e.g. T001")
    selection.add_argument("--all", action="store_true", help="Process all Trials")
    args = parser.parse_args()

    if args.all or (args.trial is not None and args.trial.lower() == "all"):
        preprocess_all_stiffness()
    elif args.trial is not None:
        preprocess_stiffness(args.trial)
    else:
        print("\n=== CDP Stiffness Preprocessing ===")
        while True:
            choice = input("Trial ID (ex. T001 / all): ").strip()
            if choice.lower() == "all":
                preprocess_all_stiffness()
                return
            try:
                check_trial_id(choice)
            except ValueError:
                print("Invalid Trial ID. Try again.")
                continue
            preprocess_stiffness(choice)
            return


if __name__ == "__main__":
    main()
