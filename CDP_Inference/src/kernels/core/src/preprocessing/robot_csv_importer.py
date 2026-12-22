
# ============================================================
# CDP - Robot CSV Importer
#
# Input:
#   data/raw/robot/{trial_id}_robot.csv
#   data/raw/stiffness/{trial_id}_stiffness_fsr.csv
#
# Output (create-only):
#   data/raw/stiffness/{trial_id}_stiffness_robot.csv
#   data/raw/stiffness/{trial_id}_stiffness_combined.csv
#   data/raw/weight/{trial_id}_weight_robot.csv
#
# Raw inputs are never modified. No pandas required.
# Robot and Arduino clocks are not physically synchronized.
# ============================================================

import argparse
import csv
import math
import re
from bisect import bisect_left
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"

REQUIRED_COLUMNS = {
    "t_rel", "phase",
    "gripper_joint_1_pos",
    "gripper_joint_1_vel",
    "gripper_joint_1_eff",
}

STIFFNESS_COLUMNS = [
    "trial_id", "time_ms", "robot_time_s", "phase",
    "gripper_position", "gripper_velocity", "gripper_effort",
]

WEIGHT_COLUMNS = [
    "trial_id", "time_ms", "robot_time_s", "phase",
    "gripper_position", "gripper_velocity", "gripper_effort",
]

COMBINED_COLUMNS = [
    "trial_id", "time_ms", "arduino_time_us", "phase", "fsr",
    "robot_time_ms", "time_gap_ms",
    "gripper_position", "gripper_velocity", "gripper_effort",
]

ROBOT_PHASE_ORDER = [
    "squeeze", "regrip_hold", "lift", "lift_hold"
]

FSR_COLUMNS = {
    "trial_id", "time_ms", "arduino_time_us", "phase", "fsr"
}


# ============================================================
# 1. Helpers
# ============================================================

def read_number(value, column, row_number):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Row {row_number}: invalid {column}"
        ) from None

    if not math.isfinite(result):
        raise ValueError(
            f"Row {row_number}: NaN/Inf in {column}"
        )

    return result


def read_optional_number(value):
    """
    Optional values are preserved as empty,
    never replaced by zero.
    """
    try:
        result = float(value)
        return result if math.isfinite(result) else ""
    except (TypeError, ValueError):
        return ""


def check_headers(reader, required, name):
    headers = reader.fieldnames or []

    if not headers:
        raise ValueError(
            f"{name}: missing CSV header"
        )

    if len(headers) != len(set(headers)):
        raise ValueError(
            f"{name}: duplicate CSV column names"
        )

    missing = set(required) - set(headers)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def check_row_format(row, row_number, name):
    if None in row or any(
        value is None for value in row.values()
    ):
        raise ValueError(
            f"{name}: malformed CSV row {row_number}"
        )


# ============================================================
# 2. Read Robot CSV
# ============================================================

def read_robot_csv(path, trial_id, offset_ms=0.0):

    phase_data = {
        phase: [] for phase in ROBOT_PHASE_ORDER
    }

    last_time = None
    last_phase_index = -1

    with Path(path).open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)
        check_headers(
            reader, REQUIRED_COLUMNS, "Robot"
        )

        for line_no, row in enumerate(
            reader, start=2
        ):

            check_row_format(
                row, line_no, "Robot"
            )

            phase = row["phase"].strip()

            if phase not in phase_data:
                continue

            robot_time_s = read_number(
                row["t_rel"], "t_rel", line_no
            )

            if robot_time_s < 0:
                raise ValueError(
                    f"Robot row {line_no}: negative t_rel"
                )

            if (
                last_time is not None
                and robot_time_s <= last_time
            ):
                raise ValueError(
                    f"Robot row {line_no}: "
                    "duplicate/backward timestamp"
                )

            last_time = robot_time_s

            phase_index = ROBOT_PHASE_ORDER.index(
                phase
            )

            if phase_index < last_phase_index:
                raise ValueError(
                    f"Robot row {line_no}: "
                    "unexpected phase order"
                )

            last_phase_index = phase_index

            shifted_ms = (
                robot_time_s * 1000.0 + offset_ms
            )

            if shifted_ms < 0:
                raise ValueError(
                    f"Robot row {line_no}: "
                    "negative aligned time_ms; "
                    "check offset"
                )

            data = {
                "trial_id": trial_id,
                "time_ms": round(shifted_ms),
                "robot_time_s": robot_time_s,
                "phase": phase,
            }

            # Joint 1 (gripper) only, for stiffness and weight phases.
            data.update({
                "gripper_position": read_number(row["gripper_joint_1_pos"], "gripper_joint_1_pos", line_no),
                "gripper_velocity": read_number(row["gripper_joint_1_vel"], "gripper_joint_1_vel", line_no),
                "gripper_effort": read_optional_number(row["gripper_joint_1_eff"]),
            })

            phase_data[phase].append(data)

    # --------------------------------------------------------
    # Validate required phases
    # --------------------------------------------------------

    for phase, rows in phase_data.items():

        print(
            f"{phase}: {len(rows)} robot samples"
        )

        if not rows:
            raise ValueError(
                f"Robot CSV: required phase "
                f"{phase} is empty"
            )

    # --------------------------------------------------------
    # Validate Effort data
    # --------------------------------------------------------

    missing_effort = {}

    for phase, rows in phase_data.items():

        cols = ("gripper_effort",)

        for col in cols:

            count = sum(
                row[col] == ""
                for row in rows
            )

            if count:
                missing_effort[
                    f"{phase}.{col}"
                ] = count

    if missing_effort:
        raise ValueError(
            "Robot Effort missing/nonfinite: "
            f"{missing_effort}. "
            "Current stiffness/weight preprocessing "
            "requires numeric Effort."
        )

    return phase_data


# ============================================================
# 3. Read Arduino FSR CSV
# ============================================================

def read_fsr_csv(path, trial_id):

    rows = []

    previous_ms = None
    previous_us = None

    with Path(path).open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        check_headers(
            reader, FSR_COLUMNS, "Arduino FSR"
        )

        for line_no, row in enumerate(
            reader, start=2
        ):

            check_row_format(
                row, line_no, "Arduino FSR"
            )

            if row["trial_id"].strip() != trial_id:
                raise ValueError(
                    f"Arduino FSR row {line_no}: "
                    "trial_id mismatch"
                )

            if row["phase"].strip() != "squeeze":
                raise ValueError(
                    f"Arduino FSR row {line_no}: "
                    "unexpected phase"
                )

            time_ms = read_number(
                row["time_ms"],
                "time_ms",
                line_no
            )

            arduino_us = read_number(
                row["arduino_time_us"],
                "arduino_time_us",
                line_no
            )

            read_number(
                row["fsr"], "fsr", line_no
            )

            if (
                previous_ms is not None
                and time_ms <= previous_ms
            ):
                raise ValueError(
                    f"Arduino FSR row {line_no}: "
                    "duplicate/backward time_ms"
                )

            # Handle genuine micros() wraparound.
            if (
                previous_us is not None
                and arduino_us <= previous_us
            ):
                if (
                    previous_us - arduino_us
                    <= 2**31
                ):
                    raise ValueError(
                        f"Arduino FSR row {line_no}: "
                        "duplicate/backward arduino_time_us"
                    )

            previous_ms = time_ms
            previous_us = arduino_us

            rows.append(row)

    if not rows:
        raise ValueError(
            "Arduino FSR: no squeeze samples"
        )

    return rows


# ============================================================
# 4. Arduino + Robot Time Matching
# ============================================================

def combine_stiffness(
    fsr_rows,
    robot_rows,
    max_gap_ms=80.0
):

    if not robot_rows:
        raise ValueError(
            "No robot squeeze data"
        )

    robot_times = [
        float(row["time_ms"])
        for row in robot_rows
    ]

    combined_rows = []
    unmatched = 0

    for fsr in fsr_rows:

        fsr_time = float(fsr["time_ms"])

        index = bisect_left(
            robot_times, fsr_time
        )

        candidates = [
            robot_rows[i]
            for i in (index - 1, index)
            if 0 <= i < len(robot_rows)
        ]

        nearest = min(
            candidates,
            key=lambda row: abs(
                float(row["time_ms"]) - fsr_time
            )
        )

        gap = (
            float(nearest["time_ms"]) - fsr_time
        )

        valid = abs(gap) <= max_gap_ms

        if not valid:
            unmatched += 1

        combined_rows.append({
            "trial_id": fsr["trial_id"],
            "time_ms": fsr["time_ms"],
            "arduino_time_us": fsr["arduino_time_us"],
            "phase": "squeeze",
            "fsr": fsr["fsr"],
            "robot_time_ms": (
                nearest["time_ms"]
                if valid else ""
            ),
            "time_gap_ms": (
                round(gap, 3)
                if valid else ""
            ),
            "gripper_position": (
                nearest["gripper_position"]
                if valid else ""
            ),
            "gripper_velocity": (
                nearest["gripper_velocity"]
                if valid else ""
            ),
            "gripper_effort": (
                nearest["gripper_effort"]
                if valid else ""
            ),
        })

    return combined_rows, unmatched


# ============================================================
# 5. Time Matching Quality Check
# ============================================================

def check_time_matching(
    combined_rows,
    max_gap_ms
):

    total = len(combined_rows)

    if total == 0:
        raise ValueError(
            "No combined samples to validate"
        )

    gaps = [
        abs(float(row["time_gap_ms"]))
        for row in combined_rows
        if row["time_gap_ms"] != ""
    ]

    matched = len(gaps)
    unmatched = total - matched

    print("\n=== Time Matching Quality ===")

    print(
        f"Total FSR Samples : {total}"
    )
    print(
        f"Matched Samples   : {matched}"
    )
    print(
        f"Unmatched Samples : {unmatched}"
    )
    print(
        f"Matching Rate     : "
        f"{100 * matched / total:.2f}%"
    )
    print(
        f"Allowed Gap       : "
        f"{max_gap_ms:.2f} ms"
    )

    if gaps:

        gaps.sort()

        mean_gap = sum(gaps) / len(gaps)

        p95_index = (
            math.ceil(0.95 * len(gaps)) - 1
        )

        print(
            f"Mean Absolute Gap : "
            f"{mean_gap:.3f} ms"
        )
        print(
            f"P95 Absolute Gap  : "
            f"{gaps[p95_index]:.3f} ms"
        )
        print(
            f"Max Absolute Gap  : "
            f"{gaps[-1]:.3f} ms"
        )

    if unmatched:

        print(
            "[FAIL] Incomplete matching: "
            "Combined CSV will not be saved"
        )

        return False

    print(
        "[PASS] All FSR samples matched"
    )
    print(
        "[NOTE] Timestamp matching does not "
        "prove physical synchronization"
    )

    return True


# ============================================================
# 6. CSV Writing
# ============================================================

def save_csv(path, columns, rows):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="raise"
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 7. Main Import Process
# ============================================================

def run_import(
    trial_id,
    robot_path,
    offset_ms=0.0,
    max_gap_ms=80.0
):
    """
    Import one Trial.

    Compatible with batch_robot_importer.py.
    """

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        str(trial_id)
    ):
        raise ValueError(
            "Invalid Trial ID"
        )

    if (
        not all(
            map(
                math.isfinite,
                (offset_ms, max_gap_ms)
            )
        )
        or max_gap_ms <= 0
    ):
        raise ValueError(
            "Invalid time alignment settings"
        )

    robot_path = Path(robot_path)

    fsr_path = (
        RAW_DIR
        / "stiffness"
        / f"{trial_id}_stiffness_fsr.csv"
    )

    if not robot_path.is_file():
        raise FileNotFoundError(robot_path)

    if not fsr_path.is_file():
        raise FileNotFoundError(fsr_path)

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    output_stiffness = (
        RAW_DIR
        / "stiffness"
        / f"{trial_id}_stiffness_robot.csv"
    )

    output_combined = (
        RAW_DIR
        / "stiffness"
        / f"{trial_id}_stiffness_combined.csv"
    )

    output_weight = (
        RAW_DIR
        / "weight"
        / f"{trial_id}_weight_robot.csv"
    )

    targets = [
        output_stiffness,
        output_combined,
        output_weight
    ]

    # Never overwrite existing outputs.
    for path in targets:

        if path.exists():
            raise FileExistsError(
                f"Existing output: {path}"
            )

    print("\n=== Robot Data Import ===")

    print(f"Trial ID: {trial_id}")
    print(f"Robot CSV: {robot_path}")
    print(f"Arduino FSR: {fsr_path}")

    # --------------------------------------------------------
    # 1. Read Robot Data
    # --------------------------------------------------------

    phase_data = read_robot_csv(
        robot_path,
        trial_id,
        offset_ms
    )

    stiffness_rows = phase_data["squeeze"]

    weight_rows = (
        phase_data["regrip_hold"]
        + phase_data["lift"]
        + phase_data["lift_hold"]
    )

    # --------------------------------------------------------
    # 2. Read Arduino FSR
    # --------------------------------------------------------

    fsr_rows = read_fsr_csv(
        fsr_path,
        trial_id
    )

    # --------------------------------------------------------
    # 3. Match Stiffness Data
    # --------------------------------------------------------

    combined_rows, unmatched = (
        combine_stiffness(
            fsr_rows,
            stiffness_rows,
            max_gap_ms
        )
    )

    matching_ok = check_time_matching(
        combined_rows,
        max_gap_ms
    )

    if not matching_ok:
        raise ValueError(
            f"{unmatched}/{len(fsr_rows)} "
            "FSR samples unmatched; "
            "adjust alignment or "
            "review input timestamps"
        )

    # --------------------------------------------------------
    # 4. Sample Counts
    # --------------------------------------------------------

    print("\n=== Sample Counts ===")

    print(
        f"Robot stiffness: {len(stiffness_rows)}"
    )
    print(
        f"Arduino FSR     : {len(fsr_rows)}"
    )
    print(
        f"Combined        : {len(combined_rows)}"
    )
    print(
        f"Robot weight    : {len(weight_rows)}"
    )

    # --------------------------------------------------------
    # 5. Save CSVs
    # --------------------------------------------------------

    created = []

    try:

        outputs = (
            (
                output_stiffness,
                STIFFNESS_COLUMNS,
                stiffness_rows
            ),
            (
                output_combined,
                COMBINED_COLUMNS,
                combined_rows
            ),
            (
                output_weight,
                WEIGHT_COLUMNS,
                weight_rows
            ),
        )

        for path, columns, rows in outputs:

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Track the file as soon as it is created.
            with path.open(
                "x",
                newline="",
                encoding="utf-8"
            ) as file:

                created.append(path)

                writer = csv.DictWriter(
                    file,
                    fieldnames=columns,
                    extrasaction="raise"
                )

                writer.writeheader()
                writer.writerows(rows)

            print(f"[SAVED] {path}")

    except Exception:

        # Remove only outputs created by this run.
        for path in created:
            path.unlink(missing_ok=True)

        raise

    print(
        "\n[PASS] Robot data import completed"
    )
    print(
        "[NOTE] Effort unit is not confirmed; "
        "do not label it current_mA"
    )
    print(
        "[NOTE] Actual robot/Arduino synchronization "
        "still needs verification"
    )

    return {
        "trial_id": trial_id,
        "status": "PASS",
        "robot_stiffness_rows": len(stiffness_rows),
        "fsr_rows": len(fsr_rows),
        "combined_rows": len(combined_rows),
        "robot_weight_rows": len(weight_rows),
        "unmatched": unmatched,
        "paths": targets,
    }


# ============================================================
# 8. Command Line Execution
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="CDP Robot CSV Importer"
    )

    parser.add_argument(
        "--trial",
        required=True
    )

    parser.add_argument(
        "--robot",
        default=None
    )

    parser.add_argument(
        "--offset-ms",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--max-gap-ms",
        type=float,
        default=80.0
    )

    args = parser.parse_args()

    robot_file = (
        Path(args.robot)
        if args.robot
        else RAW_DIR
        / "robot"
        / f"{args.trial}_robot.csv"
    )

    run_import(
        trial_id=args.trial,
        robot_path=robot_file,
        offset_ms=args.offset_ms,
        max_gap_ms=args.max_gap_ms
    )
