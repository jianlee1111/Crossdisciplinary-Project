
# ============================================================
# CDP - CSV Writer (Binary A/B/C/T, Schedule-driven)
#
# 목적:
#   Arduino에서 수신한 센서 데이터를
#   실험 스케줄에 따라 CSV 파일로 저장한다.
#
# 지원 센서:
#   A: FSR          50Hz
#   B: MPU-6050    200Hz
#   C: Piezo       500Hz
#   T: Temperature   4Hz
#
# 입력:
#   - trial_id
#   - arduino_serial.py에서 복원한 Dictionary
#   - 실험 시작 후 경과 시간 (초)
#
# 저장 파일:
#   temperature/{trial_id}_temperature.csv
#   material/{trial_id}_material_imu.csv
#   material/{trial_id}_material_fsr.csv
#   content/{trial_id}_content.csv
#   stiffness/{trial_id}_stiffness_fsr.csv
#
# 주의:
#   - Serial 통신은 arduino_serial.py에서 담당
#   - Trial 시작/종료는 main.py에서 담당
#   - ROS2 로봇 제어는 수행하지 않음
#   - 기존 CSV 파일 덮어쓰기 금지
# ============================================================

import csv
import math
import re
import tempfile
from pathlib import Path

from configs.data_schema import get_raw_schema
from configs.experiment_schedule import build_measurement_windows


# ============================================================
# 0. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

# [수정 가능] 기본 CSV 저장 경로
RAW_DIR = BASE_DIR / "data" / "raw"

# [수정 가능] N개 샘플마다 디스크 Flush
FLUSH_EVERY = 100


# ============================================================
# 1. CSV File Configuration
# ============================================================

# 기존 main.py, trial_manager.py와 호환되는 파일 설정
FILE_CONFIG = {
    "temperature": (
        "temperature",
        "temperature"
    ),
    "material_imu": (
        "material",
        "material_imu"
    ),
    "material_fsr": (
        "material",
        "material_fsr"
    ),
    "content": (
        "content",
        "content"
    ),
    "stiffness_fsr": (
        "stiffness",
        "stiffness_fsr"
    )
}


# 각 CSV 출력에 대응하는 실제 Arduino 스트림
#
# 기존 방식:
#   A = FSR + Piezo
#
# 현재 바이너리 방식:
#   A = FSR
#   B = IMU
#   C = Piezo
#   T = Temperature
#
# 기존 스케줄에 Content 센서가 A로 남아 있어도
# 실제 데이터는 C 스트림에서 가져온다.

OUTPUT_SENSOR = {
    "temperature": "T",
    "material_imu": "B",
    "material_fsr": "A",
    "content": "C",
    "stiffness_fsr": "A"
}

IMU_AXES = (
    "ax", "ay", "az",
    "gx", "gy", "gz"
)


# ============================================================
# 2. CSV Writer Class
# ============================================================

class CSVWriter:
    """
    하나의 Trial에 대한 센서 데이터를 저장한다.

    기존 사용법 유지:

        with CSVWriter(
            trial_id="T001",
            raw_dir=...
        ) as writer:

            writer.write_sensor_data(
                data,
                elapsed_time_s=35.0
            )

            counts = writer.get_counts()

    CSV 파일은 실제 데이터가 저장될 때 생성한다.

    Arduino 원본 Timestamp는 arduino_time_us에 보존한다.
    """

    def __init__(self, trial_id, raw_dir=RAW_DIR):

        self.trial_id = str(trial_id)
        self.raw_dir = Path(raw_dir)

        # ----------------------------------------------------
        # Trial ID Validation
        # ----------------------------------------------------

        if not re.fullmatch(
            r"[A-Za-z0-9_-]+",
            self.trial_id
        ):
            raise ValueError(
                "trial_id must contain only "
                "letters, numbers, _ or -"
            )

        if FLUSH_EVERY <= 0:
            raise ValueError(
                "FLUSH_EVERY must be positive"
            )

        # ----------------------------------------------------
        # Internal Storage
        # ----------------------------------------------------

        self.files = {}
        self.writers = {}

        self.counts = {
            name: 0
            for name in FILE_CONFIG
        }

        self.invalid_temperature_skipped = 0

        self.closed = False

        # ----------------------------------------------------
        # CSV Schema Cache
        # ----------------------------------------------------

        # 데이터 수집 중 get_raw_schema()를
        # 매 샘플마다 호출하지 않도록 초기화 시 저장

        self.schemas = {}

        for output in FILE_CONFIG:

            columns = tuple(
                get_raw_schema(output)
            )

            if (
                not columns
                or len(set(columns)) != len(columns)
            ):
                raise ValueError(
                    f"Invalid CSV schema for {output}"
                )

            self.schemas[output] = columns

        # ----------------------------------------------------
        # Measurement Window Cache
        # ----------------------------------------------------

        # Trial 시작 시 현재 측정 스케줄 고정
        self.measurement_windows = (
            build_measurement_windows()
        )

        # 센서별 Window 분리
        self.windows_by_sensor = {
            "A": [],
            "B": [],
            "C": [],
            "T": []
        }

        for window in self.measurement_windows:

            output = window["output"]

            if output not in FILE_CONFIG:
                raise ValueError(
                    "Unsupported measurement output "
                    f"in schedule: {output}"
                )

            start = float(window["start"])
            end = float(window["end"])

            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or end <= start
            ):
                raise ValueError(
                    "Invalid measurement window "
                    f"for {output}: {start}~{end}"
                )

            # 실제 바이너리 센서 구분 사용
            actual_sensor = OUTPUT_SENSOR[output]

            self.windows_by_sensor[
                actual_sensor
            ].append({
                "start": start,
                "end": end,
                "output": output,
                "csv_phase": window["csv_phase"]
            })

        # Window 시작 시간 기준 정렬
        for windows in self.windows_by_sensor.values():

            windows.sort(
                key=lambda x: x["start"]
            )

        # ----------------------------------------------------
        # Existing CSV Protection
        # ----------------------------------------------------

        for folder, suffix in FILE_CONFIG.values():

            path = (
                self.raw_dir
                / folder
                / f"{self.trial_id}_{suffix}.csv"
            )

            if path.exists():
                raise FileExistsError(
                    f"CSV already exists: {path}"
                )

    # ========================================================
    # 3. CSV File Opening
    # ========================================================

    def _get_writer(self, output):
        """
        CSV 파일을 처음 사용할 때 생성한다.

        이미 열려 있다면 기존 Writer 반환.
        """

        if self.closed:
            raise RuntimeError(
                "CSVWriter is already closed"
            )

        if output in self.writers:
            return self.writers[output]

        folder, suffix = FILE_CONFIG[output]

        path = (
            self.raw_dir
            / folder
            / f"{self.trial_id}_{suffix}.csv"
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # x 모드: 기존 파일 덮어쓰기 방지
        file = path.open(
            "x",
            newline="",
            encoding="utf-8"
        )

        try:

            writer = csv.DictWriter(
                file,
                fieldnames=self.schemas[output],
                extrasaction="raise"
            )

            writer.writeheader()

        except Exception:

            file.close()
            raise

        self.files[output] = file
        self.writers[output] = writer

        return writer

    # ========================================================
    # 4. Save One CSV Row
    # ========================================================

    def _save_row(self, output, row):
        """
        CSV Schema에 맞게 데이터 한 행을 저장한다.
        """

        columns = self.schemas[output]

        missing = set(columns).difference(row)

        if missing:
            raise ValueError(
                f"{output}: missing CSV fields "
                f"{sorted(missing)}"
            )

        # Schema에 정의된 컬럼만 저장
        clean_row = {
            column: row[column]
            for column in columns
        }

        writer = self._get_writer(output)

        writer.writerow(clean_row)

        self.counts[output] += 1

        # 매번 Flush하지 않고 일정 개수마다 수행
        if (
            self.counts[output] % FLUSH_EVERY
            == 0
        ):
            self.files[output].flush()

    # ========================================================
    # 5. Sensor Data Classification
    # ========================================================

    def write_sensor_data(
        self,
        data,
        elapsed_time_s
    ):
        """
        Arduino 센서 데이터를 스케줄에 맞춰 저장한다.

        입력:
            data:
                arduino_serial.py에서 복원한 Dictionary

            elapsed_time_s:
                Trial 시작 후 경과 시간 (초)

        반환:
            저장된 CSV 종류의 리스트

        처리하지 않는 데이터:
            S: Sampling Statistics
            D: Diagnostics
            E: IMU Events

        참고:
            Phase 시간 기준은 main.py에서 제공한다.
        """

        if self.closed:
            raise RuntimeError(
                "CSVWriter is already closed"
            )

        elapsed = float(elapsed_time_s)

        if (
            not math.isfinite(elapsed)
            or elapsed < 0
        ):
            return []

        sensor = data.get("sensor_type")

        # S / D / E 등은 센서 CSV에 저장하지 않음
        if sensor not in self.windows_by_sensor:
            return []

        # ----------------------------------------------------
        # Invalid Temperature Handling
        # ----------------------------------------------------

        if sensor == "T" and (
            data.get("valid") is False
            or data.get("temp_C") is None
        ):

            self.invalid_temperature_skipped += 1

            return []

        # ----------------------------------------------------
        # Find Measurement Windows
        # ----------------------------------------------------

        rules = self.windows_by_sensor[sensor]

        if not rules:
            return []

        matched = [
            rule
            for rule in rules
            if (
                rule["start"]
                <= elapsed
                < rule["end"]
            )
        ]

        if not matched:
            return []

        # ----------------------------------------------------
        # Timestamp Validation
        # ----------------------------------------------------

        timestamp_us = data["time_us"]

        if (
            not isinstance(timestamp_us, int)
            or not (
                0
                <= timestamp_us
                <= 0xFFFFFFFF
            )
        ):
            raise ValueError(
                "Invalid Arduino timestamp: time_us"
            )

        # Python Trial 기준 상대 시간
        time_ms = round(elapsed * 1000)

        saved = []

        # ----------------------------------------------------
        # Apply Measurement Rules
        # ----------------------------------------------------

        for rule in matched:

            output = rule["output"]

            row = {
                "trial_id": self.trial_id,
                "time_ms": time_ms,
                "arduino_time_us": timestamp_us,
                "phase": rule["csv_phase"]
            }

            # ----------------------------------------------
            # A: FSR
            # ----------------------------------------------

            if output in (
                "stiffness_fsr",
                "material_fsr"
            ):

                row["fsr"] = data["fsr"]

            # ----------------------------------------------
            # B: MPU-6050
            # ----------------------------------------------

            elif output == "material_imu":

                row.update({
                    axis: data[axis]
                    for axis in IMU_AXES
                })

            # ----------------------------------------------
            # C: Piezo
            # ----------------------------------------------

            elif output == "content":

                row["piezo"] = data["piezo1"]

            # ----------------------------------------------
            # T: Temperature
            # ----------------------------------------------

            elif output == "temperature":

                temperature = float(
                    data["temp_C"]
                )

                if not math.isfinite(
                    temperature
                ):

                    self.invalid_temperature_skipped += 1

                    continue

                row["temp_C"] = temperature

            # ----------------------------------------------
            # Write CSV
            # ----------------------------------------------

            self._save_row(output, row)

            saved.append(output)

        return saved

    # ========================================================
    # 6. Get Saved Counts
    # ========================================================

    def get_counts(self):
        """
        출력 종류별 CSV 저장 샘플 수 반환.
        """

        return dict(self.counts)

    # ========================================================
    # 7. Close Files
    # ========================================================

    def close(self):
        """
        모든 CSV 파일을 Flush 후 종료한다.
        """

        if self.closed:
            return

        try:

            for file in self.files.values():

                if not file.closed:

                    file.flush()
                    file.close()

        finally:

            self.closed = True

    # ========================================================
    # 8. Context Manager
    # ========================================================

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):
        self.close()


# ============================================================
# 9. Demo Test
# ============================================================

def run_demo():
    """
    Arduino 없이 CSV 저장 기능을 검사한다.

    임시 폴더를 사용하므로
    실제 data/raw 파일은 변경하지 않는다.
    """

    examples = [
        (
            26.0,
            {
                "sensor_type": "T",
                "time_us": 26000000,
                "temp_C": 24.5,
                "valid": True
            }
        ),
        (
            32.0,
            {
                "sensor_type": "A",
                "time_us": 32000000,
                "fsr": 140
            }
        ),
        (
            42.0,
            {
                "sensor_type": "T",
                "time_us": 42000000,
                "temp_C": 28.5,
                "valid": True
            }
        ),
        (
            62.5,
            {
                "sensor_type": "B",
                "time_us": 62500000,
                "ax": 0.01,
                "ay": 0.02,
                "az": 0.99,
                "gx": 0.1,
                "gy": 0.2,
                "gz": 0.3
            }
        ),
        (
            65.0,
            {
                "sensor_type": "A",
                "time_us": 65000000,
                "fsr": 135
            }
        ),
        (
            97.0,
            {
                "sensor_type": "C",
                "time_us": 97000000,
                "piezo1": 840,
                "piezo2": 0
            }
        ),
        (
            98.0,
            {
                "sensor_type": "T",
                "time_us": 98000000,
                "temp_C": None,
                "valid": False
            }
        )
    ]

    with tempfile.TemporaryDirectory(
        prefix="cdp_csv_demo_"
    ) as tmp:

        with CSVWriter(
            trial_id="DEMO001",
            raw_dir=tmp
        ) as writer:

            for elapsed, sample in examples:

                saved = writer.write_sensor_data(
                    sample,
                    elapsed_time_s=elapsed
                )

                print(
                    f"{elapsed:5.1f}s "
                    f"{sample['sensor_type']} "
                    f"-> {saved}"
                )

            print(
                "\nSaved counts:",
                writer.get_counts()
            )

            print(
                "Skipped invalid temperature:",
                writer.invalid_temperature_skipped
            )

        print("\n=== Created CSV Files ===")

        for file in sorted(
            Path(tmp).rglob("*.csv")
        ):

            print(f"\n{file.name}")

            print(
                file.read_text(
                    encoding="utf-8"
                ).strip()
            )


# ============================================================
# 10. Execution
# ============================================================

if __name__ == "__main__":
    run_demo()
