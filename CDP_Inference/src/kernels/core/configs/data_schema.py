
# ============================================================
# CDP - Data Schema
#
# 목적:
#   1. Arduino Raw CSV Column 정의
#   2. Robot CSV Column 정의
#   3. Trial Metadata CSV Column 정의
#   4. 감각별 Feature CSV Column 정의
#
# 데이터 구조:
#   Arduino -> Raw CSV
#   Robot   -> Robot Importer -> Robot CSV
#   Raw + Robot + Metadata -> Feature CSV
#
# 주의:
#   - Raw CSV에는 센서 데이터 중심으로 저장
#   - Label 및 Group ID는 Metadata에서 관리
#   - 모든 데이터는 trial_id를 기준으로 연결
#   - Robot Effort의 물리 단위는 아직 미확인
#
# [수정 가능]
#   센서 및 Feature가 변경되면 이 파일 수정
# ============================================================


# ============================================================
# 1. Arduino Raw Sensor Data Schema
# ============================================================

# time_ms:
#   Python 실험 시작 기준 수신 시각 (ms)
#
# arduino_time_us:
#   Arduino 내부 측정 Timestamp (us)
#
# phase:
#   experiment_schedule.py에서 정의한 동작 구간
#
# trial_id:
#   전체 측정 1회의 고유 ID

RAW_SCHEMAS = {

    # --------------------------------------------------------
    # Temperature
    # Sensor: MAX6675
    # --------------------------------------------------------
    "temperature": [
        "trial_id",
        "time_ms",
        "arduino_time_us",
        "phase",
        "temp_C"
    ],

    # --------------------------------------------------------
    # Material - IMU
    # Sensor: MPU-6050
    # --------------------------------------------------------
    "material_imu": [
        "trial_id",
        "time_ms",
        "arduino_time_us",
        "phase",
        "ax",
        "ay",
        "az",
        "gx",
        "gy",
        "gz"
    ],

    # --------------------------------------------------------
    # Material - FSR
    # --------------------------------------------------------
    "material_fsr": [
        "trial_id",
        "time_ms",
        "arduino_time_us",
        "phase",
        "fsr"
    ],

    # --------------------------------------------------------
    # Content - Piezo
    # --------------------------------------------------------
    "content": [
        "trial_id",
        "time_ms",
        "arduino_time_us",
        "phase",
        "piezo"
    ],

    # --------------------------------------------------------
    # Stiffness - FSR
    # --------------------------------------------------------
    "stiffness_fsr": [
        "trial_id",
        "time_ms",
        "arduino_time_us",
        "phase",
        "fsr"
    ]
}


# ============================================================
# 2. Robot Data Schema
# ============================================================

# Robot CSV는 Arduino와 별도로 수집한다.
#
# 원본:
#   data/raw/robot/{trial_id}_robot.csv
#
# robot_csv_importer.py 실행 후:
#
#   data/raw/stiffness/
#       {trial_id}_stiffness_robot.csv
#       {trial_id}_stiffness_combined.csv
#
#   data/raw/weight/
#       {trial_id}_weight_robot.csv
#
# 아래 Schema는 Importer의 출력 구조와 동일하게 정의.
#
# 주의:
#   Robot Effort는 전류(mA)라고 가정하지 않는다.

ROBOT_SCHEMAS = {

    # --------------------------------------------------------
    # Stiffness - Robot Gripper
    # --------------------------------------------------------
    "stiffness_robot": [
        "trial_id",
        "time_ms",
        "robot_time_s",
        "phase",
        "gripper_position",
        "gripper_velocity",
        "gripper_effort"
    ],

    # --------------------------------------------------------
    # Stiffness - Arduino FSR + Robot
    # --------------------------------------------------------
    "stiffness_combined": [
        "trial_id",
        "time_ms",
        "arduino_time_us",
        "phase",
        "fsr",
        "robot_time_ms",
        "time_gap_ms",
        "gripper_position",
        "gripper_velocity",
        "gripper_effort"
    ],

    # --------------------------------------------------------
    # Weight - Robot Joint Data
    # --------------------------------------------------------
    "weight_robot": [
        "trial_id",
        "time_ms",
        "robot_time_s",
        "phase",

        "gripper_position",
        "gripper_velocity",
        "gripper_effort"
    ]
}


# ============================================================
# 3. Trial Metadata Schema
# ============================================================

# 모든 감각의 정답 Label 및 Group ID 관리
#
# trial_id:
#   측정 1회 고유 ID
#
# cup_id:
#   실제 물체 또는 컵 개체 ID (이번 실험: CUP_A / CUP_B)
#   동일 컵을 재사용해도 cup_id는 변경하지 않는다.
#
# *_group_id:
#   감각별 실제 실험 준비 상태 및 반복 측정 식별자
#   Class Label 또는 물리적 컵 ID를 대신하는 값이 아니다.
#   다른 Block에서 같은 준비 상태/시료를 재사용하면 관련 ID를 유지한다.
#
# 회귀 정답:
#   liquid_temp_C, mass_g
#
# 분류 정답:
#   stiffness_label
#   material_label
#   content_label

TRIAL_COLUMNS = [
    "trial_id",
    "cup_id",

    "temp_group_id",
    "material_group_id",
    "content_group_id",
    "stiffness_group_id",
    "weight_group_id",

    "liquid_temp_C",

    "stiffness_label",
    "material_label",
    "content_label",

    "mass_g"
]


# ============================================================
# 3-1. Supplementary Metadata Schemas (fixed_cup_v2)
# ============================================================
# 기존 trials.csv는 12개 컬럼을 그대로 유지한다.
# experiment_details.csv: 실제 측정 1회당 한 행, trial_id로 연결.
# experiment_plan.csv: 측정 전 예약된 조건/분할. 실제 Target은 넣지 않는다.
# 이 파일은 스키마만 정의하며 CSV 생성/수정/분할을 수행하지 않는다.
#
# planned_trial_id: 최초 측정이면 trial_id와 동일. 재시도이면 최초 계획 ID.
# 실제 재시도는 새로운 trial_id로 저장하고 기존 예정 split을 상속한다.
# schema_profile: 새 실험의 경우 fixed_cup_v2. 구버전 데이터를 자동 변환하지 않는다.
# condition_id: 전체 계획에서 고유한 준비 조건 ID (예: B001_C01).
# repeat_id: 해당 condition_id 내부 반복 번호 (1부터 시작).
# experiment_block_id: 새롭게 준비한 실험 묶음. 단순 횟수로 바꾸지 않는다.
# surface_specimen_id: NATIVE_A/NATIVE_B 또는 실제 사포 조각 ID.
# content_sample_id: 실제 액체 시료 ID. 같은 시료를 재사용하면 유지한다.
# nominal_*: 선택적인 계획 목표값(미설정 시 CSV 빈칸). 실제 온도/질량을 대신하지 않는다.
# fixed_cup_v2의 실제 liquid_temp_C와 mass_g는 수집 시 반드시 입력한다.
# protocol_id: 실제 로봇/센서 측정 일정의 버전 식별자.

EXPERIMENT_DETAILS_COLUMNS = [
    "trial_id",
    "planned_trial_id",
    "schema_profile",
    "session_id",
    "experiment_block_id",
    "condition_id",
    "repeat_id",
    "surface_specimen_id",
    "content_sample_id",
    "nominal_temp_C",
    "nominal_mass_g",
    "ambient_temp_C",
    "liquid_temp_before_C",
    "liquid_temp_after_C",
    "empty_cup_mass_g",
    "fill_volume_ml",
    "cup_wall_material",
    "cup_wall_thickness_mm",
    "protocol_id",
    "notes",
]

# 이번 프로토콜에서 필요한 식별/계획 값. 실제 수치/시료 검증은 후속 모듈 담당.
EXPERIMENT_DETAILS_REQUIRED_COLUMNS = (
    "trial_id", "planned_trial_id", "schema_profile", "session_id",
    "experiment_block_id", "condition_id", "repeat_id",
    "surface_specimen_id", "content_sample_id", "protocol_id",
)

EXPERIMENT_PLAN_COLUMNS = [
    "trial_id",
    "schema_profile",
    "experiment_block_id",
    "condition_id",
    "repeat_id",
    "cup_id",
    "material_label",
    "content_label",
    "stiffness_label",
    "nominal_temp_C",
    "nominal_mass_g",
    "protocol_id",
    "planned_split",
]

PLANNED_SPLITS = ("train", "validation", "test")
# 데이터셋 입력 X에 보조 Metadata를 넣지 않도록 후속 계약에서 활용.
EXPERIMENT_METADATA_COLUMNS = frozenset(
    TRIAL_COLUMNS + EXPERIMENT_DETAILS_COLUMNS + EXPERIMENT_PLAN_COLUMNS
)


# ============================================================
# 4. Classification Label Definitions
# ============================================================
# v1: 이전 Pilot 및 기존 연구 설계의 Label 정의 보존.
# v2: 이번 두 컵 실험의 축소 Class Pool.
# 기존 ID의 의미는 변경하지 않는다. 삭제된 Class를 다른 Class로 매핑 금지.
# 기존 import 인터페이스는 유지하되 현재 활성 Class Pool은 v2로 변경한다.
# v1 기록을 재분석할 때는 이후 버전별 Dataset/Split 계약을 명시적으로 사용한다.

LEGACY_EXPERIMENT_PROFILE = "legacy_v1"
FIXED_CUP_EXPERIMENT_PROFILE = "fixed_cup_v2"
ACTIVE_EXPERIMENT_PROFILE = FIXED_CUP_EXPERIMENT_PROFILE

LEGACY_STIFFNESS_LABELS = {0: "Filament A", 1: "Filament B"}
LEGACY_MATERIAL_LABELS = {
    0: "Sandpaper", 1: "Filament A", 2: "Filament B", 3: "A4 Paper"
}
LEGACY_CONTENT_LABELS = {
    0: "Water", 1: "Cooking Oil", 2: "Honey", 3: "Stone", 4: "Slime"
}

FIXED_CUP_STIFFNESS_LABELS = {0: "Filament A", 1: "Filament B"}
FIXED_CUP_MATERIAL_LABELS = {0: "Sandpaper", 1: "Filament A", 2: "Filament B"}
FIXED_CUP_CONTENT_LABELS = {0: "Water", 1: "Cooking Oil", 2: "Honey"}

# 물리적인 Cup ID와 Target 사이의 가능한 조합.
CUP_STIFFNESS_LABELS = {"CUP_A": 0, "CUP_B": 1}
CUP_MATERIAL_LABELS = {
    "CUP_A": frozenset({0, 1}),
    "CUP_B": frozenset({0, 2}),
}


def get_label_definitions(profile=ACTIVE_EXPERIMENT_PROFILE):
    """프로필별 Label 사전의 독립적인 복사본을 반환한다."""
    if profile == LEGACY_EXPERIMENT_PROFILE:
        stiffness, material, content = (
            LEGACY_STIFFNESS_LABELS, LEGACY_MATERIAL_LABELS, LEGACY_CONTENT_LABELS
        )
    elif profile == FIXED_CUP_EXPERIMENT_PROFILE:
        stiffness, material, content = (
            FIXED_CUP_STIFFNESS_LABELS, FIXED_CUP_MATERIAL_LABELS, FIXED_CUP_CONTENT_LABELS
        )
    else:
        raise ValueError(f"Unknown experiment profile: {profile}")
    return {
        "stiffness": stiffness.copy(),
        "material": material.copy(),
        "content": content.copy(),
    }


_active_labels = get_label_definitions()
STIFFNESS_LABELS = _active_labels["stiffness"]
MATERIAL_LABELS = _active_labels["material"]
CONTENT_LABELS = _active_labels["content"]
LIQUID_CONTENT_LABELS = {0, 1, 2}


def validate_fixed_cup_labels(cup_id, stiffness_label, material_label, content_label):
    """새 실험의 물리적 조합을 검사한다. CSV 문자열은 호출자가 정수로 파싱한다."""
    if not isinstance(cup_id, str) or cup_id not in CUP_STIFFNESS_LABELS:
        raise ValueError(f"Unknown fixed cup: {cup_id}")
    for name, value, labels in (
        ("stiffness_label", stiffness_label, FIXED_CUP_STIFFNESS_LABELS),
        ("material_label", material_label, FIXED_CUP_MATERIAL_LABELS),
        ("content_label", content_label, FIXED_CUP_CONTENT_LABELS),
    ):
        if type(value) is not int or value not in labels:
            raise ValueError(f"Invalid {name}: {value}")
    if stiffness_label != CUP_STIFFNESS_LABELS[cup_id]:
        raise ValueError(f"Stiffness label does not match cup: {cup_id}")
    if material_label not in CUP_MATERIAL_LABELS[cup_id]:
        raise ValueError(f"Material label does not match cup: {cup_id}")
    return True


# ============================================================
# 5. Feature CSV Schema
# ============================================================

# 목적:
#   Raw Sensor Data 및 Robot Data로부터
#   머신러닝 입력 Feature를 추출한다.
#
# 공통:
#   trial_id
#   해당 감각의 group_id
#   정답 Label
#
# 현재:
#   Temperature, Material, Content, Stiffness, Weight
#
# 주의:
#   - Feature Schema는 출력 컬럼 정의만 담당
#   - 실제 Feature 계산은 preprocessing에서 수행
#   - NaN을 임의로 0으로 대체하지 않는다.
# ============================================================

FEATURE_SCHEMAS = {

    # --------------------------------------------------------
    # 1. Temperature - Regression
    #
    # Input:
    #   temperature CSV
    #
    # Baseline:
    #   temp_baseline (Schedule의 상대 측정 구간)
    #
    # Contact:
    #   temp_contact (Schedule의 상대 측정 구간)
    #
    # Target:
    #   liquid_temp_C
    # --------------------------------------------------------

    "temperature": [
        "trial_id",
        "temp_group_id",
        "liquid_temp_C",

        "T0",

        "deltaT5",
        "deltaT15",

        "slope_0_5",
        "slope_10_15"
    ],


    # --------------------------------------------------------
    # 2. Material - Classification
    #
    # Input:
    #   material_imu CSV
    #   material_fsr CSV
    #
    # Baseline:
    #   rub_settle
    #
    # Measurement:
    #   rub
    #
    # Target:
    #   material_label
    #
    # Group:
    #   material_group_id
    #
    # Features:
    #   IMU 6 + FSR 6 = 12
    # --------------------------------------------------------

    "material": [
        "trial_id",
        "material_group_id",
        "material_label",

        # IMU - Accelerometer
        "acc_rms",
        "acc_std",
        "acc_peak",
        "acc_range",

        # IMU - Gyroscope
        "gyro_rms",
        "gyro_std",

        # FSR
        "fsr_mean",
        "fsr_std",
        "fsr_rms",
        "fsr_range",
        "fsr_peak",
        "fsr_diff_rms"
    ],


    # --------------------------------------------------------
    # 3. Content - Classification
    #
    # Input:
    #   content CSV (Piezo)
    #
    # Phases:
    #   shake
    #   shake_stop
    #
    # Target:
    #   content_label
    #
    # Features:
    #   Shake 4 + Shake Stop 4 = 8
    # --------------------------------------------------------

    "content": [
        "trial_id",
        "content_group_id",
        "content_label",

        # Shake
        "shake_rms",
        "shake_std",
        "shake_peak",
        "shake_energy",

        # Shake Stop
        "stop_rms",
        "stop_std",
        "stop_peak",
        "stop_energy_ratio"
    ],

    # 4. Stiffness - Classification
    #
    # Input:
    #   stiffness_combined CSV
    #
    # Phase:
    #   squeeze (Schedule의 상대 측정 구간)
    #
    # Sensor:
    #   Arduino FSR
    #   Robot Gripper Position / Velocity / Effort
    #
    # Target:
    #   stiffness_label
    #
    # 주의:
    #   FSR은 현재 ADC Raw Value.
    #   실제 힘(N)으로 보정된 값이 아니다.
    # --------------------------------------------------------

    "stiffness": [
        "trial_id",
        "stiffness_group_id",
        "stiffness_label",

        # ----------------------------------------------
        # FSR Features
        # ----------------------------------------------
        "fsr_delta",
        "fsr_max",
        "fsr_mean",
        "fsr_std",
        "fsr_slope",
        "fsr_auc",

        # ----------------------------------------------
        # Gripper Position Features
        # ----------------------------------------------
        "position_delta",
        "position_range",

        # ----------------------------------------------
        # Gripper Effort Features
        # ----------------------------------------------
        "gripper_effort_mean",
        "gripper_effort_max",
        "gripper_effort_std",

        # ----------------------------------------------
        # FSR-Position Relationship
        # ----------------------------------------------
        "stiffness_proxy"
    ],

    # --------------------------------------------------------
    # 5. Weight - Regression
    #
    # Input:
    #   weight_robot CSV
    #
    # Phase:
    #   regrip_hold
    #   lift
    #   lift_hold
    #
    # Target:
    #   mass_g
    #
    # 주의:
    #   Effort의 실제 단위 확인 전까지
    #   current_mA 등의 이름으로 변경하지 않는다.
    #
    #   regrip_hold는 무부하 상태가 아니므로
    #   이를 무부하 Baseline으로 사용하지 않는다.
    # --------------------------------------------------------

    "weight": [
        "trial_id",
        "weight_group_id",
        "mass_g",

        # Gripper Joint 1: same feature definitions as before, one channel.
        "gripper_effort_mean",
        "gripper_effort_std",
        "gripper_effort_max",
        "gripper_lift_effort_peak",
        "gripper_position_mean"
    ]
}


# ============================================================
# 6. Schema Access Functions
# ============================================================

def get_raw_schema(sensor_name):
    """
    Arduino Raw CSV 컬럼 반환.
    """

    if sensor_name not in RAW_SCHEMAS:
        raise ValueError(
            f"Unknown raw sensor: {sensor_name}"
        )

    return RAW_SCHEMAS[sensor_name].copy()


def get_robot_schema(sensor_name):
    """
    Robot CSV 컬럼 반환.
    """

    if sensor_name not in ROBOT_SCHEMAS:
        raise ValueError(
            f"Unknown robot sensor: {sensor_name}"
        )

    return ROBOT_SCHEMAS[sensor_name].copy()


def get_feature_schema(modality):
    """
    감각별 Feature CSV 컬럼 반환.
    """

    if modality not in FEATURE_SCHEMAS:
        raise ValueError(
            f"Unknown modality: {modality}"
        )

    return FEATURE_SCHEMAS[modality].copy()


def get_trial_schema():
    """
    Trial Metadata CSV 컬럼 반환.
    """

    return TRIAL_COLUMNS.copy()


def get_experiment_details_schema():
    """실제 측정의 보조 Metadata CSV 컬럼 반환."""
    return EXPERIMENT_DETAILS_COLUMNS.copy()


def get_experiment_plan_schema():
    """실험 전 계획 CSV 컬럼 반환."""
    return EXPERIMENT_PLAN_COLUMNS.copy()


# ============================================================
# 7. Test Execution
# ============================================================

def self_test():
    """파일을 읽거나 쓰지 않는 정적 스키마 검사."""
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def reject(name, fn):
        try:
            fn()
        except ValueError:
            checks.append(name)
        else:
            raise AssertionError(name)

    check("original trial columns", TRIAL_COLUMNS == [
        "trial_id", "cup_id", "temp_group_id", "material_group_id",
        "content_group_id", "stiffness_group_id", "weight_group_id",
        "liquid_temp_C", "stiffness_label", "material_label", "content_label", "mass_g"
    ])
    check("active pool 3/3/2", (len(MATERIAL_LABELS), len(CONTENT_LABELS), len(STIFFNESS_LABELS)) == (3, 3, 2))
    check("legacy pool 4/5/2", (len(LEGACY_MATERIAL_LABELS), len(LEGACY_CONTENT_LABELS), len(LEGACY_STIFFNESS_LABELS)) == (4, 5, 2))
    check("unchanged retained IDs", all(
        v == get_label_definitions(LEGACY_EXPERIMENT_PROFILE)[m][k]
        for m, labels in get_label_definitions().items() for k, v in labels.items()
    ))
    check("all active content is liquid", set(CONTENT_LABELS) == LIQUID_CONTENT_LABELS)
    check("removed labels absent", 3 not in MATERIAL_LABELS and not ({3, 4} & set(CONTENT_LABELS)))
    check("five raw schemas", set(RAW_SCHEMAS) == {"temperature", "material_imu", "material_fsr", "content", "stiffness_fsr"})
    check("three robot schemas", set(ROBOT_SCHEMAS) == {"stiffness_robot", "stiffness_combined", "weight_robot"})
    counts = {m: len(c) - 3 for m, c in FEATURE_SCHEMAS.items()}
    check("baseline feature counts", counts == {"temperature": 5, "material": 12, "content": 8, "stiffness": 12, "weight": 5})
    check("baseline total 42", sum(counts.values()) == 42)
    check("unique columns", all(len(c) == len(set(c)) for c in (
        *RAW_SCHEMAS.values(), *ROBOT_SCHEMAS.values(), *FEATURE_SCHEMAS.values(),
        TRIAL_COLUMNS, EXPERIMENT_DETAILS_COLUMNS, EXPERIMENT_PLAN_COLUMNS
    )))
    check("details join and retry provenance", EXPERIMENT_DETAILS_COLUMNS[:3] == ["trial_id", "planned_trial_id", "schema_profile"])
    check("required details declared", set(EXPERIMENT_DETAILS_REQUIRED_COLUMNS) <= set(EXPERIMENT_DETAILS_COLUMNS))
    check("nominal targets optional but columns retained", all(
        c in EXPERIMENT_DETAILS_COLUMNS and c in EXPERIMENT_PLAN_COLUMNS
        and c not in EXPERIMENT_DETAILS_REQUIRED_COLUMNS
        for c in ("nominal_temp_C", "nominal_mass_g")
    ))
    check("actual targets absent in plan", not ({"liquid_temp_C", "mass_g"} & set(EXPERIMENT_PLAN_COLUMNS)))
    check("plan carries conditions and split", {"trial_id", "experiment_block_id", "condition_id", "repeat_id", "protocol_id", "planned_split"} <= set(EXPERIMENT_PLAN_COLUMNS))
    check("metadata excluded from registered X names", not any(EXPERIMENT_METADATA_COLUMNS.intersection(c[3:]) for c in FEATURE_SCHEMAS.values()))
    check("valid 12 cup surface liquid combinations", all(
        validate_fixed_cup_labels(cup, stiff, mat, content)
        for cup, stiff in CUP_STIFFNESS_LABELS.items()
        for mat in CUP_MATERIAL_LABELS[cup] for content in CONTENT_LABELS
    ))
    reject("wrong native surface A", lambda: validate_fixed_cup_labels("CUP_A", 0, 2, 0))
    reject("wrong native surface B", lambda: validate_fixed_cup_labels("CUP_B", 1, 1, 1))
    reject("wrong stiffness", lambda: validate_fixed_cup_labels("CUP_A", 1, 0, 0))
    reject("unknown cup", lambda: validate_fixed_cup_labels("CUP_C", 0, 0, 0))
    reject("removed paper", lambda: validate_fixed_cup_labels("CUP_A", 0, 3, 0))
    reject("removed stone", lambda: validate_fixed_cup_labels("CUP_A", 0, 0, 3))
    reject("removed slime", lambda: validate_fixed_cup_labels("CUP_B", 1, 0, 4))
    reject("boolean label", lambda: validate_fixed_cup_labels("CUP_A", False, 0, 0))
    reject("unparsed CSV label", lambda: validate_fixed_cup_labels("CUP_A", 0, "0", 0))
    reject("unknown experiment profile", lambda: get_label_definitions("unknown"))
    labels = get_label_definitions()
    labels["content"].clear()
    check("label copy isolation", len(get_label_definitions()["content"]) == 3)
    for name, getter, original in (
        ("trial", get_trial_schema, TRIAL_COLUMNS),
        ("details", get_experiment_details_schema, EXPERIMENT_DETAILS_COLUMNS),
        ("plan", get_experiment_plan_schema, EXPERIMENT_PLAN_COLUMNS),
    ):
        returned = getter()
        returned.clear()
        check(f"{name} schema copy isolation", getter() == original and bool(original))
    print(f"Self-test PASS | {len(checks)} checks")
    for name in checks:
        print(f"  [PASS] {name}")
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CDP Data Schema")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        print("=== CDP Data Schema ===")
        print(f"Active experiment profile: {ACTIVE_EXPERIMENT_PROFILE}")
        for title, schemas in (("Arduino Raw Sensor Data", RAW_SCHEMAS), ("Robot Data", ROBOT_SCHEMAS), ("Feature Data", FEATURE_SCHEMAS)):
            print(f"\n[{title}]")
            for name, columns in schemas.items():
                print(f"{name}: {columns}")
        print("\n[Trial Metadata]")
        print(TRIAL_COLUMNS)
        print("\n[Experiment Details]")
        print(EXPERIMENT_DETAILS_COLUMNS)
        print("\n[Experiment Plan]")
        print(EXPERIMENT_PLAN_COLUMNS)
        print("\n[Active Classification Labels]")
        for name, labels in get_label_definitions().items():
            print(f"{name}: {labels}")
        print("\n[Legacy Classification Labels - reference only]")
        for name, labels in get_label_definitions(LEGACY_EXPERIMENT_PROFILE).items():
            print(f"{name}: {labels}")
