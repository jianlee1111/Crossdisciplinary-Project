# ============================================================
# CDP - Editable Experiment Schedule
#
# 실행: python -m configs.experiment_schedule
# 다른 코드에서 import하면 입력 메뉴는 실행되지 않는다.
# 모든 시간 단위: 초(s)
# ============================================================

import copy
import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name('experiment_schedule.json')

DEFAULT_CONFIG = {
    'version': 1,
            'steps': [
        # Initial Approach
        {'phase': 'open', 'duration': 3.0},
        {'phase': 'level', 'duration': 5.0},
        {'phase': 'reach_j3', 'duration': 6.0},
        {'phase': 'reach_j2', 'duration': 6.0},
        {'phase': 'j4_after', 'duration': 4.0},
        {'phase': 'pre_move', 'duration': 4.0},
        {'phase': 'settle', 'duration': 2.0},

        # Temperature
        {'phase': 'approach', 'duration': 7.5},
        {'phase': 'hold', 'duration': 25.0},

        # Stiffness
        {'phase': 'squeeze', 'duration': 20.0},
        {'phase': 'squeeze_hold', 'duration': 6.0},

        # Material Preparation
        {'phase': 'retreat_open', 'duration': 3.0},
        {'phase': 'retreat', 'duration': 3.4},
        {'phase': 'tip_close', 'duration': 4.0},

        # Material
        {'phase': 'rub_settle', 'duration': 1.0},
        {'phase': 'rub', 'duration': 18.0},

        # Regrip Preparation
        {'phase': 'release2', 'duration': 3.0},
        {'phase': 'advance', 'duration': 3.4},

        # Weight
        {'phase': 'regrip', 'duration': 4.0},
        {'phase': 'regrip_hold', 'duration': 2.0},
        {'phase': 'lift', 'duration': 6.0},
        {'phase': 'lift_hold', 'duration': 3.0},

        # Content
        {'phase': 'shake', 'duration': 3.5},
        {'phase': 'shake_stop', 'duration': 2.0},

        # Finish
        {'phase': 'lower', 'duration': 6.0},
        {'phase': 'release', 'duration': 3.0},
        {'phase': 'home', 'duration': 6.0},
    ],
    # 각 윈도우의 offset은 해당 phase 시작을 0초로 본 상대 시간.
    # end_offset=null이면 해당 phase의 끝까지 저장.
    
    'windows': [
        # ====================================================
        # 1. Temperature
        # Robot Hold Phase: 25초
        # Baseline: 5초 / Contact: 15초
        # ====================================================
        {
            'name': 'temperature_baseline',
            'sensor': 'T',
            'phase': 'hold',
            'output': 'temperature',
            'csv_phase': 'temp_baseline',
            'start_offset': 0.0,
            'end_offset': 5.0
        },
        {
            'name': 'temperature_contact',
            'sensor': 'T',
            'phase': 'hold',
            'output': 'temperature',
            'csv_phase': 'temp_contact',
            'start_offset': 5.0,
            'end_offset': 25.0
        },

        # ====================================================
        # 2. Stiffness - FSR
        # Robot Squeeze Phase: 16초
        # Sensor Measurement: 8초
        # ====================================================
        {
            'name': 'stiffness_fsr',
            'sensor': 'A',
            'phase': 'squeeze',
            'output': 'stiffness_fsr',
            'csv_phase': 'squeeze',
            'start_offset': 0.0,
            'end_offset': 8.0
        },

        # ====================================================
        # 3. Material - Baseline
        # Rub Settle: 1초
        # ====================================================
        {
            'name': 'material_fsr_settle',
            'sensor': 'A',
            'phase': 'rub_settle',
            'output': 'material_fsr',
            'csv_phase': 'rub_settle',
            'start_offset': 0.0,
            'end_offset': 1.0
        },
        {
            'name': 'material_imu_settle',
            'sensor': 'B',
            'phase': 'rub_settle',
            'output': 'material_imu',
            'csv_phase': 'rub_settle',
            'start_offset': 0.0,
            'end_offset': 1.0
        },

        # ====================================================
        # 4. Material - Rub
        # Rub: 18초
        # ====================================================
        {
            'name': 'material_fsr_rub',
            'sensor': 'A',
            'phase': 'rub',
            'output': 'material_fsr',
            'csv_phase': 'rub',
            'start_offset': 0.0,
            'end_offset': 18.0
        },
        {
            'name': 'material_imu_rub',
            'sensor': 'B',
            'phase': 'rub',
            'output': 'material_imu',
            'csv_phase': 'rub',
            'start_offset': 0.0,
            'end_offset': 18.0
        },

        # ====================================================
        # 5. Content - Shake
        # Shake: 3.5초
        # ====================================================
        {
            'name': 'content',
            'sensor': 'A',
            'phase': 'shake',
            'output': 'content',
            'csv_phase': 'shake',
            'start_offset': 0.0,
            'end_offset': 3.5
        },

        # ====================================================
        # 6. Content - Shake Stop
        # Shake Stop: 2초
        # ====================================================
        {
            'name': 'content_stop',
            'sensor': 'A',
            'phase': 'shake_stop',
            'output': 'content',
            'csv_phase': 'shake_stop',
            'start_offset': 0.0,
            'end_offset': 2.0
        }
    ]
}

VALID_OUTPUT_SENSORS = {
    'stiffness_fsr': 'A',
    'material_fsr': 'A',
    'material_imu': 'B',
    'content': 'A',
    'temperature': 'T',
}


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_config(config):
    """잘못된 설정은 저장 및 측정에 사용하지 않는다."""
    if not isinstance(config, dict) or config.get('version') != 1:
        raise ValueError('Unsupported schedule format/version.')
    steps = config.get('steps')
    windows = config.get('windows')
    if not isinstance(steps, list) or not steps or not isinstance(windows, list):
        raise ValueError('steps/windows must be lists.')

    durations = {}
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError('Invalid step.')
        phase, duration = step.get('phase'), step.get('duration')
        if not isinstance(phase, str) or not phase or phase in durations:
            raise ValueError(f'Duplicate/invalid phase: {phase}')
        if not _finite_number(duration) or duration <= 0:
            raise ValueError(f'Invalid duration for {phase}: {duration}')
        durations[phase] = float(duration)

    seen_names = set()
    for w in windows:
        if not isinstance(w, dict):
            raise ValueError('Invalid window.')
        name = w.get('name')
        if not isinstance(name, str) or not name or name in seen_names:
            raise ValueError(f'Duplicate/invalid window name: {name}')
        seen_names.add(name)
        phase = w.get('phase')
        out = w.get('output')
        sensor = w.get('sensor')
        start, end = w.get('start_offset'), w.get('end_offset')
        if phase not in durations:
            raise ValueError(f'{name}: phase not found: {phase}')
        if out not in VALID_OUTPUT_SENSORS or VALID_OUTPUT_SENSORS[out] != sensor:
            raise ValueError(f'{name}: invalid output / sensor combination')
        if not isinstance(w.get('csv_phase'), str) or not w['csv_phase']:
            raise ValueError(f'{name}: invalid csv_phase')
        if not _finite_number(start) or start < 0:
            raise ValueError(f'{name}: invalid start_offset')
        end_actual = durations[phase] if end is None else end
        if not _finite_number(end_actual) or not (start < end_actual <= durations[phase]):
            raise ValueError(
                f'{name}: window [{start}, {end_actual}] exceeds '
                f'phase duration {durations[phase]}s'
            )

    # 같은 출력 CSV/센서에 중복되는 측정 윈도우는 허용하지 않음.
    for i, a in enumerate(windows):
        for b in windows[i + 1:]:
            if a['sensor'] != b['sensor'] or a['output'] != b['output']:
                continue
            if a['phase'] != b['phase']:
                continue
            a_end = durations[a['phase']] if a['end_offset'] is None else a['end_offset']
            b_end = durations[b['phase']] if b['end_offset'] is None else b['end_offset']
            if max(a['start_offset'], b['start_offset']) < min(a_end, b_end):
                raise ValueError(f'Overlapping windows: {a["name"]}, {b["name"]}')

    return config


@lru_cache(maxsize=1)
def _load_cached_config():
    """실험 중 반복적인 JSON 디스크 읽기 방지."""
    if not CONFIG_PATH.exists():
        config = copy.deepcopy(DEFAULT_CONFIG)
    else:
        with CONFIG_PATH.open('r', encoding='utf-8-sig') as f:
            config = json.load(f)
    return validate_config(config)


def load_config():
    """파일이 없으면 기본 설정 사용, 항상 복사본 반환."""
    return copy.deepcopy(_load_cached_config())


def save_config(config):
    """같은 폴더에 임시 저장한 후 원자적으로 교체."""
    validate_config(config)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=CONFIG_PATH.parent,
            prefix='schedule_', suffix='.tmp', delete=False
        ) as f:
            temporary = Path(f.name)
            json.dump(config, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, CONFIG_PATH)
        _load_cached_config.cache_clear()
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def build_schedule(config=None):
    config = load_config() if config is None else validate_config(config)
    current = 0.0
    result = []
    for step in config['steps']:
        duration = float(step['duration'])
        # 기존 main.py에서 사용하는 phase/modality/start/end/duration 형식 유지.
        modalities = sorted({
            w['output'].split('_')[0]
            for w in config['windows'] if w['phase'] == step['phase']
        })
        result.append({
            'phase': step['phase'], 'modality': ','.join(modalities) or None,
            'duration': duration, 'start': current, 'end': current + duration
        })
        current += duration
    return result


def get_total_duration():
    schedule = build_schedule()
    return schedule[-1]['end'] if schedule else 0.0


def get_current_phase(elapsed_time):
    if not _finite_number(elapsed_time) or elapsed_time < 0:
        return None
    for step in build_schedule():
        if step['start'] <= elapsed_time < step['end']:
            return step
    return None


def build_measurement_windows(config=None):
    config = load_config() if config is None else validate_config(config)
    phases = {step['phase']: step for step in build_schedule(config)}
    result = []
    for w in config['windows']:
        phase = phases[w['phase']]
        result.append({
            **w,
            'start': phase['start'] + w['start_offset'],
            'end': phase['start'] + (
                phase['duration'] if w['end_offset'] is None else w['end_offset']
            )
        })
    return sorted(result, key=lambda x: (x['start'], x['name']))


def get_measurement_windows(sensor_type, elapsed_time):
    """해당 시각에 저장할 측정 윈도우 목록 (A/B/T)."""
    if not _finite_number(elapsed_time) or elapsed_time < 0:
        return []
    return [
        w for w in build_measurement_windows()
        if w['sensor'] == sensor_type and w['start'] <= elapsed_time < w['end']
    ]


def get_temperature_phase(elapsed_time):
    """기존 코드에서 온도 Phase만 요구할 때 사용하는 호환 함수."""
    rules = get_measurement_windows('T', elapsed_time)
    return rules[0]['csv_phase'] if rules else None


def show_config(config):
    steps = build_schedule(config)
    windows = build_measurement_windows(config)
    print('\n=== 현재 로봇 동작 일정 ===')
    for i, s in enumerate(steps, 1):
        print(f'{i:2d}. {s["phase"]:15s} {s["start"]:6.2f} ~ {s["end"]:6.2f}s  (지속 {s["duration"]:5.2f}s)')
    print(f'총 실험 시간: {steps[-1]["end"]:.2f}초')
    print('\n=== 센서 측정 구간 ===')
    for i, w in enumerate(windows, 1):
        print(f'{i:2d}. {w["name"]:23s} {w["start"]:6.2f} ~ {w["end"]:6.2f}s  [{w["sensor"]} -> {w["output"]}]')
    print(f'\n설정 파일: {CONFIG_PATH}')


def _read_index(prompt, maximum):
    value = input(prompt).strip()
    if not value.isdigit() or not (1 <= int(value) <= maximum):
        raise ValueError(f'1부터 {maximum}까지의 번호를 입력해 주세요.')
    return int(value) - 1


def _read_nonnegative(prompt):
    value = float(input(prompt).strip())
    if not math.isfinite(value) or value < 0:
        raise ValueError('0 이상의 유한한 숫자를 입력해 주세요.')
    return value


def _edit_step(config):
    for i, step in enumerate(config['steps'], 1):
        print(f'{i:2d}. {step["phase"]:15s} {step["duration"]}초')
    idx = _read_index('변경할 동작 번호: ', len(config['steps']))
    config['steps'][idx]['duration'] = _read_nonnegative('새 지속 시간(초, 0보다 커야 함): ')


def _edit_temperature_split(config):
    baseline = next(w for w in config['windows'] if w['name'] == 'temperature_baseline')
    contact = next(w for w in config['windows'] if w['name'] == 'temperature_contact')
    if baseline['phase'] != contact['phase']:
        raise ValueError('Baseline과 Contact가 같은 Phase에 있어야 합니다.')
    print(f'현재 Baseline 시작 offset: {baseline["start_offset"]}초')
    print(f'현재 Baseline 끝 offset: {baseline["end_offset"]}초')
    print(f'현재 Contact 끝 offset: {contact["end_offset"]} (None이면 Hold 종료)')
    start = _read_nonnegative('Baseline 시작 offset(Phase 시작 기준 초): ')
    length = _read_nonnegative('Baseline 길이(초, 0보다 커야 함): ')
    end = start + length
    baseline['start_offset'] = start
    baseline['end_offset'] = end
    contact['start_offset'] = end  # 이어 붙이기
    raw_end = input('Contact 끝 offset(초, Enter=Phase 끝까지): ').strip()
    contact['end_offset'] = None if raw_end == '' else float(raw_end)


def _edit_window(config):
    for i, w in enumerate(config['windows'], 1):
        print(f'{i:2d}. {w["name"]:23s} {w["phase"]} + {w["start_offset"]} ~ {w["end_offset"]}')
    idx = _read_index('수정할 측정 윈도우 번호: ', len(config['windows']))
    w = config['windows'][idx]
    print(f'선택: {w["name"]} / {w["phase"]} / {w["sensor"]}')
    w['start_offset'] = _read_nonnegative('새 시작 offset(초): ')
    raw_end = input('새 종료 offset(초, Enter=Phase 끝): ').strip()
    w['end_offset'] = None if raw_end == '' else float(raw_end)
    print('주의: 온도 Baseline과 Contact 경계는 메뉴 2에서 함께 수정하는 것을 권장합니다.')


def interactive_editor():
    config = copy.deepcopy(load_config())
    while True:
        show_config(config)
        print('\n[1] 동작 지속 시간 변경')
        print('[2] 온도 Baseline 시작·길이 / Contact 끝 변경')
        print('[3] 개별 센서 측정 윈도우 시작·끝 변경')
        print('[4] 변경 사항 저장하고 종료')
        print('[0] 저장하지 않고 종료')
        choice = input('선택: ').strip()
        if choice == '0':
            print('변경 사항 저장하지 않음.')
            return
        if choice == '4':
            try:
                save_config(config)
            except (ValueError, TypeError) as error:
                print(f'[ERROR] 저장 불가: {error}')
                continue
            print(f'[SAVED] {CONFIG_PATH}')
            return
        candidate = copy.deepcopy(config)
        try:
            if choice == '1':
                _edit_step(candidate)
            elif choice == '2':
                _edit_temperature_split(candidate)
            elif choice == '3':
                _edit_window(candidate)
            else:
                print('메뉴 번호를 선택해 주세요.')
                continue
            validate_config(candidate)
            config = candidate
            print('[OK] 변경 사항 반영됨. 저장하려면 메뉴 4를 선택하세요.')
        except (ValueError, TypeError, StopIteration) as error:
            print(f'[ERROR] 변경 취소: {error}')


if __name__ == '__main__':
    try:
        interactive_editor()
    except KeyboardInterrupt:
        print('\n중단됨. 아직 저장하지 않은 변경은 폐기됩니다.')
