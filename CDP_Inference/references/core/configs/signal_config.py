"""CDP Stage 10-1: signal-processing configuration and validation.

Place in configs/signal_config.py. Standard library only; no CSV processing.
    python -m configs.signal_config --check
    python -m configs.signal_config --show
    python -m configs.signal_config --write-template configs/signal_profiles/baseline.json
    python -m configs.signal_config --config PATH.json --check
    python -m configs.signal_config --self-test

The baseline profile is identity/pass-through. Diagnostic thresholds are NOT
permission to change samples. An enabled profile is a proposal, not an EDA or
runtime validation result. The future signal engine must honor SAFETY_RULES.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

CONFIG_VERSION = 1
PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_DIR / 'data' / 'processed'
OUTPUT_DIR = PROJECT_DIR / 'data' / 'signals'
MODALITIES = ('temperature', 'material', 'content', 'stiffness', 'weight')

# Development-only frequency branch. Kept separate from baseline config hash.
# Fixed engineering candidates; not selected from target labels.
FREQUENCY_BRANCH = dict(phases={'material_imu': ('rub',), 'content': ('shake', 'shake_stop')},
                        intermediate_factor=2., gap_periods=3., window_s=1., overlap_fraction=.5)


# Mirrors the current preprocessing / EDA dataset contracts without importing
# matplotlib, numpy or an EDA module. Nominal rates are diagnostic references.
def _spec(modality, suffix, clock, divisor, hz, phases, columns, reference,
          derived, resample_allowed=True, matching_gap_ms=None):
    return dict(modality=modality, folder=modality, suffix=suffix,
                timestamp=clock, timestamp_divisor=divisor, nominal_hz=hz,
                phases=tuple(phases), measured_columns=tuple(columns),
                reference_phase=reference, derived_columns=tuple(derived),
                resample_allowed=resample_allowed, matching_gap_ms=matching_gap_ms)

_AXES = ('ax', 'ay', 'az', 'gx', 'gy', 'gz')
_EFFORTS = ('gripper_effort',)
DATASETS = {
    'temperature': _spec('temperature', '_temperature.csv', 'arduino_time_us', 1e6, 4.,
                         ('temp_baseline', 'temp_contact'), ('temp_C',), 'temp_baseline',
                         ('time_in_phase_s', 'contact_time_s', 'T0_C', 'delta_temp_C')),
    'material_imu': _spec('material', '_material_imu.csv', 'arduino_time_us', 1e6, 200.,
                          ('rub_settle', 'rub'), _AXES, 'rub_settle',
                          ('time_in_phase_s', 'rub_time_s') + tuple(c+'_baseline' for c in _AXES)
                          + tuple(c+'_corrected' for c in _AXES) + ('acc_corrected_magnitude',)),
    'material_fsr': _spec('material', '_material_fsr.csv', 'arduino_time_us', 1e6, 50.,
                          ('rub_settle', 'rub'), ('fsr',), 'rub_settle',
                          ('time_in_phase_s', 'rub_time_s', 'fsr_baseline', 'fsr_corrected')),
    'content': _spec('content', '_content.csv', 'arduino_time_us', 1e6, 500.,
                     ('shake', 'shake_stop'), ('piezo',), None,
                     ('time_in_phase_s', 'shake_time_s', 'stop_time_s')),
    'stiffness': _spec('stiffness', '_stiffness_combined.csv', 'arduino_time_us', 1e6, 50.,
                       ('squeeze',), ('fsr', 'gripper_position', 'gripper_velocity', 'gripper_effort'),
                       None, ('squeeze_time_s', 'fsr_baseline', 'fsr_delta',
                              'gripper_position_baseline', 'gripper_position_delta',
                              'gripper_effort_baseline', 'gripper_effort_delta'),
                       resample_allowed=False, matching_gap_ms=80.),
    'weight': _spec('weight', '_weight_robot.csv', 'robot_time_s', 1., None,
                     ('regrip_hold', 'lift', 'lift_hold'),
                     ('gripper_position', 'gripper_velocity', 'gripper_effort'),
                     'regrip_hold', ('time_in_phase_s', 'lift_time_s')
                     + tuple(c+s for c in _EFFORTS for s in ('_baseline', '_delta'))),
}

# Fixed engine contract, not user-tunable defaults. Runtime checks still needed.
SAFETY_RULES = {
    'preserve_raw_and_processed': True,
    'output_separate_profile_run': True,
    'process_within_phase_only': True,
    'no_extrapolation': True,
    'never_bridge_unapproved_gaps': True,
    'never_automatically_delete_spike_candidates': True,
    'preserve_absolute_amplitude_unless_explicit_transform': True,
    'no_per_trial_minmax_or_zscore': True,
    'filter_contiguous_segments_only': True,
    'check_actual_nyquist_and_sampling_jitter': True,
    'require_antialias_before_downsampling': True,
    'preserve_robot_matching_provenance': True,
    'recompute_dependent_columns_if_inputs_change': True,
    'record_generated_samples_and_transform_status': True,
    'no_silent_fallback_on_failed_transform': True,
}

# Baseline intentionally contains no chosen processing parameters. EDA screening
# constants are copied from the current code, not estimates of physical noise.
DIAGNOSTIC_DEFAULTS = dict(gap_factor=3.0, spike_z=6.0, min_spike_samples=8,
                           fft_min_samples=32, fft_max_relative_jitter=0.05)


def _dataset_defaults():
    return {
        # Fill bounded missing/nonfinite VALUES at original sample timestamps.
        # This does NOT generate missing rows. max_gap_s = bracketing time span.
        'interpolation': dict(enabled=False, method=None, phases=[], columns=[], max_gap_s=None),
        # Create a uniform phase-local grid for ALL measured channels; preserve
        # source provenance separately. No extrapolation or bridging long gaps.
        'resampling': dict(enabled=False, method=None, phases=[], target_hz=None, max_gap_s=None),
        # Explicit channel/phase scope. Zero-phase Butterworth is offline only.
        'filtering': dict(enabled=False, method=None, phases=[], columns=[], cutoff_hz=None,
                          order=None, window_samples=None, max_relative_jitter=None),
        # Optional additive AC channel (piezo_ac); never overwrite piezo.
        'dc_removal': dict(enabled=False, method=None, phases=[]),
    }


def default_config():
    """Fresh independent configuration; never mutate a shared default dict."""
    return dict(version=CONFIG_VERSION, profile='baseline',
                diagnostics=copy.deepcopy(DIAGNOSTIC_DEFAULTS),
                datasets={name: _dataset_defaults() for name in DATASETS})


class ConfigError(ValueError):
    """Invalid or unsupported signal-processing configuration."""


def _require(condition, path, message):
    if not condition:
        raise ConfigError(f'{path}: {message}')


def _number(value, path, *, lower=0., upper=None, inclusive=False):
    _require(type(value) in (int, float), path, 'expected a finite number (not bool)')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    _require(finite, path, 'expected a finite number')
    _require(value >= lower if inclusive else value > lower, path,
             f'must be {">=" if inclusive else ">"} {lower}')
    if upper is not None:
        _require(value <= upper, path, f'must be <= {upper}')
    return value


def _integer(value, path, minimum=1):
    _require(type(value) is int and value >= minimum, path, f'expected integer >= {minimum}')
    return value


def _scope(values, allowed, path, enabled):
    _require(type(values) is list, path, 'expected a JSON list')
    _require(all(type(v) is str and v in allowed for v in values), path,
             f'allowed values: {", ".join(allowed)}')
    _require(len(values) == len(set(values)), path, 'duplicate entries')
    if enabled:
        _require(bool(values), path, 'explicit nonempty scope required when enabled')


def _merge(base, override, path='config'):
    """Strict deep merge; reject misspelled keys instead of ignoring them."""
    _require(type(override) is dict, path, 'expected an object')
    result = copy.deepcopy(base)
    for key, value in override.items():
        _require(key in base, f'{path}.{key}', 'unknown key')
        result[key] = (_merge(base[key], value, f'{path}.{key}')
                       if isinstance(base[key], dict) else copy.deepcopy(value))
    return result


def _method(value, allowed, path, enabled):
    _require(value is None or (type(value) is str and value in allowed), path,
             f'allowed methods: {", ".join(allowed)} or null')
    if enabled:
        _require(value is not None, path, 'method required when enabled')


def _cutoff(value, method, path):
    if method == 'butter_bandpass':
        _require(type(value) is list and len(value) == 2, path, 'expected [low_hz, high_hz]')
        low, high = (_number(v, f'{path}[{i}]') for i, v in enumerate(value))
        _require(low < high, path, 'low_hz must be < high_hz')
        return high
    return _number(value, path)


def validate_config(config):
    """Validate a complete resolved config. Return warnings, raise ConfigError.

    Static validation cannot know measured sample rates, gaps or segment sizes.
    Those checks are mandatory in Stage 10-2/10-8, not waived by this function.
    """
    template = default_config()
    resolved = _merge(template, config)
    _require(resolved == config, 'config', 'incomplete configuration; use resolve_config()')
    _require(type(config['version']) is int and config['version'] == CONFIG_VERSION,
             'version', f'expected {CONFIG_VERSION}')
    profile = config['profile']
    _require(type(profile) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', profile) is not None,
             'profile', 'use 1-64 letters, numbers, underscores or hyphens')
    # Profile names become directory names on Windows.
    _require(profile.upper() not in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
                                     *(f'LPT{i}' for i in range(1, 10))}, 'profile', 'reserved Windows name')
    d = config['diagnostics']
    _number(d['gap_factor'], 'diagnostics.gap_factor', lower=1.)
    _number(d['spike_z'], 'diagnostics.spike_z')
    _integer(d['min_spike_samples'], 'diagnostics.min_spike_samples', 3)
    _integer(d['fft_min_samples'], 'diagnostics.fft_min_samples', 4)
    _number(d['fft_max_relative_jitter'], 'diagnostics.fft_max_relative_jitter', upper=1., inclusive=True)
    warnings = []
    if d != DIAGNOSTIC_DEFAULTS:
        warnings.append('Diagnostics differ from current EDA defaults; report comparisons may differ.')
    for name, opts in config['datasets'].items():
        spec = DATASETS[name]
        prefix = f'datasets.{name}'
        for key, opt in opts.items():
            path = f'{prefix}.{key}'
            _require(type(opt['enabled']) is bool, path+'.enabled', 'expected true or false')
            _scope(opt['phases'], spec['phases'], path+'.phases', opt['enabled'])
            if 'columns' in opt:
                _scope(opt['columns'], spec['measured_columns'], path+'.columns', opt['enabled'])
            if opt['enabled'] and spec['reference_phase'] in opt['phases'] and key != 'dc_removal':
                warnings.append(f'{path}: reference phase selected; dependent baselines must be recomputed.')
        interp = opts['interpolation']; p = prefix+'.interpolation'
        _method(interp['method'], ('linear',), p+'.method', interp['enabled'])
        if interp['enabled'] or interp['max_gap_s'] is not None:
            _number(interp['max_gap_s'], p+'.max_gap_s')
        rs = opts['resampling']; p = prefix+'.resampling'
        _method(rs['method'], ('linear',), p+'.method', rs['enabled'])
        if rs['enabled'] or rs['target_hz'] is not None:
            _number(rs['target_hz'], p+'.target_hz')
        if rs['enabled'] or rs['max_gap_s'] is not None:
            _number(rs['max_gap_s'], p+'.max_gap_s')
        if rs['enabled']:
            _require(spec['resample_allowed'], p, 'combined stiffness timestamps must retain original pairing')
            warnings.append(f'{p}: runtime grid/gap/provenance checks required; downsampling requires anti-alias protection.')
        filt = opts['filtering']; p = prefix+'.filtering'; method = filt['method']
        butter = ('butter_lowpass', 'butter_highpass', 'butter_bandpass')
        _method(method, butter+('median', 'moving_average'), p+'.method', filt['enabled'])
        if filt['enabled'] or filt['max_relative_jitter'] is not None:
            _number(filt['max_relative_jitter'], p+'.max_relative_jitter', upper=1., inclusive=True)
        if filt['enabled'] or method is not None:
            if method in butter:
                _require(filt['window_samples'] is None, p+'.window_samples', 'not used for Butterworth')
                if filt['enabled'] or filt['order'] is not None:
                    _integer(filt['order'], p+'.order')
                if filt['enabled'] or filt['cutoff_hz'] is not None:
                    high = _cutoff(filt['cutoff_hz'], method, p+'.cutoff_hz')
                    if filt['enabled'] and rs['enabled'] and set(filt['phases']) & set(rs['phases']):
                        _require(high < rs['target_hz']/2, p+'.cutoff_hz', 'must be below resampled Nyquist')
                    if filt['enabled'] and spec['nominal_hz'] is not None and high >= spec['nominal_hz']/2:
                        warnings.append(f'{p}: cutoff reaches/exceeds nominal Nyquist; check actual rate or selected grid.')
            elif method in ('median', 'moving_average'):
                _require(filt['cutoff_hz'] is None and filt['order'] is None, p,
                         'cutoff_hz and order are not used for window filters')
                if filt['enabled'] or filt['window_samples'] is not None:
                    n = _integer(filt['window_samples'], p+'.window_samples', 3)
                    _require(n % 2 == 1, p+'.window_samples', 'must be odd')
        else:
            _require(all(filt[k] is None for k in ('cutoff_hz', 'order', 'window_samples')), p,
                     'choose a method before supplying filter parameters')
        dc = opts['dc_removal']; p = prefix+'.dc_removal'
        _method(dc['method'], ('phase_mean',), p+'.method', dc['enabled'])
        if dc['enabled']:
            _require(name == 'content', p, 'currently supported only for piezo_ac (additive channel)')
        if name == 'stiffness':
            # No independent alteration of matched robot channels. FSR-only
            # operations do not repair the 80 ms pairing uncertainty.
            for key in ('interpolation', 'filtering'):
                opt = opts[key]
                if opt['enabled']:
                    _require(set(opt['columns']) <= {'fsr'}, prefix+'.'+key,
                             'matched robot channels cannot be independently transformed in v1')
        if any(opt['enabled'] for opt in opts.values()):
            _require(profile.lower() != 'baseline', 'profile', 'baseline must remain pass-through; choose a new profile name')
    return warnings


def resolve_config(overrides=None):
    """Merge an optional partial JSON-style override into fresh defaults."""
    cfg = default_config() if overrides is None else _merge(default_config(), overrides)
    validate_config(cfg)
    return cfg


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        _require(k not in out, k, 'duplicate JSON key')
        out[k] = v
    return out


def _invalid_constant(value):
    raise ConfigError(f'Invalid JSON numeric constant: {value}')


def load_config(path=None):
    """Load explicit JSON override only; no automatic discovery or file edits."""
    if path is None:
        return resolve_config()
    with Path(path).open('r', encoding='utf-8-sig') as handle:
        overrides = json.load(handle, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    _require(type(overrides) is dict, 'config', 'expected a JSON object')
    return resolve_config(overrides)


def selected_datasets(modality=None):
    """Material selects both streams; individual dataset keys also supported."""
    if modality is None:
        return list(DATASETS)
    if modality == 'material':
        return ['material_imu', 'material_fsr']
    if modality in DATASETS:
        return [modality]
    raise ConfigError(f'Unknown modality/dataset: {modality}')


def config_hash(config):
    """Hash resolved configuration plus dataset/safety contract for run manifests."""
    validate_config(config)
    payload = dict(config=config, datasets=DATASETS, safety=SAFETY_RULES)
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def active_operations(config):
    validate_config(config)
    return [(dataset, name) for dataset, ops in config['datasets'].items()
            for name, op in ops.items() if op['enabled']]


def write_template(path):
    """Explicit, non-overwriting output. Existing config is never replaced."""
    path = Path(path)
    if path.suffix.lower() != '.json':
        raise ConfigError('Template path must end with .json')
    # Prevent accidental writes in sensor data folders (even with explicit path).
    data_root = (PROJECT_DIR / 'data').resolve()
    _require(not path.resolve().is_relative_to(data_root), 'path', 'do not write config into data/')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(default_config(), handle, indent=2, allow_nan=False)
        handle.write('\n')
    return path


def self_test():
    """Small deterministic tests for configuration only (no sensor files)."""
    import tempfile
    cfg = resolve_config()
    assert len(DATASETS) == 6 and not active_operations(cfg)
    assert selected_datasets('material') == ['material_imu', 'material_fsr']
    assert DATASETS['weight']['nominal_hz'] is None
    assert config_hash(cfg) == config_hash(resolve_config())
    cfg['datasets']['content']['filtering']['phases'].append('shake')
    assert not default_config()['datasets']['content']['filtering']['phases']
    good = {'profile': 'content_candidate', 'datasets': {'content': {'filtering': {
        'enabled': True, 'method': 'butter_lowpass', 'phases': ['shake'], 'columns': ['piezo'],
        'cutoff_hz': 50., 'order': 2, 'max_relative_jitter': .05}}}}
    resolved = resolve_config(good)
    assert active_operations(resolved) == [('content', 'filtering')]
    assert config_hash(resolved) != config_hash(resolve_config())
    invalid = [
        {'version': True}, {'profile': '../test'}, {'profile': 'CON'}, {'unknown': 1},
        {'diagnostics': {'spike_z': float('nan')}},
        {'datasets': {'content': {'filtering': {'enabled': 'false'}}}},
        {'datasets': {'content': {'filtering': {'phases': ['rub']}}}},
        {'datasets': {'content': {'interpolation': {'enabled': True}}}},
        {'profile': 'test', 'datasets': {'stiffness': {'resampling': {'enabled': True,
          'method': 'linear', 'phases': ['squeeze'], 'target_hz': 50, 'max_gap_s': .05}}}},
    ]
    for field, value in [('columns', ['temp_C']), ('cutoff_hz', -1), ('order', True),
                         ('max_relative_jitter', None), ('phases', ['shake', 'shake'])]:
        bad = copy.deepcopy(good); bad['datasets']['content']['filtering'][field] = value
        invalid.append(bad)
    bad = copy.deepcopy(good); bad['profile'] = 'baseline'; invalid.append(bad)
    bad = copy.deepcopy(good); bad['datasets']['content']['resampling'] = dict(
        enabled=True, method='linear', phases=['shake'], target_hz=100, max_gap_s=.01)
    invalid.append(bad)  # cutoff at resampled Nyquist
    for bad in invalid:
        try:
            resolve_config(bad)
        except ConfigError:
            continue
        raise AssertionError(f'Accepted invalid config: {bad}')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'baseline.json'
        write_template(path)
        assert load_config(path) == default_config()
        try:
            write_template(path)
        except FileExistsError:
            pass
        else:
            raise AssertionError('Existing template overwritten')
        path.write_text('{"profile":"a","profile":"b"}', encoding='utf-8')
        try:
            load_config(path)
        except ConfigError:
            pass
        else:
            raise AssertionError('Duplicate key accepted')
    print(f'Self-test PASS | {len(invalid)} invalid configurations rejected | template round-trip OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, help='Explicit JSON override (default: baseline)')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='Validate and print summary (default)')
    action.add_argument('--show', action='store_true', help='Print full resolved config as JSON')
    action.add_argument('--write-template', type=Path, help='Create a baseline JSON template without overwriting')
    action.add_argument('--self-test', action='store_true', help='Run configuration unit tests')
    args = parser.parse_args()
    if args.config is not None and (args.write_template is not None or args.self_test):
        parser.error('--config is only used with --check or --show')
    try:
        if args.self_test:
            self_test(); return 0
        if args.write_template is not None:
            print(f'Template created: {write_template(args.write_template)}'); return 0
        cfg = load_config(args.config)
        warnings = validate_config(cfg)
        if args.show:
            print(json.dumps(cfg, indent=2, allow_nan=False)); return 0
        print('\n=== CDP Signal Processing Configuration ===')
        print(f'Profile: {cfg["profile"]} | Version: {CONFIG_VERSION}')
        for name, opts in cfg['datasets'].items():
            spec = DATASETS[name]
            enabled = [key for key, opt in opts.items() if opt['enabled']]
            nominal = f'{spec["nominal_hz"]:g} Hz' if spec['nominal_hz'] is not None else 'observed rate only'
            print(f'{name}: {nominal} | {", ".join(enabled) if enabled else "PASS-THROUGH"}')
        print(f'Datasets: {len(DATASETS)} | Active operations: {len(active_operations(cfg))}')
        print(f'Config SHA256: {config_hash(cfg)}')
        for warning in warnings:
            print(f'[WARN] {warning}')
        print('Config validation: PASS (static only; no sensor data processed)')
        return 0
    except (ConfigError, OSError, json.JSONDecodeError) as exc:
        print(f'[FAIL] {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
