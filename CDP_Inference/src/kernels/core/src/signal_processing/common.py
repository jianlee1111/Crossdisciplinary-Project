"""CDP Stage 10-2: reusable, phase-local signal algorithms.

Place in src/signal_processing/common.py. Run from the project root:
  python -m src.signal_processing.common --self-test
  python -m src.signal_processing.common --trial T001 --modality content
  python -m src.signal_processing.common --all
  python -m src.signal_processing.common --trial T001 --config PATH.json

CLI is a READ-ONLY dry run: no sensor CSVs or reports are written. The modality
modules in stages 10-3..7 will rebuild derived columns, validate and save data.
All times in the numerical API are seconds on the original sensor clock.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from src.kernels.core.configs import signal_config as sc

VERSION = 'common_signal_v1'
# Conservative implementation limits, NOT tuned experimental parameters.
MAX_OUTPUT_SAMPLES = 2_000_000
AA_MAX_RELATIVE_JITTER = 0.001
AA_ORDER = 8
AA_CUTOFF_FRACTION = 0.4  # relative to target rate (80% of target Nyquist)


class SignalError(ValueError):
    """Invalid signal or a requested transformation that cannot be applied safely."""


def require(condition, message):
    if not condition:
        raise SignalError(message)


def vector(values, name='signal'):
    a = np.asarray(values, dtype=float)
    require(a.ndim == 1, f'{name}: expected 1D values')
    return a


def validate_timestamps(t):
    t = vector(t, 'timestamps')
    require(len(t) > 0, 'No timestamps')
    require(np.all(np.isfinite(t)) and np.all(t >= 0), 'Invalid or negative timestamps')
    require(np.all(np.diff(t) > 0), 'Duplicate or backward timestamps')
    return t


def paired(t, x):
    t = validate_timestamps(t)
    x = vector(x)
    require(len(t) == len(x), 'Signal and timestamp lengths differ')
    return t, x


def positive(value, name):
    require(not isinstance(value, (bool, np.bool_)) and np.isscalar(value)
            and np.isfinite(value) and value > 0, f'{name}: expected finite positive value')
    return float(value)


def phase_segments(phases, expected):
    """Return (phase, start, end-exclusive), rejecting missing/reversed phases."""
    phases = np.asarray(phases, dtype=object)
    require(phases.ndim == 1 and len(phases), 'No phase labels')
    expected = tuple(expected)
    require(len(set(expected)) == len(expected), 'Duplicate expected phase')
    require(all(p in expected for p in phases), 'Unknown phase')
    order = np.array([expected.index(p) for p in phases])
    require(np.all(np.diff(order) >= 0), 'Phase order reversed or repeated')
    require(set(phases) == set(expected), f'Missing phases: {set(expected)-set(phases)}')
    starts = np.r_[0, np.flatnonzero(np.diff(order)) + 1]
    ends = np.r_[starts[1:], len(phases)]
    return [(str(phases[a]), int(a), int(b)) for a, b in zip(starts, ends)]


def sampling_info(t, gap_factor=3.):
    t = validate_timestamps(t)
    require(positive(gap_factor, 'gap_factor') > 1, 'gap_factor must exceed 1')
    dt = np.diff(t)
    out = dict(samples=len(t), duration_s=float(t[-1]-t[0]), median_dt_s=None,
               observed_hz=None, max_relative_jitter=None, max_dt_s=None,
               gap_threshold_s=None, large_gaps=0)
    if len(dt):
        med = float(np.median(dt))
        out.update(median_dt_s=med, observed_hz=1/med,
                   max_relative_jitter=float(np.max(np.abs(dt-med))/med),
                   max_dt_s=float(np.max(dt)), gap_threshold_s=gap_factor*med,
                   large_gaps=int(np.sum(dt > gap_factor*med)))
    return out


def gap_indices(t, gap_factor=3.):
    """Indices of RIGHT samples after diagnostic gaps; matches existing EDA."""
    info = sampling_info(t, gap_factor)
    if info['gap_threshold_s'] is None:
        return np.empty(0, dtype=int)
    return np.flatnonzero(np.diff(t) > info['gap_threshold_s']) + 1


def blocks(n, breaks=()):
    cuts = sorted({int(i) for i in breaks if 0 < i < n})
    starts = [0] + cuts
    ends = cuts + [n]
    return [(a, b) for a, b in zip(starts, ends) if b > a]


def spike_candidates(t, x, gap_factor=3., spike_z=6., min_samples=8):
    """Read-only local residual/MAD screen; never automatically remove points."""
    t, x = paired(t, x)
    breaks = set(gap_indices(t, gap_factor))
    ids = np.arange(1, len(t)-1)
    ok = np.isfinite(x[ids-1]) & np.isfinite(x[ids]) & np.isfinite(x[ids+1])
    ok &= np.array([i not in breaks and i+1 not in breaks for i in ids], dtype=bool)
    ids = ids[ok]
    if len(ids) < min_samples:
        return np.empty(0, dtype=int), len(ids), 'INSUFFICIENT_SAMPLES'
    frac = (t[ids]-t[ids-1])/(t[ids+1]-t[ids-1])
    residual = x[ids] - (x[ids-1]+frac*(x[ids+1]-x[ids-1]))
    center = np.median(residual)
    mad = np.median(np.abs(residual-center))
    tol = np.finfo(float).eps*max(1., float(np.max(np.abs(x[np.isfinite(x)]))))*16
    if mad <= tol:
        return np.empty(0, dtype=int), len(ids), 'ZERO_MAD_NOT_EVALUATED'
    return ids[np.abs(residual-center)/(1.4826*mad) > spike_z], len(ids), 'EVALUATED'


def interpolate_missing(t, x, max_gap_s):
    """Fill nonfinite values ONLY at existing timestamps, with finite brackets.

    No endpoint extrapolation, no row insertion, no unapproved gap bridging.
    max_gap_s is the entire time span between the two finite brackets.
    Returns a new array and mask of filled samples; unfilled values stay intact.
    """
    t, x = paired(t, x)
    limit = positive(max_gap_s, 'max_gap_s')
    out = x.copy()
    filled = np.zeros(len(x), dtype=bool)
    finite = np.flatnonzero(np.isfinite(x))
    for a, b in zip(finite[:-1], finite[1:]):
        if b > a+1 and t[b]-t[a] <= limit:
            out[a+1:b] = np.interp(t[a+1:b], t[[a,b]], x[[a,b]])
            filled[a+1:b] = True
    require(np.all(np.isfinite(out[filled])), 'Interpolation overflow')
    return out, filled


def scipy_signal():
    """Lazy dependency: pass-through and non-Butterworth algorithms need no SciPy."""
    try:
        from scipy import signal
        # Explicit accesses trigger extension loading inside the protected block.
        _ = signal.butter, signal.sosfiltfilt
    except (ImportError, OSError) as exc:
        raise SignalError(f'SciPy signal unavailable (check installation / Windows DLL policy): {exc}') from exc
    return signal


def filter_contiguous(t, x, method, *, cutoff_hz=None, order=None,
                      window_samples=None, max_relative_jitter):
    """Filter ONE contiguous, finite block. No fallback, no padding across gaps.

    Butterworth is zero-phase (offline only). Centered window filters use edge
    replication inside the block, not zero padding or neighboring phases.
    """
    t, x = paired(t, x)
    require(len(t) >= 2 and np.all(np.isfinite(x)), 'Filter requires >=2 finite samples')
    info = sampling_info(t)
    require(0 <= max_relative_jitter <= 1 and np.isfinite(max_relative_jitter), 'Invalid jitter tolerance')
    require(info['max_relative_jitter'] <= max_relative_jitter + 1e-12,
            f'Filter jitter {info["max_relative_jitter"]:.6g} exceeds {max_relative_jitter}')
    fs = info['observed_hz']
    if method in ('butter_lowpass', 'butter_highpass', 'butter_bandpass'):
        require(type(order) is int and order > 0, 'Butterworth order must be positive integer')
        kind = method.removeprefix('butter_')
        cuts = np.atleast_1d(np.asarray(cutoff_hz, dtype=float))
        require(cuts.ndim == 1 and len(cuts) == (2 if kind == 'bandpass' else 1)
                and np.all(np.isfinite(cuts)) and np.all(cuts > 0)
                and np.all(cuts < fs/2) and (len(cuts)==1 or cuts[0]<cuts[1]),
                f'Cutoff must be ordered, positive and below measured Nyquist {fs/2:.6g} Hz')
        sig = scipy_signal()
        try:
            sos = sig.butter(order, cuts if len(cuts)==2 else float(cuts[0]), btype=kind, fs=fs, output='sos')
            out = sig.sosfiltfilt(sos, x)
        except (ValueError, ImportError, OSError, OverflowError) as exc:
            raise SignalError(f'{method} failed (check segment length/order/dependency): {exc}') from exc
    elif method in ('median', 'moving_average'):
        n = window_samples
        require(type(n) is int and n >= 3 and n%2 == 1 and n <= len(x),
                'Window must be odd, >=3, and no longer than segment')
        padded = np.pad(x, n//2, mode='edge')
        if method == 'median':
            # Chunked to bound temporary allocations for wide windows.
            windows = np.lib.stride_tricks.sliding_window_view(padded, n)
            chunk = max(1, 1_000_000//n)
            out = np.concatenate([np.median(windows[i:i+chunk], axis=1) for i in range(0,len(x),chunk)])
        else:
            out = np.convolve(padded, np.ones(n)/n, mode='valid')
    else:
        raise SignalError(f'Unknown filter: {method}')
    require(np.all(np.isfinite(out)), 'Filter produced nonfinite values')
    return out


def phase_mean_remove(x):
    """Additive AC channel; preserve missing values and the original input."""
    x = vector(x)
    finite = np.isfinite(x)
    require(np.any(finite), 'DC removal requires finite samples')
    out = x.copy()
    mean = float(np.mean(x[finite]))
    out[finite] -= mean
    require(np.all(np.isfinite(out[finite])), 'DC removal overflow')
    return out, mean


@dataclass
class ResampledBlock:
    timestamps_s: np.ndarray
    values: dict[str, np.ndarray]
    left_index: np.ndarray
    right_index: np.ndarray
    generated: np.ndarray
    anti_alias: dict | None


def resample_block(t, signals, target_hz):
    """Linear grid inside ONE approved contiguous segment.

    Downsampling: mandatory fixed conservative Butterworth anti-alias guard,
    near-uniform source required; short/irregular inputs explicitly fail.
    Guard is not a claim of zero aliasing or an optimized research filter.
    Provenance brackets locate timestamps, not all contributors to filtering.
    """
    t = validate_timestamps(t)
    fs = positive(target_hz, 'target_hz')
    arrays = {k: paired(t,v)[1] for k,v in signals.items()}
    require(bool(arrays) and all(np.all(np.isfinite(x)) for x in arrays.values()),
            'Resampling requires all measured channels finite within each block; handle missing values explicitly')
    if len(t)==1:
        return ResampledBlock(t.copy(), {k:v.copy() for k,v in arrays.items()},
                              np.array([0]), np.array([0]), np.array([False]), None)
    duration = float(t[-1]-t[0]); nominal_count = duration*fs
    require(np.isfinite(nominal_count) and nominal_count < MAX_OUTPUT_SAMPLES,
            'Requested grid exceeds sample limit')
    # Grid anchored to first observed point. Never extrapolate past the last.
    n = int(np.floor(nominal_count + 1e-9))+1
    grid = t[0]+np.arange(n,dtype=float)/fs
    # Accommodate floating-point roundoff at an observed endpoint only.
    tol = min(1e-7/fs, 8*np.finfo(float).eps*max(1., abs(t[-1])))
    if grid[-1] > t[-1] and grid[-1]-t[-1] <= tol:
        grid[-1] = t[-1]
    grid = grid[grid <= t[-1]]
    require(len(grid)>=2 and np.all(np.diff(grid)>0), 'Grid requires at least two representable timestamps in a multi-sample segment')
    info = sampling_info(t)
    source_fs = info['observed_hz']
    aa = None
    # Also check the average rate: an irregular source may have a median
    # interval that hides actual sample-count reduction.
    average_fs = (len(t)-1)/duration
    if fs < max(source_fs, average_fs)*(1-1e-9):
        require(info['max_relative_jitter'] <= AA_MAX_RELATIVE_JITTER + 1e-12,
                'Downsampling requires near-uniform source; first use a separate uniform-grid profile')
        cutoff = AA_CUTOFF_FRACTION*fs
        arrays = {k:filter_contiguous(t,v,'butter_lowpass',cutoff_hz=cutoff,order=AA_ORDER,
                                     max_relative_jitter=AA_MAX_RELATIVE_JITTER) for k,v in arrays.items()}
        aa = dict(method='butter_lowpass_zero_phase', order=AA_ORDER, cutoff_hz=cutoff,
                  source_hz=source_fs, target_hz=fs, max_relative_jitter=AA_MAX_RELATIVE_JITTER)
    right = np.minimum(np.searchsorted(t, grid, side='left'), len(t)-1)
    left = np.maximum(right-1, 0)
    match_r = np.abs(grid-t[right]) <= tol
    match_l = np.abs(grid-t[left]) <= tol
    left = np.where(match_r,right,left)
    right = np.where(match_l & ~match_r,left,right)
    out = {k:np.interp(grid,t,v) for k,v in arrays.items()}
    require(all(np.all(np.isfinite(v)) for v in out.values()), 'Resampling produced nonfinite values')
    return ResampledBlock(grid,out,left,right,left!=right,aa)


@dataclass
class SourceDataset:
    dataset: str
    trial_id: str
    timestamps_s: np.ndarray
    phases: np.ndarray
    measured: dict[str,np.ndarray]
    path: Path | None = None
    headers: tuple[str,...] = ()
    rows: list[dict] = field(default_factory=list)


@dataclass
class SignalResult:
    dataset: str
    trial_id: str
    config_sha256: str
    timestamps_s: np.ndarray
    phases: np.ndarray
    measured: dict[str,np.ndarray]
    extra: dict[str,np.ndarray]
    # Zero-based ORIGINAL CSV data-row indices, not line numbers.
    source_left_index: np.ndarray
    source_right_index: np.ndarray
    generated: np.ndarray
    segment_id: np.ndarray
    interpolated: dict[str,np.ndarray]
    history: list[dict]
    diagnostics: list[dict]
    warnings: list[str]
    changed_columns: tuple[str,...]
    grid_changed: bool
    requires_rebuild_derived: bool


def safe_trial_id(trial_id):
    s = str(trial_id)
    require(re.fullmatch(r'[A-Za-z0-9_-]+',s) is not None, 'Invalid trial ID')
    return s


def read_numeric(value, column, line):
    try:
        return float(value) if value.strip() else np.nan
    except (ValueError, TypeError, AttributeError) as exc:
        raise SignalError(f'Invalid {column} at CSV line {line}') from exc


def load_dataset(trial_id, dataset, input_dir=None):
    """Read actual processed CSV; retain original fields/strings for later wrappers."""
    require(dataset in sc.DATASETS, f'Unknown dataset: {dataset}')
    trial_id = safe_trial_id(trial_id); spec = sc.DATASETS[dataset]
    root = sc.INPUT_DIR if input_dir is None else Path(input_dir)
    path = root/spec['folder']/f'{trial_id}{spec["suffix"]}'
    with path.open('r',newline='',encoding='utf-8-sig') as f:
        reader = csv.DictReader(f); fields = tuple(reader.fieldnames or ())
        required = {'trial_id','phase','time_ms',spec['timestamp'],*spec['measured_columns'],*spec['derived_columns']}
        if dataset == 'stiffness':
            required.update(('robot_time_ms','time_gap_ms'))
        require(len(fields)==len(set(fields)) and required<=set(fields),
                f'{path.name}: duplicate headers or missing columns {sorted(required-set(fields))}')
        rows = []
        for line,row in enumerate(reader,2):
            require(None not in row and all(v is not None for v in row.values()),f'Malformed CSV line {line}')
            require(row['trial_id']==trial_id,f'Trial ID mismatch at line {line}')
            rows.append(row)
    t = np.array([read_numeric(r[spec['timestamp']],spec['timestamp'],i+2) for i,r in enumerate(rows)])/spec['timestamp_divisor']
    phases = np.array([r['phase'] for r in rows],dtype=object)
    measured = {c:np.array([read_numeric(r[c],c,i+2) for i,r in enumerate(rows)]) for c in spec['measured_columns']}
    validate_timestamps(t); phase_segments(phases,spec['phases'])
    return SourceDataset(dataset,trial_id,t,phases,measured,path,fields,rows)


def process_dataset(source, config=None):
    """Apply config in memory, independently by phase; never mutate source.

    Order: interpolation -> resampling (+ pre-downsample anti-alias) -> filtering
    -> additive DC. A failed active transform raises, never silently falls back.
    Derived columns are deliberately NOT returned: modality wrappers must rebuild
    them if measured columns/grid change, before any final CSV can be written.
    """
    cfg = sc.resolve_config() if config is None else config
    config_warnings = sc.validate_config(cfg); digest = sc.config_hash(cfg)
    name = source.dataset; require(name in sc.DATASETS,f'Unknown dataset {name}')
    spec = sc.DATASETS[name]; opts = cfg['datasets'][name]; d = cfg['diagnostics']
    warnings = [w for w in config_warnings if not w.startswith('datasets.') or w.startswith(f'datasets.{name}.')]
    t = validate_timestamps(source.timestamps_s); phases = np.asarray(source.phases,dtype=object)
    require(len(t)==len(phases),'Timestamp and phase lengths differ')
    require(set(source.measured)==set(spec['measured_columns']),'Measured column schema mismatch')
    data = {c:paired(t,source.measured[c])[1] for c in spec['measured_columns']}
    history=[]; diagnostics=[]; pieces=[]; changed=set(); grid_changed=False; next_segment=0
    extra_enabled = opts['dc_removal']['enabled']
    for phase,a,b in phase_segments(phases,spec['phases']):
        pt=t[a:b].copy(); values={c:x[a:b].copy() for c,x in data.items()}
        initial= sampling_info(pt,d['gap_factor']); diag_breaks=gap_indices(pt,d['gap_factor'])
        for c,x in values.items():
            ids,tested,status=spike_candidates(pt,x,d['gap_factor'],d['spike_z'],d['min_spike_samples'])
            diagnostics.append(dict(phase=phase,column=c,**initial,nonfinite_samples=int(np.sum(~np.isfinite(x))),
                                    spike_candidates=len(ids),spike_tested_samples=tested,spike_status=status))
        if initial['large_gaps']:
            warnings.append(f'{phase}: {initial["large_gaps"]} diagnostic gaps in source')
        interp=opts['interpolation']; masks={c:np.zeros(b-a,dtype=bool) for c in values}
        if interp['enabled'] and phase in interp['phases']:
            for c in interp['columns']:
                values[c],masks[c]=interpolate_missing(pt,values[c],interp['max_gap_s'])
                remaining=int(np.sum(~np.isfinite(values[c])))
                if np.any(masks[c]): changed.add(c)
                if remaining: warnings.append(f'{phase}/{c}: {remaining} unfilled nonfinite samples')
                history.append(dict(phase=phase,column=c,operation='interpolation',status='PARTIAL' if remaining else 'APPLIED',
                                    filled=int(np.sum(masks[c])),unfilled=remaining,max_gap_s=interp['max_gap_s']))
        rs=opts['resampling']; resample=rs['enabled'] and phase in rs['phases']
        # Explicitly approved gap span may exceed diagnostic threshold. Unapproved
        # spans split the grid; no synthetic data are created in those gaps.
        if resample:
            split=np.flatnonzero(np.diff(pt)>rs['max_gap_s'])+1
        else:
            split=diag_breaks
        phase_pieces=[]
        for u,v in blocks(len(pt),split):
            st=pt[u:v]; vals={c:x[u:v].copy() for c,x in values.items()}
            sm={c:m[u:v].copy() for c,m in masks.items()}
            if resample:
                r=resample_block(st,vals,rs['target_hz']); nt=r.timestamps_s; vals=r.values
                l=r.left_index; rr=r.right_index; gen=r.generated
                # Mask identifies whether either interpolation bracket was filled.
                sm={c:m[l]|m[rr] for c,m in sm.items()}
                if len(nt)!=len(st) or not np.array_equal(nt,st): grid_changed=True
                if r.anti_alias is not None: changed.update(vals)
                if len(nt)!=len(st) or not np.array_equal(nt,st): changed.update(vals)
                history.append(dict(phase=phase,column='*',operation='resampling',status='APPLIED' if len(st)>1 else 'ISOLATED_POINT_RETAINED',
                                    segment_id=next_segment,input_samples=len(st),output_samples=len(nt),
                                    generated_samples=int(gen.sum()),target_hz=rs['target_hz'],max_gap_s=rs['max_gap_s'],anti_alias=r.anti_alias))
                if len(st)==1: warnings.append(f'{phase}: isolated point retained; phase is not globally uniform')
                l=l+a+u; rr=rr+a+u
            else:
                nt=st.copy(); l=np.arange(a+u,a+v); rr=l.copy(); gen=np.zeros(v-u,dtype=bool)
            require(len(nt)>0,'Empty output segment')
            filt=opts['filtering']
            if filt['enabled'] and phase in filt['phases']:
                # Never filter across nonfinite values or unapproved gaps. Even
                # resampled blocks may contain an approved, formerly missing gap.
                local_breaks=gap_indices(nt,d['gap_factor'])
                for c in filt['columns']:
                    x=vals[c]; finite=np.isfinite(x)
                    require(np.any(finite),f'{phase}/{c}: no finite values for filtering')
                    boundaries=set(local_breaks)|set(np.flatnonzero(finite[1:]!=finite[:-1])+1)
                    for j,k in blocks(len(nt),boundaries):
                        if not finite[j]:
                            warnings.append(f'{phase}/{c}: missing block not filtered')
                            history.append(dict(phase=phase,column=c,operation='filtering',status='MISSING_BLOCK_RETAINED',segment_id=next_segment,samples=k-j))
                            continue
                        try:
                            x[j:k]=filter_contiguous(nt[j:k],x[j:k],filt['method'],cutoff_hz=filt['cutoff_hz'],order=filt['order'],
                                window_samples=filt['window_samples'],max_relative_jitter=filt['max_relative_jitter'])
                        except SignalError as exc:
                            raise SignalError(f'{name}/{phase}/{c}/segment {next_segment}: {exc}') from exc
                        changed.add(c)
                        history.append(dict(phase=phase,column=c,operation='filtering',status='APPLIED',segment_id=next_segment,
                                            samples=k-j,method=filt['method'],cutoff_hz=filt['cutoff_hz'],order=filt['order'],window_samples=filt['window_samples']))
            phase_pieces.append(dict(t=nt,values=vals,masks=sm,left=l,right=rr,generated=gen,
                                     segment=np.full(len(nt),next_segment,dtype=int),phase=np.full(len(nt),phase,dtype=object)))
            next_segment+=1
        if extra_enabled:
            selected=phase in opts['dc_removal']['phases']
            if selected:
                joined=np.concatenate([p['values']['piezo'] for p in phase_pieces]); ac,mean=phase_mean_remove(joined)
                offset=0
                for p in phase_pieces:
                    n=len(p['t']); p['extra']={'piezo_ac':ac[offset:offset+n]}; offset+=n
                history.append(dict(phase=phase,column='piezo_ac',operation='dc_removal',status='APPLIED',mean_removed=mean))
            else:
                for p in phase_pieces: p['extra']={'piezo_ac':np.full(len(p['t']),np.nan)}
        else:
            for p in phase_pieces: p['extra']={}
        pieces.extend(phase_pieces)
        require(sum(len(p['t']) for p in pieces)<=MAX_OUTPUT_SAMPLES,'Dataset output exceeds sample limit')
    cat=lambda k:np.concatenate([p[k] for p in pieces])
    output_t=validate_timestamps(cat('t')); output_phases=cat('phase'); phase_segments(output_phases,spec['phases'])
    if not history: history.append(dict(phase='*',column='*',operation='pass_through',status='APPLIED',samples=len(t)))
    return SignalResult(name,source.trial_id,digest,output_t,output_phases,
        {c:np.concatenate([p['values'][c] for p in pieces]) for c in data},
        {c:np.concatenate([p['extra'][c] for p in pieces]) for c in (('piezo_ac',) if extra_enabled else ())},
        cat('left'),cat('right'),cat('generated'),cat('segment'),
        {c:np.concatenate([p['masks'][c] for p in pieces]) for c in data},history,diagnostics,warnings,
        tuple(sorted(changed)),grid_changed,bool(changed or grid_changed))


def discover_trials(datasets, input_dir=None):
    root=sc.INPUT_DIR if input_dir is None else Path(input_dir)
    ids=set()
    # Discover from ALL streams, so a missing selected sensor is not silently hidden.
    for spec in sc.DATASETS.values():
        suffix=spec['suffix']
        for path in (root/spec['folder']).glob('*'+suffix):
            if path.is_file(): ids.add(safe_trial_id(path.name[:-len(suffix)]))
    require(ids,'No processed trials found')
    require(len({s.casefold() for s in ids})==len(ids),'Case-insensitive trial ID collision')
    return sorted(ids)


def self_test():
    """Deterministic synthetic tests; no sensor files touched."""
    checks=[]
    def check(condition,label):
        if not condition: raise AssertionError(label)
        checks.append(label)
    def rejects(fn,label):
        try: fn()
        except SignalError: checks.append(label)
        else: raise AssertionError('Expected rejection: '+label)
    t=np.arange(100,dtype=float)/100
    check(abs(sampling_info(t)['observed_hz']-100)<1e-9,'sampling rate')
    check(gap_indices(np.r_[t[:50],t[50:]+.2]).tolist()==[50],'diagnostic gap')
    rejects(lambda:validate_timestamps([0,1,1]),'duplicate timestamp')
    rejects(lambda:validate_timestamps([0,2,1]),'backward timestamp')
    rejects(lambda:validate_timestamps([0,np.nan]),'nonfinite timestamp')
    rejects(lambda:phase_segments(['shake','shake_stop','shake'],('shake','shake_stop')),'repeated phase')
    rejects(lambda:phase_segments(['shake'],('shake','shake_stop')),'missing phase')
    x=np.array([np.nan,1.,np.nan,3.,np.nan]); y,m=interpolate_missing(np.arange(5.),x,2.)
    check(np.array_equal(m,[0,0,1,0,0]) and y[2]==2 and np.isnan(y[[0,4]]).all(),'bounded interpolation')
    check(np.isnan(interpolate_missing(np.arange(5.),x,1.)[0][2]),'long span not filled')
    check(np.isnan(x[2]),'interpolation source unchanged')
    r=resample_block(np.array([0.,.12,.19,.31]),{'a':np.array([0.,.12,.19,.31])},20.)
    check(np.allclose(r.values['a'],r.timestamps_s) and r.timestamps_s[-1]<=.31 and r.generated.any(),'grid and provenance')
    rejects(lambda:resample_block([0,.1,.2],{'a':[1,np.nan,3]},20),'resampling missing values')
    rejects(lambda:resample_block([0,.1,.21,.3],{'a':[1,2,3,4]},2),'irregular downsampling')
    check(filter_contiguous(t,np.ones(100)*4,'moving_average',window_samples=5,max_relative_jitter=.01).min()>3.999,'moving average DC preservation')
    impulse=np.zeros(100); impulse[50]=10
    check(np.max(filter_contiguous(t,impulse,'median',window_samples=3,max_relative_jitter=.01))==0,'median filter')
    rejects(lambda:filter_contiguous(t[:2],np.ones(2),'median',window_samples=3,max_relative_jitter=.01),'short window rejection')
    rejects(lambda:filter_contiguous(t,np.ones(100),'butter_lowpass',cutoff_hz=60,order=2,max_relative_jitter=.01),'actual Nyquist rejection')
    ac,mean=phase_mean_remove([3.,5.,np.nan]); check(mean==4 and np.allclose(ac[:2],[-1,1]) and np.isnan(ac[2]),'DC removal')
    ts=np.arange(1000)/500.; xx=np.sin(2*np.pi*10*ts)+np.sin(2*np.pi*150*ts)
    y=filter_contiguous(ts,xx,'butter_lowpass',cutoff_hz=40,order=4,max_relative_jitter=.01)
    check(np.sqrt(np.mean((y[100:-100]-np.sin(2*np.pi*10*ts[100:-100]))**2))<.02,'Butterworth low-pass')
    high=filter_contiguous(ts,xx,'butter_highpass',cutoff_hz=60,order=4,max_relative_jitter=.01)
    check(np.sqrt(np.mean((high[100:-100]-np.sin(2*np.pi*150*ts[100:-100]))**2))<.02,'Butterworth high-pass')
    band=filter_contiguous(ts,xx,'butter_bandpass',cutoff_hz=[5,30],order=4,max_relative_jitter=.01)
    check(np.sqrt(np.mean((band[100:-100]-np.sin(2*np.pi*10*ts[100:-100]))**2))<.05,'Butterworth band-pass')
    rejects(lambda:filter_contiguous(ts[:4],xx[:4],'butter_lowpass',cutoff_hz=40,order=4,max_relative_jitter=.01),'short Butterworth rejection')
    # 170 Hz aliases to 30 Hz at 100 Hz; unlike 150 Hz, it does not vanish
    # merely by sampling a sine at its zeros.
    alias_input=np.sin(2*np.pi*10*ts)+np.sin(2*np.pi*170*ts)
    rr=resample_block(ts,{'a':alias_input},100.)
    check(rr.anti_alias is not None and np.sqrt(np.mean((rr.values['a'][20:-20]-np.sin(2*np.pi*10*rr.timestamps_s[20:-20]))**2))<.03,'anti-alias downsampling')
    source=SourceDataset('content','synthetic',np.r_[t[:50],t[50:]+.2,t+2],np.array(['shake']*100+['shake_stop']*100),{'piezo':np.r_[np.ones(100)*7,np.ones(100)*20]})
    orig=source.measured['piezo'].copy(); baseline=process_dataset(source)
    check(np.array_equal(baseline.measured['piezo'],orig) and np.array_equal(baseline.timestamps_s,source.timestamps_s) and not baseline.requires_rebuild_derived,'baseline identity')
    check(np.array_equal(baseline.source_left_index,np.arange(200)) and not baseline.generated.any(),'baseline provenance')
    cfg=sc.resolve_config({'profile':'synthetic','datasets':{'content':{'resampling':{'enabled':True,'method':'linear','phases':['shake'],'target_hz':200,'max_gap_s':.02},'dc_removal':{'enabled':True,'method':'phase_mean','phases':['shake']}}}})
    result=process_dataset(source,cfg); shake=result.phases=='shake'
    check(not np.any((result.timestamps_s>.49+1e-9)&(result.timestamps_s<.7-1e-9)),'unapproved gap not bridged')
    check(np.allclose(result.measured['piezo'][shake],7) and np.allclose(result.extra['piezo_ac'][shake],0) and np.isnan(result.extra['piezo_ac'][~shake]).all(),'phase-local additive DC')
    check(np.array_equal(result.timestamps_s[~shake],t+2) and np.array_equal(result.measured['piezo'][~shake],orig[100:]),'unselected phase untouched')
    check(result.grid_changed and result.requires_rebuild_derived and result.generated.any(),'rebuild and generated markers')
    check(np.array_equal(orig,source.measured['piezo']),'source array immutable')
    fc=sc.resolve_config({'profile':'separated','datasets':{'content':{'filtering':{
        'enabled':True,'method':'moving_average','phases':['shake'],'columns':['piezo'],
        'window_samples':5,'max_relative_jitter':.01}}}})
    step_source=SourceDataset('content','step',source.timestamps_s,source.phases,
        {'piezo':np.r_[np.ones(50)*7,np.ones(50)*99,np.ones(100)*20]})
    sep=process_dataset(step_source,fc)
    check(np.allclose(sep.measured['piezo'],step_source.measured['piezo']), 'filter does not cross diagnostic gap or phase')
    check(sep.requires_rebuild_derived and not sep.grid_changed,'filter rebuild contract')
    rejects(lambda:resample_block([0.,.1,.2],{'a':[1,2,3]},.1),'too-short output grid')
    missing_source=SourceDataset('content','missing',source.timestamps_s,source.phases,
        {'piezo':np.where(np.arange(200)==10,np.nan,orig)})
    ic=sc.resolve_config({'profile':'fill','datasets':{'content':{'interpolation':{
        'enabled':True,'method':'linear','phases':['shake'],'columns':['piezo'],'max_gap_s':.03}}}})
    ir=process_dataset(missing_source,ic)
    check(ir.interpolated['piezo'].sum()==1 and ir.measured['piezo'][10]==7 and np.isnan(missing_source.measured['piezo'][10]),'configured interpolation and provenance')
    check(len(ir.timestamps_s)==200 and not ir.grid_changed,'interpolation inserts no rows')
    print(f'Self-test PASS | {len(checks)} checks | SciPy Butterworth and anti-alias tested')
    for label in checks: print('  [PASS]',label)
    return checks


def main(argv=None):
    p=argparse.ArgumentParser(description='CDP common signal algorithms: read-only dry run')
    scope=p.add_mutually_exclusive_group(required=True); scope.add_argument('--self-test',action='store_true'); scope.add_argument('--all',action='store_true'); scope.add_argument('--trial')
    p.add_argument('--modality',choices=['material',*sc.DATASETS]); p.add_argument('--config',type=Path)
    args=p.parse_args(argv)
    if args.self_test:
        if args.modality or args.config: p.error('--self-test does not accept --config or --modality')
        try: self_test(); return 0
        except Exception as exc: print(f'Self-test FAIL: {exc}',file=sys.stderr); return 1
    try:
        cfg=sc.load_config(args.config); datasets=sc.selected_datasets(args.modality)
        trials=discover_trials(datasets) if args.all else [safe_trial_id(args.trial)]
    except (ValueError,OSError) as exc: print(f'FAIL: {exc}',file=sys.stderr); return 1
    print(f'\n=== CDP Common Signal Processing | READ-ONLY | {cfg["profile"]} ===')
    print('Config SHA256:',sc.config_hash(cfg)); passed=warned=failed=0
    for trial in trials:
        for dataset in datasets:
            try:
                src=load_dataset(trial,dataset); r=process_dataset(src,cfg)
                if not sc.active_operations(cfg):
                    require(np.array_equal(src.timestamps_s,r.timestamps_s) and np.array_equal(src.phases,r.phases)
                            and all(np.array_equal(src.measured[c],r.measured[c],equal_nan=True) for c in src.measured), 'Baseline identity check failed')
                gaps=sum(d['large_gaps'] for d in r.diagnostics if d['column']==next(iter(src.measured)))
                spikes=sum(d['spike_candidates'] for d in r.diagnostics)
                missing=sum(d['nonfinite_samples'] for d in r.diagnostics)
                flag=bool(r.warnings or spikes or missing)
                warned+=int(flag); passed+=int(not flag)
                print(f'[{"WARN" if flag else "PASS"}] {trial}/{dataset}: {len(src.timestamps_s)} -> {len(r.timestamps_s)} samples | gaps {gaps} | spike candidates {spikes} | generated {int(r.generated.sum())} | rebuild derived {r.requires_rebuild_derived}')
                for w in r.warnings: print('  REVIEW:',w)
            except (SignalError,ValueError,OSError,ImportError) as exc:
                failed+=1; print(f'[FAIL] {trial}/{dataset}: {exc}')
    print(f'\nTrials: {len(trials)} | Datasets: {len(trials)*len(datasets)} | PASS: {passed} | WARN: {warned} | FAIL: {failed}')
    print('Dry run only. No files written; derived columns will be rebuilt by modality wrappers.')
    return int(failed>0)


if __name__=='__main__':
    raise SystemExit(main())
