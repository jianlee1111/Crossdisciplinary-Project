"""Numerical kernel copied from original CDP signal_processing/common.py (selected definitions only)."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
MAX_OUTPUT_SAMPLES=2_000_000
AA_MAX_RELATIVE_JITTER=0.001
AA_ORDER=8
AA_CUTOFF_FRACTION=0.4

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

