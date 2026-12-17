"""Identify one verified saved record with an independently pinned rfx process."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n10-identify-input-1', 'n10-identify-input-2', 'n10-identify-input-3', 'n10-identify-current-commit'])
import argparse
from contextlib import contextmanager
from dataclasses import fields
import json
import math
import os
from pathlib import Path
import resource
import time

from n10_records import digest, record_source_end, verify_record, write_json

PINNED = '4c7bbf2fb07ca139ed470b1353164e48cfa6386d'
CURRENT = json.loads((Path(__file__).parent/'inputs/sources.json').read_text())['identification']['revision']
FREQ_MAX = 12e9
CHANNELS = 4
COMPARISON_PATHS = {
    '0p5': Path(_public_input('n10-identify-input-1')),
    '0p25': Path(_public_input('n10-identify-input-2')),
    '0p167': Path(_public_input('n10-identify-input-3')),
}


def plan(n, dt, channels=CHANNELS):
    """Simulation input or post-processing routine."""
    from rfx.harminv import _decimation_plan, _pencil_columns
    factors, nd = _decimation_plan(n, dt, FREQ_MAX, 'auto', pencil_parameter=.33, max_modes=50)
    l = _pencil_columns(nd, .33)
    m = nd - l
    k = min(m, channels * l)
    needed = 1.87 * 16 * (3*m*l*channels + m*k + 2*k*l*channels + 4*k*k)
    return dict(n_window=n, factors=list(factors), Nd=nd, C=channels, L=l, M=m, k=k,
                full_bytes=needed, full_gib=needed / 2**30)


def maximum_samples(dt, bound_bytes):
    """Simulation input or post-processing routine."""
    low, high = 8, 16
    if plan(low, dt)['full_bytes'] > bound_bytes:
        raise ValueError('bound cannot fit the minimum window')
    while plan(high, dt)['full_bytes'] <= bound_bytes:
        low, high = high, high * 2
    while high - low > 1:
        middle = (high + low) // 2
        if plan(middle, dt)['full_bytes'] <= bound_bytes:
            low = middle
        else:
            high = middle
    return low


def bounds(window, times, dt, alpha, source_end):
    """Simulation input or post-processing routine."""
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError('positive finite seed alpha required')
    if times is not None:
        low, high = (math.ceil(t / dt) for t in times)
    else:
        index = int(window[-1])
        low = math.ceil((source_end + (index + 1) / alpha) / dt)
        if window.startswith('declared'):
            high = math.ceil((source_end + (8 if index == 1 else 10) / alpha) / dt)
        else:
            cap = (32 if window.startswith('compare') else 4) * 2**30
            high = low + maximum_samples(dt, cap)
    return low, high


def set_identify_memory_bound():
    """Apply the job override, preserving the configured bound when unset."""
    import rfx.ringdown as rd
    setting = os.environ.get('N10_IDENTIFY_BOUND_GIB')
    if setting is not None:
        bound_gib = float(setting)
        if not math.isfinite(bound_gib) or bound_gib <= 0:
            raise ValueError('N10_IDENTIFY_BOUND_GIB must be positive and finite')
        rd.IDENTIFY_MEMORY_BOUND_BYTES = bound_gib * 2**30
    return rd.IDENTIFY_MEMORY_BOUND_BYTES


def require_partial(shape, n_window):
    """Simulation input or post-processing routine."""
    from rfx.ringdown._pencil import _partial_fits
    if not _partial_fits(shape, 32):
        from rfx.harminv import _pencil_columns
        nd, channels = shape
        l = _pencil_columns(nd, .33)
        raise RuntimeError(f'route B partial refused: n_win={n_window}, Nd={nd}, C={channels}, '
                           f'L={l}, M={nd-l}, k={min(nd-l, l*channels)}, b=32')


@contextmanager
def partial_only():
    """Refuse a later fallback before the unchanged core builds a dense pencil."""
    from importlib import import_module
    pencil = import_module('rfx.ringdown._pencil')
    original = pencil._core_pencil

    def checked(*args, **kwargs):
        if kwargs.get('svd', 'full') != 'partial':
            raise RuntimeError(f'route B refused full-SVD fallback: shape={args[0].shape}')
        return original(*args, **kwargs)

    pencil._core_pencil = checked
    try:
        yield
    finally:
        pencil._core_pencil = original


def identify_record(record, expected_sha256, route, *, alpha, frequency, target_hz,
                    window=None, times=None, source_end=None, comparison=None, basis_prelim=None):
    """Simulation input or post-processing routine."""
    import numpy as np
    import rfx
    import rfx.ringdown as rd
    from comparator import track_poles
    started = time.monotonic()
    sha = verify_record(record, expected_sha256)
    source_end = record_source_end(record, source_end)
    import subprocess
    checkout = Path(rfx.__file__).resolve().parent.parent
    commit = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'], text=True).strip()
    expected = PINNED if route == 'A' else CURRENT
    if not commit.startswith(expected):
        raise ValueError(f'route {route} requires {expected}, source marker says {commit}')
    if window and window.startswith('declared') and route != 'B':
        raise ValueError('declared windows require route B')
    basis = None
    if basis_prelim is not None and (route != 'B' or window not in ('declared1', 'declared2')
                                     or times is not None):
        raise ValueError('comparison basis requires route B declared windows')
    if route == 'B' and (times is not None or window not in
                        ('compare1', 'compare2', 'attribution1', 'attribution2')):
        if comparison is None:
            raise ValueError('route B outside comparison/attribution windows requires a comparison file')
        gate = json.loads(Path(comparison).read_text())
        if basis_prelim is None:
            if gate['verdict'] != 'equivalent' or gate['record_sha256'] != sha:
                raise ValueError('missing equivalent comparison on this record/mesh')
            if gate['seed'] != dict(alpha_per_s=alpha, f_hz=frequency) or gate['target_hz'] != target_hz:
                raise ValueError('comparison seed/target differs from declared identification')
        else:
            prelim = json.loads(Path(basis_prelim).read_text())
            if (gate['verdict'] != 'equivalent' or (prelim['mesh'] not in COMPARISON_PATHS
                        or (prelim['mesh'] != '0p5' and Path(comparison) != COMPARISON_PATHS[prelim['mesh']]))
                    or gate['record_sha256'] != prelim['record_sha256']):
                raise ValueError('missing equivalent comparison on preliminary record/mesh')
            if gate['target_hz'] != target_hz:
                raise ValueError('comparison target differs from declared identification')
            basis = dict(comparison_path=str(comparison), comparison_sha256=digest(comparison),
                         comparison_record_sha256=gate['record_sha256'], comparison_seed=gate['seed'],
                         prelim_record_sha256=prelim['record_sha256'])
    with np.load(record, allow_pickle=False) as saved:
        dt = float(saved['dt'])
        y = saved['channels']
        steps = int(saved['steps'])
    if y.shape != (steps, CHANNELS):
        raise ValueError(f'expected four channels and {steps} samples, got {y.shape}')
    low, high = bounds(window, times, dt, alpha, source_end)
    if not 0 <= low < high <= steps:
        raise ValueError(f'window [{low}, {high}) exceeds saved record of {steps} samples')
    if route == 'B':
        identify_memory_bound_bytes = set_identify_memory_bound()
        factors, nd = rd._identification_plan(high-low, dt, FREQ_MAX, CHANNELS)
        require_partial((nd, CHANNELS), high-low)
        with partial_only():
            model = rd._identify(y, dt, low, high, freq_max=FREQ_MAX, svd='partial')
    else:
        model = rd.identify(y, dt, low, high, freq_max=FREQ_MAX)
    indices, tracking = track_poles(np.array([-alpha + 2j*np.pi*frequency]), model.s)
    index = int(indices[0])
    s = complex(model.s[index])
    f, decay = s.imag / (2*np.pi), -s.real
    if not 5e9 < f < 7.5e9 or decay <= 0:
        raise RuntimeError('no passive TM110 near anchor')
    terms = model.c / (2j*np.pi*target_hz - model.s[:, None])
    denominator = abs(terms.sum(axis=0))
    if np.any(denominator == 0):
        raise ValueError('q5 nonresonant share undefined at a zero model response')
    shares = abs(np.delete(terms, index, axis=0).sum(axis=0)) / denominator
    model_fields = {field.name: getattr(model, field.name) for field in fields(model)}
    result = dict(route=route, record=str(record), record_sha256=sha, rfx_commit=commit,
                source_tree=str(checkout), seed=dict(alpha_per_s=alpha, f_hz=frequency),
                target_hz=target_hz, window=window, window_steps=[low, high], dt_s=dt,
                realized_bounds_s=[low*dt, high*dt], model=model_fields,
                tm110=dict(index=index, f_hz=f, alpha_per_s=decay, Q=np.pi*f/decay,
                           residues=model.c[index], tracking=tracking),
                nonresonant_share=shares, wall_s=time.monotonic()-started,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if basis is not None:
        result['basis'] = basis
    if route == 'B':
        result['identify_memory_bound_bytes'] = identify_memory_bound_bytes
    return result


def main():
    """One route and one window per process; no imported-tree switching."""
    p = argparse.ArgumentParser()
    p.add_argument('record', type=Path)
    p.add_argument('--expected-sha256', required=True)
    p.add_argument('--route', choices='ABC', required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--window', choices=[f'{prefix}{i}' for prefix in
                       ('declared', 'compare', 'attribution') for i in (1, 2)])
    group.add_argument('--times', nargs=2, type=float)
    p.add_argument('--alpha', type=float, required=True)
    p.add_argument('--frequency', type=float, required=True)
    p.add_argument('--target-hz', type=float, required=True)
    p.add_argument('--source-end-s', type=float)
    p.add_argument('--comparison', type=Path)
    p.add_argument('--basis-prelim', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = identify_record(a.record, a.expected_sha256, a.route, alpha=a.alpha,
                             frequency=a.frequency, target_hz=a.target_hz, window=a.window,
                             times=a.times, source_end=a.source_end_s, comparison=a.comparison,
                             basis_prelim=a.basis_prelim)
    write_json(a.out, result)
    print('N10_IDENTIFIED', a.route, result['window_steps'], result['peak_rss_kib'], flush=True)


if __name__ == '__main__':
    main()
