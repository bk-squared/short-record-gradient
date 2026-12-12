"""A5b Revision 1 constants and scene-specific policies, without solver imports."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import math

import numpy as np


ELL_RATE_SCALE = math.log(2) / .088
FIXED_STEPS = 902729


def frozen_inputs(frozen, dt):
    """Use the built grid clock and loaded lifetime in every inherited alpha slot."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('positive built-grid dt required')
    return dict(frozen, scene='round23', dt_s=float(dt),
                alpha_q_per_s=1 / frozen['tau_start_s'],
                bins_float32_hz=frozen['bins_hz'], fixed_steps=FIXED_STEPS)


def step0_lengths(frozen):
    'Simulation input or numerical reduction.'
    n = math.ceil(16 / frozen['alpha_q_per_s'] / frozen['dt_s'])
    return n, n


def adam_step(params, m, v, gradient, iteration):
    'Simulation input or numerical reduction.'
    params, m, v, gradient = (np.asarray(x) for x in (params, m, v, gradient))
    if any(x.shape != (17,) for x in (params, m, v, gradient)):
        raise ValueError('A5b requires 17 parameters, moments and gradient components')
    rate = .0002 + .0018 * .5 * (1 + np.cos(np.pi * iteration / 79))
    rates = np.full(17, rate)
    rates[-1] *= ELL_RATE_SCALE
    m = .9 * m + .1 * gradient
    v = .999 * v + .001 * gradient * gradient
    trial = params + rates * (m / (1 - .9 ** (iteration + 1))) / (
        np.sqrt(v / (1 - .999 ** (iteration + 1))) + 1e-8)
    trial[:16] = np.clip(trial[:16], 1., 10.)
    return trial.astype(np.float32), m, v, rates


def candidate(pole, frequencies, window=None):
    'Simulation input or numerical reduction.'
    alpha, frequency = float(pole.decay_per_s), float(pole.f_hz)
    if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(frequency):
        return False
    if window is None:
        return any(abs(frequency - f) <= 5 * alpha / (2 * math.pi) for f in frequencies)
    return abs(frequency - window['target_hz']) <= 10 * window['HWHM_start_hz']


def invalid_objective(result):
    """Revision 1 item 10: only non-finite J or any gradient component is invalid."""
    return not math.isfinite(result['J']) or not np.isfinite(result['g']).all()


def memory_request(windows):
    """Size continuation jobs from the largest measured step-0 window RSS in GiB."""
    if not windows:
        raise ValueError('step-0 identification window peaks required')
    peak = max(w['peak_rss_bytes'] for w in windows) / 2**30
    gib = max(32, math.ceil(1.25 * peak) + 8)
    return dict(peak_gib=peak, memory_gib=gib,
                resource_class='gpu-24gb' if gib <= 32 else 'gpu-a6000',
                bound_bytes=(gib - 8) * 2**30,
                formula='max(32, ceil(1.25 * P_GiB) + 8) GiB')
