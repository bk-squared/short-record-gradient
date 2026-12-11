"""Simulation input or post-processing routine."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import numpy as np

UNKNOWN = 'cannot judge'


def energy_share_least_squares(t, energy, alpha, te, reference, *, window_samples=None):
    """Fit the first passing sample-clock window and report every candidate.

    Duration windows contain all samples in [t_k, t_k + 2/alpha]; the case-5
    alternative contains five consecutive samples. Fits use positive energies,
    with at least three required. Clock comparisons allow 1e-9 sample spacing.
    The floor is the suffix within ln(2) of the final log energy; C ranges use
    windows whose every sample precedes that suffix. No physical verdict is set.
    """
    t = np.asarray(t, dtype=float)
    energy = np.asarray(energy, dtype=float)
    if t.ndim != 1 or energy.shape != t.shape or len(t) < 2:
        raise ValueError('time and energy must be equal one-dimensional series with two samples')
    if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0) or not np.all(np.isfinite(energy)):
        raise ValueError('finite energy and strictly increasing finite times required')
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(te):
        raise ValueError('positive finite alpha and finite source end required')
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError('positive finite reference required')
    if window_samples not in (None, 5):
        raise ValueError('only the declared duration or five-sample window is supported')
    tolerance = float(np.median(np.diff(t))) * 1e-9
    starts = np.flatnonzero(t >= te + 4 / alpha - tolerance)
    if window_samples is None:
        starts = starts[t[starts] + 2 / alpha <= t[-1] + tolerance]
        ends = np.searchsorted(t, t[starts] + 2 / alpha + tolerance, side='right')
    else:
        starts = starts[starts + window_samples <= len(t)]
        ends = starts + window_samples
    positive = energy > 0
    log_energy = np.zeros(len(t), dtype=np.longdouble)
    log_energy[positive] = np.log(energy[positive].astype(np.longdouble))
    x = np.asarray(alpha * (t - te), dtype=np.longdouble)

    def window_sum(values):
        """Accumulate extended-precision moments once for all overlapping windows."""
        prefix = np.r_[np.longdouble(0), np.cumsum(values, dtype=np.longdouble)]
        return prefix[ends] - prefix[starts]

    counts = window_sum(positive)
    sx = window_sum(np.where(positive, x, 0))
    sy = window_sum(log_energy)
    sxx = window_sum(np.where(positive, x * x, 0))
    sxy = window_sum(x * log_energy)
    usable = counts >= 3
    ratio = np.full(len(starts), np.nan)
    log_c = np.full(len(starts), np.nan)
    denominator = counts * sxx - sx * sx
    usable &= denominator > 0
    ratio[usable] = -(counts[usable] * sxy[usable] - sx[usable] * sy[usable]) / denominator[usable] / 2
    log_c[usable] = (sy[usable] + 2 * sx[usable]) / counts[usable]
    passing = usable & (np.abs(ratio - 1) <= .02)
    floor_index = None
    if positive[-1]:
        within = positive & (np.abs(log_energy - log_energy[-1]) <= np.log(np.longdouble(2)))
        outside = np.flatnonzero(~within)
        floor_index = int(outside[-1] + 1) if len(outside) else 0
    before = np.zeros(len(starts), dtype=bool)
    if floor_index is not None:
        before = t[ends - 1] < t[floor_index] - tolerance
    ranged = log_c[usable & before]
    c_range = [float(np.exp(np.min(ranged))), float(np.exp(np.max(ranged)))] if len(ranged) else None
    result = dict(
        status=UNKNOWN, w=UNKNOWN, C=None, window_s=None,
        inputs=dict(alpha_per_s=float(alpha), source_end_s=float(te), reference=float(reference),
                    sample_count=len(t), record_s=[float(t[0]), float(t[-1])],
                    window_samples=window_samples, window_duration_s=None if window_samples else 2 / alpha,
                    clock_tolerance_s=tolerance, slope_relative_tolerance=.02),
        candidates=dict(start_indices=starts.tolist(), end_indices_inclusive=(ends - 1).tolist(),
                        start_s=t[starts].tolist(), end_s=t[ends - 1].tolist(),
                        slope_over_minus_2alpha=[float(v) if np.isfinite(v) else None for v in ratio],
                        positive_sample_counts=counts.astype(int).tolist(),
                        wholly_before_floor=before.tolist()),
        C_range=c_range, C_range_window_count=int(np.count_nonzero(usable & before)),
        floor=dict(status='located' if floor_index is not None else UNKNOWN,
                   index=floor_index, time_s=None if floor_index is None else float(t[floor_index]),
                   alpha_T=None if floor_index is None else float(alpha * t[floor_index])))
    hits = np.flatnonzero(passing)
    if len(hits):
        k = int(hits[0])
        coefficient = float(np.exp(log_c[k]))
        result.update(status='fit', C=coefficient, w=coefficient / reference,
                      window_s=[float(t[starts[k]]), float(t[ends[k] - 1])],
                      sample_indices=[int(starts[k]), int(ends[k] - 1)],
                      slope_over_minus_2alpha=float(ratio[k]), log_C=float(log_c[k]))
    return result


def recovered_maximum(rows, te):
    """Return R4's median E*10**(-dB/10) over native log lines after te."""
    levels = [row['energy'] * 10 ** (-row['db'] / 10)
              for row in rows if row['time_s'] > te]
    if not levels or not np.all(np.isfinite(levels)) or min(levels) <= 0:
        raise ValueError('positive finite recovered maxima after source end required')
    return float(np.median(levels))


def case2_item4(fit, reference_maximum, nominal_maximum, alpha, te,
                *, solver_dt=1.42824e-12, steps=(83489, 95368)):
    """Simulation input or post-processing routine."""
    if min(reference_maximum, nominal_maximum, alpha, solver_dt) <= 0:
        raise ValueError('positive maxima, alpha and timestep required')
    bounds = [float(alpha * solver_dt * step) for step in steps]
    interval = None
    outcome = UNKNOWN
    if fit['C_range'] is not None:
        interval = [float(alpha * te + .5 * np.log(c / nominal_maximum / 1e-5))
                    for c in fit['C_range']]
        if interval[0] > bounds[0] and interval[1] <= bounds[1]:
            outcome = 'agrees'
        elif interval[1] <= bounds[0]:
            outcome = 'other field content delayed the stop'
        elif interval[0] > bounds[1]:
            outcome = 'contradicts the share'
    return dict(
        diagnostic=True, P_c='unchanged: failed', outcome=outcome,
        C_range=fit['C_range'], reference_maximum=reference_maximum, nominal_maximum=nominal_maximum,
        nominal_minus_reference_db=float(10 * np.log10(nominal_maximum / reference_maximum)),
        w_nom=UNKNOWN if fit['C'] is None else fit['C'] / nominal_maximum,
        w_nom_range=None if fit['C_range'] is None else [c / nominal_maximum for c in fit['C_range']],
        alpha_T_crossing=interval, alpha_T_bounds=bounds, bounds_steps=list(steps),
        bounds_interval='(lower, upper]', solver_dt_s=solver_dt, alpha_per_s=alpha, source_end_s=te,
        formula='alpha*T_c = alpha*t_e + 0.5*ln((C/nominal_maximum)/1e-5)')
