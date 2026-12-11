"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from n4_shift import WEIGHTS, EDGES, response, objective

ROOT = Path(__file__).resolve().parent
GRID = np.round(np.arange(3, 16.0001, .05), 2)
RESTATED = (1., 1.5, 2., 3., 4.6, 6.6)
WINDOWS = ((4.6, 6.6), (6.65, 10.), (10.05, 16.))


def derivatives(omega, delta, duration):
    """Return S, S', S'', and the T and constant parts of (S_T-S_inf)'."""
    s = response(omega, delta, duration)
    first, second, late, constant = [np.zeros_like(s, dtype=complex) for _ in range(4)]
    for sign in (1, -1):
        den = 1 + 1j * (omega - sign * delta)
        qp = sign * 1j
        first += sign * qp / den**2
        second += sign * qp**2 * 2 / den**3
        if np.isfinite(duration):
            tail = np.exp(-den * duration)
            late -= sign * qp * duration * tail / den
            constant -= sign * qp * tail / den**2
            second -= sign * qp**2 * tail * (duration**2 / den + 2*duration/den**2 + 2/den**3)
    return s, first + late + constant, second, late, constant


def gradient(delta, duration, weight, edge):
    """Return the closed-form objective gradient for scalar or array delta."""
    omega = np.array([0., edge, -edge])
    s, ds, _, _, _ = derivatives(omega, np.asarray(delta)[..., None], duration)
    return -2 * np.real(ds / s * [weight, 1, 1]).sum(axis=-1)


def closed_h(delta, duration, weight, edge):
    """Return the analytic curvature, used only to differentiate H for J'''."""
    s, ds, dds, _, _ = derivatives(np.array([0., edge, -edge]), delta, duration)
    return float(-2*np.real((dds/s - (ds/s)**2)*[weight, 1, 1]).sum())


def quantities(delta, duration, weight, edge):
    """Simulation input or post-processing routine."""
    omega = np.array([0., edge, -edge])
    si = response(omega, delta, np.inf)
    _, _, _, dt, d0 = derivatives(omega, delta, duration)
    g = float(gradient(delta, duration, weight, edge))
    gdt = float(-2*np.real(dt/si*[weight, 1, 1]).sum())
    gd0 = float(-2*np.real(d0/si*[weight, 1, 1]).sum())
    gd = gdt + gd0
    h = float((gradient(delta+1e-5, duration, weight, edge)-gradient(delta-1e-5, duration, weight, edge))/2e-5)
    third = (closed_h(delta+1e-4, duration, weight, edge)-closed_h(delta-1e-4, duration, weight, edge))/2e-4
    return dict(g=g, g_D=gd, g_S=g-gd, g_DT=gdt, g_D0=gd0, H=h, J3=third,
                Delta_N=-g/h, Delta_D=-gd/h)


def optimum(duration, weight, edge):
    """Scan every 1e-3 point and refine all interior minima by a gradient root."""
    grid = np.linspace(.3, 6., 5701)
    values = objective(grid, duration, 'J', weight, edge)
    indices = list(np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:]) &
                                 ((values[1:-1] < values[:-2]) | (values[1:-1] < values[2:])))+1)
    if values[0] <= values[1]:
        indices.insert(0, 0)
    if values[-1] <= values[-2]:
        indices.append(len(grid)-1)
    candidates = [float(grid[i]) if i in (0, len(grid)-1) else
                  brentq(lambda d: gradient(d, duration, weight, edge), grid[i-1], grid[i+1], xtol=1e-14)
                  for i in indices]
    best = min(candidates, key=lambda d: objective(d, duration, 'J', weight, edge))
    return best, len(candidates)


def equal_optimum(duration, edge):
    """Use N-4's 1e-4 scan, 401 frequencies and bounded refinement with xatol 1e-8."""
    grid = np.linspace(.3, 6., 57001)
    omega = np.linspace(-edge, edge, 401)
    values = []
    for start in range(0, len(grid), 512):
        delta = grid[start:start+512, None]
        s = 0j
        for sign in (1, -1):
            den = 1+1j*(omega-sign*delta)
            numerator = 1 if np.isinf(duration) else 1-np.exp(-duration)*np.exp(1j*sign*delta*duration)*np.exp(-1j*omega*duration)
            s = s + sign*numerator/den
        values.extend(-np.min(np.abs(s)**2, axis=-1))
    values = np.asarray(values)
    indices = list(np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:]) &
                                 ((values[1:-1] < values[:-2]) | (values[1:-1] < values[2:])))+1)
    if values[0] <= values[1]:
        indices.insert(0, 0)
    if values[-1] <= values[-2]:
        indices.append(len(grid)-1)
    candidates = [grid[i] if i in (0, len(grid)-1) else minimize_scalar(
        lambda d: objective(d, duration, 'E', 1., edge), bounds=(grid[i-1], grid[i+1]),
        method='bounded', options={'xatol': 1e-8}).x for i in indices]
    return float(min(candidates, key=lambda d: objective(d, duration, 'E', 1., edge))), len(candidates)


def residual(omega, delta, duration):
    """Form S_T-S_inf with expm1 on the imaginary argument, avoiding tail cancellation."""
    return sum(-sign*np.exp(-duration)*(1+np.expm1(1j*(sign*delta-omega)*duration)) /
               (1+1j*(omega-sign*delta)) for sign in (1, -1))


def derivative_check(delta, weight, edge):
    """Simulation input or post-processing routine."""
    errors = []
    step = 1e-6*delta
    for duration in (4.6, 10., 16.):
        for omega in (0., edge, -edge):
            _, _, _, dt, d0 = derivatives(omega, delta, duration)
            fd = (residual(omega, delta+step, duration)-residual(omega, delta-step, duration))/(2*step)
            errors.append(abs(fd-dt-d0)/abs(dt+d0))
    error = max(errors)
    if error > 1e-6:
        raise RuntimeError(f'derivative check {weight=} {edge=} {error=}')
    return error


def comparator():
    """Check every stated comparator before generating any case-grid results."""
    base = optimum(np.inf, 1., 1.)[0]
    rows = []
    for duration, expected in zip((4.6, 5., 5.5, 6., 6.6, 7., 8.),
                                  (1.33464, 1.33075, 1.33601, 1.33948, 1.33401, 1.32832, 1.32093)):
        got = optimum(duration, 1., 1.)[0]-base
        rows.append(('Delta', duration, expected-1.32090, got, 2e-5))
    rows += [('delta_inf', np.inf, 1.32090, base, 1e-4),
             ('Delta_6.6', 6.6, .0131, optimum(6.6, 1., 1.)[0]-base, 2e-4),
             ('Delta_N', 6.6, .0130, quantities(base, 6.6, 1., 1.)['Delta_N'], 2e-4),
             ('g_inf', np.inf, 0., float(gradient(base, np.inf, 1., 1.)), 1e-9)]
    q = quantities(base, 6.6, 1., 1.)
    rows += [('split_g', 6.6, 0., q['g_D']+q['g_S']-q['g'], 1e-12),
             ('split_D', 6.6, 0., q['g_DT']+q['g_D0']-q['g_D'], 1e-12)]
    for name, t, ref, got, bar in rows:
        print('comparator', name, t, ref, got, got-ref, bar, flush=True)
        if abs(got-ref) > bar:
            raise RuntimeError('Comparator failed; case grid not run')
    if q['g_D'] == q['g']:
        raise RuntimeError('Comparator g_D must differ from g')
    return rows, q['g_D']-q['g']


def write_csv(name, rows):
    """Write every measured row with its named columns."""
    with (ROOT/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Run comparator first, all cases, and write all numbers without scientific verdicts."""
    wall, cpu = time.perf_counter(), time.process_time()
    comparisons, split_difference = comparator()
    rows, windows, summaries, branches = [], [], [], []
    for kind, weight, edge in [('J', w, a) for w in WEIGHTS for a in EDGES] + [('E', 1., a) for a in EDGES]:
        case = f'{kind}_w{weight:g}_a{edge:g}'
        solve = (lambda t: optimum(t, weight, edge)) if kind == 'J' else (lambda t: equal_optimum(t, edge))
        base, count = solve(np.inf)
        derivative_error = derivative_check(base, weight, edge) if kind == 'J' else ''
        case_rows = []
        for duration in sorted(set(GRID) | set(RESTATED) | {np.inf}):
            best, count = (base, count) if np.isinf(duration) else solve(duration)
            row = dict(case=case, objective=kind, w=weight, a=edge, T=duration, delta_inf=base,
                       delta_star=best, Delta=best-base, local_minima=count,
                       different_branch=abs(best-base)>.5, derivative_relative_error=derivative_error)
            row.update(quantities(base, duration, weight, edge) if kind == 'J' else
                       {key: '' for key in ('g','g_D','g_S','g_DT','g_D0','H','J3','Delta_N','Delta_D')})
            rows.append(row)
            if duration in GRID:
                case_rows.append(row)
                if row['different_branch']:
                    branches.append((case, duration, row['Delta']))
        exceed = [r['T'] for r in case_rows if abs(r['Delta']) >= .01]
        after = [r['T'] for r in case_rows if not exceed or r['T'] > max(exceed)]
        summaries.append(dict(case=case, threshold=('≤ 3' if after and after[0] == 3 else str(after[0]) if after else 'none through 16'),
                              shifts=[next(r['Delta'] for r in rows if r['case']==case and r['T']==t) for t in RESTATED]))
        if kind == 'J':
            selected_windows = [[r for r in case_rows if lo <= r['T'] <= hi] for lo, hi in WINDOWS]
            maxima = [max(abs(r['Delta']) for r in subset) for subset in selected_windows]
            bad = [r['T'] for subset, m in zip(selected_windows, maxima) for r in subset
                   if abs(r['Delta_N']-r['Delta']) > .10*m]
            later = [r['T'] for r in case_rows if r['T'] >= 4.6 and (not bad or r['T'] > max(bad))]
            x = later[0] if later else np.inf
            for index, (subset, m) in enumerate(zip(selected_windows, maxima), 1):
                reason = []
                if subset[0]['T'] < x:
                    reason.append('before X')
                if any(r['different_branch'] for r in subset):
                    reason.append('different branch')
                windows.append(dict(case=case, window=f'W{index}', M=m,
                    e_N=max(abs(r['Delta_N']-r['Delta']) for r in subset)/m,
                    second_order=max(abs(r['J3']*r['Delta_N']**2/(2*r['H'])) for r in subset)/m,
                    X=x, e_D=max(abs(r['g_S']/r['H']) for r in subset)/m,
                    e_T=max(abs(r['g_D0']/r['H']) for r in subset)/m,
                    envelope_T=max(abs(r['Delta'])*np.exp(r['T'])/(1+r['T']) for r in subset),
                    envelope_S=max(abs(r['Delta'])*np.exp(r['T']) for r in subset),
                    not_judged='; '.join(reason)))
        print('completed', case, flush=True)
    write_csv('n4b_shift.csv', rows)
    write_csv('n4b_windows.csv', windows)
    print('window_summary', json.dumps(windows), flush=True)


if __name__ == '__main__':
    main()
