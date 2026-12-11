"""Evaluate the fixed N-4 equal-decay two-pole design and record its scan minima."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent
WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
EDGES = (0.5, 0.75, 1.0, 1.5, 2.0)
TIMES = (1.0, 1.5, 2.0, 3.0, 4.6, 6.6, np.inf)
BOUNDS = (0.3, 6.0)
XATOL = 1e-8
FORMULAS = {
    'S': 'sum_{s=+1,-1} s*(1-exp((-1+j*s*delta-j*omega)*T))/(1+j*(omega-s*delta)); numerator=1 for T=inf',
    'J': '-(w*ln(abs(S(0))**2)+ln(abs(S(a))**2)+ln(abs(S(-a))**2))',
    'E': '-min(abs(S(omega))**2), omega=linspace(-a,a,401)',
    'delta_shift': 'delta_star(T)-delta_star(6.6); alpha_bar=1',
    'minima': 'strict-or-one-sided-strict interior grid minima; endpoint if no greater than its neighbor; refine each interior candidate',
}


def response(omega, delta, duration):
    """Return the equal-decay response, using infinity for the untruncated record."""
    out = 0j
    for sign in (1, -1):
        denominator = 1 + 1j * (omega - sign * delta)
        numerator = 1 if np.isinf(duration) else -np.expm1(-denominator * duration)
        out = out + sign * numerator / denominator
    return out


def objective(delta, duration, kind='J', weight=1.0, edge=1.0):
    """Simulation input or post-processing routine."""
    delta = np.asarray(delta)
    omega = np.array([0.0, edge, -edge]) if kind == 'J' else np.linspace(-edge, edge, 401)
    power = np.abs(response(omega, delta[..., None], duration)) ** 2
    if kind == 'J':
        return -(np.log(power) * np.array([weight, 1, 1])).sum(axis=-1)
    return -power.min(axis=-1)


def optimum(duration, kind='J', weight=1.0, edge=1.0):
    """Simulation input or post-processing routine."""
    step = 0.001 if kind == 'J' else 0.0001
    grid = np.linspace(*BOUNDS, round((BOUNDS[1] - BOUNDS[0]) / step) + 1)
    values = np.concatenate([objective(grid[start:start + 512], duration, kind, weight, edge)
                             for start in range(0, len(grid), 512)])
    interior = np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:]) &
                              ((values[1:-1] < values[:-2]) | (values[1:-1] < values[2:]))) + 1
    indices = list(interior)
    if values[0] <= values[1]:
        indices.insert(0, 0)
    if values[-1] <= values[-2]:
        indices.append(len(grid) - 1)
    function = lambda d: float(objective(d, duration, kind, weight, edge))
    minima = []
    for index in indices:
        if index in (0, len(grid) - 1):
            location = grid[index]
        else:
            fit = minimize_scalar(function, bounds=(grid[index - 1], grid[index + 1]),
                                  method='bounded', options={'xatol': XATOL})
            if not fit.success:
                raise RuntimeError(fit.message)
            location = fit.x
        minima.append((float(location), function(location)))
    if kind == 'J':
        fit = minimize_scalar(function, bounds=BOUNDS, method='bounded', options={'xatol': XATOL})
        if not fit.success:
            raise RuntimeError(fit.message)
        if fit.fun < min(value for _, value in minima):
            nearest = min(range(len(minima)), key=lambda i: abs(minima[i][0] - fit.x))
            minima[nearest] = (float(fit.x), float(fit.fun))
    best = min(minima, key=lambda pair: pair[1])
    return best[0], minima


def comparator():
    """Stop before the case grid unless all manuscript comparisons pass 1e-3."""
    rows = []
    for kind, references in [('J', (1.238, .501, .173, .026, .0007)),
                             ('E', (1.352, .626, .326, .282, .0024))]:
        baseline = optimum(6.6, kind)[0]
        for duration, reference in zip(TIMES[:5], references):
            measured = optimum(duration, kind)[0] - baseline
            rows.append((kind, duration, reference, measured, measured - reference))
    measured = optimum(np.inf)[0]
    rows.append(('J optimum', np.inf, 1.321, measured, measured - 1.321))
    for row in rows:
        print('comparator', *row, flush=True)
    if any(abs(row[-1]) > .001 for row in rows):
        raise RuntimeError('Comparator differs from FACT by more than 1e-3; grid not run.')
    return rows


def write_csv(name, rows):
    """Write formulas as a JSON metadata line followed by the CSV column header."""
    with (ROOT / name).open('w', newline='') as handle:
        handle.write('# ' + json.dumps(FORMULAS, ensure_ascii=True) + '\n')
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Evaluate the comparator and write the case and rho-grid CSVs."""
    started = time.perf_counter()
    cpu_started = time.process_time()
    comparisons = comparator()
    cases = [('J', w, a) for w in WEIGHTS for a in EDGES] + [('E', 1.0, a) for a in EDGES]
    results, rho, all_minima = [], [], []
    for kind, weight, edge in cases:
        baseline = optimum(6.6, kind, weight, edge)[0]
        case = f'{kind}_w{weight:g}_a{edge:g}'
        durations = sorted(set(TIMES) | set(np.round(np.arange(4.6, 6.6001, .05), 2)))
        for duration in durations:
            delta, minima = optimum(duration, kind, weight, edge)
            row = dict(case=case, objective=kind, w=weight, a=edge, T=duration,
                       delta_star=delta, delta_shift=delta - baseline, local_minima=len(minima),
                       at_bracket=abs(delta - BOUNDS[0]) <= .01 or abs(delta - BOUNDS[1]) <= .01)
            if duration in TIMES:
                results.append(row)
            if 4.6 <= duration <= 6.6:
                rho.append(row)
            for rank, (location, value) in enumerate(minima, 1):
                all_minima.append(dict(case=case, T=duration, minimum=rank, delta=location,
                                       value=value, global_minimum=location == delta,
                                       at_bracket=min(abs(location - end) for end in BOUNDS) <= .01))
        print('completed', case, flush=True)
    for name, rows in [('results.csv', results), ('rho_grid.csv', rho), ('minima.csv', all_minima)]:
        write_csv(name, rows)
    worst = max(rho, key=lambda row: abs(row['delta_shift']))
    print('largest', worst, flush=True)


if __name__ == '__main__':
    main()
