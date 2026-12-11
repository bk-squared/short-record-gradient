"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

from n4_shift import response as n4_response

ROOT = Path(__file__).resolve().parent
RIPPLE = 0.01
MAIN_TIMES = (1.0, 1.5, 2.0, 3.0, 4.6, 6.6)
PC_TIMES = tuple(round(4.6 + .05 * i, 2) for i in range(149))
PASSBAND = np.arange(-10000, 10001) * 1e-4
BAND_GRID = np.arange(-20000, 20001) * 1e-4
FIG_GRID = np.arange(-30000, 30001) * 1e-4



def s11(omega, m, g, duration=np.inf):
    """Return direct -1 plus the two +g pole residues, with broadcast inputs."""
    total = -1.0 + 0j
    for sign in (1, -1):
        denominator = g + 1j * (np.asarray(omega) - sign * m)
        numerator = 1.0 if np.isinf(duration) else -np.expm1(-denominator * duration)
        total = total + g * numerator / denominator
    return total


def objective(m, g, duration):
    """Return the sum of squared power residuals at -1, 0 and +1."""
    total = 0.0
    for omega in (-1.0, 0.0, 1.0):
        total = total + (np.abs(s11(omega, m, g, duration)) ** 2 - RIPPLE) ** 2
    return total


def local_minima(values):
    """Return indices strictly below every available neighbour, including boundaries."""
    values = np.asarray(values)
    mask = np.ones(values.shape, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == dj == 0:
                continue
            own = (slice(max(0, -di), min(values.shape[0], values.shape[0] - di)),
                   slice(max(0, -dj), min(values.shape[1], values.shape[1] - dj)))
            other = (slice(max(0, di), min(values.shape[0], values.shape[0] + di)),
                     slice(max(0, dj), min(values.shape[1], values.shape[1] + dj)))
            mask[own] &= values[own] < values[other]
    return np.argwhere(mask)


def grid_candidates(duration, upper, chunk_rows):
    """Scan L8 in row chunks with one-row halos so L3 is unchanged at seams."""
    axis = .1 + .002 * np.arange(round((upper - .1) / .002) + 1)
    seeds = []
    for start in range(0, len(axis), chunk_rows):
        stop = min(start + chunk_rows, len(axis))
        lo, hi = max(0, start - 1), min(len(axis), stop + 1)
        values = objective(axis[lo:hi, None], axis[None, :], duration)
        for i, j in local_minima(values):
            row = lo + int(i)
            if start <= row < stop:
                seeds.append((float(axis[row]), float(axis[j])))
    return seeds


def distinct_minima(minima):
    """Merge locations within Euclidean distance 1e-6, retaining the lowest residual."""
    distinct = []
    for row in sorted(minima, key=lambda item: item['C_T']):
        if not any(np.hypot(row['m'] - old['m'], row['g'] - old['g']) <= 1e-6
                   for old in distinct):
            distinct.append(row)
    return distinct


def smallest_minima(minima):
    """Return all smallest residuals, treating residuals <=1e-20 as equal (L13)."""
    best = min(row['C_T'] for row in minima)
    return [row for row in minima if row['C_T'] == best or
            (best <= 1e-20 and row['C_T'] <= 1e-20)]


def box_rule(minima, upper, can_enlarge):
    """Apply L7 to refined minima and return enlargement, eligibility and fit labels."""
    if not minima:
        raise RuntimeError('Grid returned no strict local minimum; no design can be read.')
    for row in minima:
        row['at_box'] = min(row['m'] - .1, upper - row['m'],
                            row['g'] - .1, upper - row['g']) <= .01
    best = smallest_minima(minima)
    interior = [row for row in minima if not row['at_box'] and row['equal_ripple']]
    edge_equal = any(row['at_box'] and row['equal_ripple'] for row in minima)
    edge_best = any(row['at_box'] for row in best)
    enlarge = can_enlarge and (edge_equal or edge_best)
    blocked = edge_equal or (edge_best and not interior)
    status = ('enlarge' if enlarge else 'no interior design' if blocked else
              'equal-ripple design' if interior else 'no equal-ripple design at this T')
    for row in minima:
        row['readable'] = status == 'equal-ripple design' and row in interior
        row['label'] = ('at the box' if row['at_box'] else
                        'not read (box)' if blocked and row['equal_ripple'] else
                        'equal-ripple design' if row['equal_ripple'] else
                        'three-point fit' if row['C_T'] <= 1e-10 else 'least-squares design')
    return dict(enlarge=enlarge, status=status,
                interior_equal_ripple_count=len(interior))


def search(duration, chunk_rows=64):
    """Refine every L3 candidate using bounded Nelder-Mead and apply L7 once."""
    attempts = []
    for upper in (8.0, 16.0):
        seeds = grid_candidates(duration, upper, chunk_rows)
        refined = []
        for m, g in seeds:
            fit = minimize(lambda x: float(objective(x[0], x[1], duration)), (m, g),
                           method='Nelder-Mead', bounds=((.1, upper), (.1, upper)),
                           options={'xatol': 1e-10})
            if not fit.success:
                raise RuntimeError(f'Nelder-Mead failed: {fit.message}; seed={(m, g)}')
            refined.append(dict(m=float(fit.x[0]), g=float(fit.x[1]), C_T=float(fit.fun),
                                iterations=int(fit.nit)))
        minima = distinct_minima(refined)
        for row in minima:
            maximum = float(np.max(np.abs(s11(PASSBAND, row['m'], row['g'], duration)) ** 2))
            row['max_truncated_power'] = maximum
            row['equal_ripple'] = row['C_T'] <= 1e-10 and maximum <= .01001
        ruling = box_rule(minima, upper, upper == 8.0)
        attempts.append(dict(upper=upper, grid_local_minima=len(seeds),
                             distinct_refined_minima=len(minima),
                             interior_equal_ripple_minima=ruling['interior_equal_ripple_count'],
                             ruling=ruling, minima=minima))
        if not ruling['enlarge']:
            return dict(status=ruling['status'], upper=upper, attempts=attempts,
                        counts={key: attempts[-1][key] for key in
                                ('grid_local_minima', 'distinct_refined_minima',
                                 'interior_equal_ripple_minima')}, minima=minima)
    raise RuntimeError('Unreachable box search state')


def finite_comparator():
    """Gate all nine clarification-8 points against independent impulse quadrature."""
    rows = []
    for m, g, duration in ((1.6583, 1.5, 1.0), (1.6583, 1.5, 3.0), (2.5, 1.0, 2.0)):
        for omega in (-1.0, 0.0, 1.0):
            def integrand(t):
                return 2 * g * np.exp(-g * t) * np.cos(m * t) * np.exp(-1j * omega * t)
            real, real_error = quad(lambda t: integrand(t).real, 0, duration,
                                    epsabs=1e-12, epsrel=1e-12)
            imag, imag_error = quad(lambda t: integrand(t).imag, 0, duration,
                                    epsabs=1e-12, epsrel=1e-12)
            measured = complex(s11(omega, m, g, duration))
            reference = -1 + complex(real, imag)
            error = abs(measured - reference)
            rows.append(dict(m=m, g=g, T_prime=duration, omega=omega,
                             closed_form=[measured.real, measured.imag],
                             quadrature=[reference.real, reference.imag], error=error,
                             quadrature_error_estimate=real_error + imag_error,
                             within_tolerance=error <= 1e-8))
    if not all(row['within_tolerance'] for row in rows):
        raise RuntimeError(f'Finite-T comparator failed; nothing below is read: {rows}')
    return rows


def infinite_comparator(result):
    """Gate the searched untruncated design, objective and reflection-zero positions."""
    candidates = [row for row in result['minima'] if row['readable']]
    if len(candidates) != 1:
        raise RuntimeError('Untruncated comparator needs the unique interior design.')
    row = candidates[0]
    m, g = row['m'], row['g']
    zero_squared = m * m - g * g
    zeros = [-float(np.sqrt(zero_squared)), float(np.sqrt(zero_squared))] if zero_squared >= 0 else []
    checks = dict(residual=row['C_T'] < 1e-12,
                  design=abs(m - np.sqrt(11) / 2) <= 1e-6 and abs(g - 1.5) <= 1e-6,
                  zeros=len(zeros) == 2 and
                  max(abs(zeros[0] + 1 / np.sqrt(2)), abs(zeros[1] - 1 / np.sqrt(2))) <= 1e-4)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(f'Untruncated comparator failed: {checks}, {row}, {zeros}')
    return dict(checks=checks, reflection_zeros=zeros, m=m, g=g, C_infinity=row['C_T'])


def band(m, g):
    """Solve L10's even quartic globally and check every in-window edge on the grid."""
    a = 2 * (g * g - m * m)
    b = (g * g + m * m) ** 2 - 4 * g * g * m * m / (1 - RIPPLE)
    discriminant = a * a - 4 * b
    intervals = []
    if discriminant >= 0:
        lower = (-a - np.sqrt(discriminant)) / 2
        upper = (-a + np.sqrt(discriminant)) / 2
        if upper >= 0:
            outer = float(np.sqrt(upper))
            if lower > 0:
                inner = float(np.sqrt(lower))
                intervals = [[-outer, -inner], [inner, outer]]
            else:
                intervals = [[-outer, outer]]
    power = np.abs(s11(BAND_GRID, m, g)) ** 2
    inside = power <= RIPPLE
    transitions = np.flatnonzero(inside[:-1] != inside[1:])
    grid_edges = [float((BAND_GRID[i] + BAND_GRID[i + 1]) / 2) for i in transitions]
    edges = sorted(set(edge for interval in intervals for edge in interval))
    checks = []
    for edge in edges:
        if abs(edge) <= 2:
            nearby = [abs(edge - grid_edge) for grid_edge in grid_edges]
            if abs(edge) == 2 and bool(inside[0 if edge < 0 else -1]):
                nearby.append(0.0)
            error = min(nearby) if nearby else None
            checks.append(dict(edge=edge, error=error,
                               within_tolerance=error is not None and error <= 2e-4))
    fault = any(not check['within_tolerance'] for check in checks)
    center = float(abs(s11(0.0, m, g)) ** 2)
    return dict(status='code fault: band column stopped' if fault else 'none' if not intervals else 'ok',
                intervals=intervals, edges=edges, grid_edges=grid_edges, grid_checks=checks,
                B_over_2=None if fault or not intervals else (intervals[-1][1] - intervals[0][0]) / 2,
                split=center > RIPPLE, inner_edges=edges[1:-1] if len(intervals) == 2 else [],
                summed_width_over_2=None if fault else sum(hi - lo for lo, hi in intervals) / 2,
                center_power=center, center_db=float(10 * np.log10(center)) if center else None)


def metrics(row, baseline, band_enabled=True):
    """Attach all reported quantities against the computed infinite-record design."""
    m, g = row['m'], row['g']
    power = np.abs(s11(PASSBAND, m, g)) ** 2
    index = int(np.argmax(power))
    row.update(rho_T=(m / g) / (baseline['m'] / baseline['g']) - 1,
               delta_k_Q_L=(m - baseline['m']) / baseline['g'],
               delta_Q_e_over_Q_e=baseline['g'] / g - 1,
               D_T=float(10 * np.log10(power[index]) - 10 * np.log10(RIPPLE)),
               long_run_max_power=float(power[index]), long_run_max_omega=float(PASSBAND[index]),
               band=band(m, g) if band_enabled else
               dict(status='band column stopped after earlier code fault'))


def condition(case, prediction):
    """Read a condition on every design; labelled times never pass (L4-L7)."""
    designs = [row for row in case['minima'] if row['readable']]
    individual = []
    for row in case['minima']:
        rho, degradation = row['rho_T'], row['D_T']
        individual.append(dict(m=row['m'], g=row['g'], label=row['label'], readable=row['readable'],
                               rho_T=rho, D_T=degradation,
                               rho_condition=rho > .01 if prediction == 'P-a' else abs(rho) <= .01,
                               D_condition=degradation > 1 if prediction == 'P-a' else abs(degradation) <= .1))
    holds = case['status'] == 'equal-ripple design' and bool(designs) and all(
        row['rho_condition'] and row['D_condition'] for row in individual if row['readable'])
    return dict(alpha_T=case['alpha_T'], status=case['status'], all_designs_condition=holds,
                designs=individual)


def persistence(cases):
    """Return the first sampled time whose entire suffix passes, including labelled times."""
    rows = [condition(case, 'P-c') for case in sorted(cases, key=lambda case: case['alpha_T'])]
    suffix = True
    recovery = None
    for row in reversed(rows):
        suffix = suffix and row['all_designs_condition']
        if suffix:
            recovery = row['alpha_T']
    return dict(inputs=rows, persistent_recovery_alpha_T=recovery,
                condition_by_6p6=recovery is not None and recovery <= 6.6,
                observation='no persistent recovery observed through αT 12' if recovery is None else
                'persistent recovery on the declared grid through αT 12',
                values_at_12=rows[-1] if rows else None)


def prediction_inputs(cases):
    """Write P-a's three readings, L11 branch inputs and P-c's full persistence inputs."""
    pa = [condition(case, 'P-a') for case in cases if case['alpha_T'] in (1, 1.5, 2)]
    count = sum(row['all_designs_condition'] for row in pa)
    pc = persistence([case for case in cases if case['alpha_T'] in PC_TIMES])
    interval = [row for row in pc['inputs'] if row['alpha_T'] <= 6.6]
    pc['interval_4p6_6p6'] = dict(
        max_abs_rho=max(abs(d['rho_T']) for row in interval for d in row['designs']),
        max_abs_D=max(abs(d['D_T']) for row in interval for d in row['designs']),
        all_times_readable=all(row['status'] == 'equal-ripple design' for row in interval))
    return {'P-a': dict( inputs=pa, all_three_condition=count == 3,
                         L11_branch='all three' if count == 3 else 'some' if count else 'none'),
            'P-b': dict( inputs=[dict(alpha_T=case['alpha_T'], values=[
                dict(m=row['m'], g=row['g'], label=row['label'],
                     delta_Q_e_over_Q_e=row['delta_Q_e_over_Q_e']) for row in case['minima']])
                for case in cases]), 'P-c': pc}


def curve_data(row, duration, baseline):
    """Store per-frequency traces and the L13 positive-passband discrepancy mark."""
    long_power = np.abs(s11(FIG_GRID, row['m'], row['g'])) ** 2
    truncated = np.abs(s11(FIG_GRID, row['m'], row['g'], duration)) ** 2
    reference = np.abs(s11(FIG_GRID, baseline['m'], baseline['g'])) ** 2
    transmission = np.abs(n4_response(FIG_GRID / row['g'], row['m'] / row['g'], np.inf)) ** 2
    selection = np.flatnonzero((FIG_GRID >= 0) & (FIG_GRID <= 1))
    index = int(selection[np.argmax(np.abs(long_power[selection] - reference[selection]))])
    return dict(omega=FIG_GRID.tolist(), long_run_power=long_power.tolist(),
                truncated_power=truncated.tolist(), matched_omega=[-1, 0, 1],
                sibling_long_run_transmission_power=transmission.tolist(),
                sibling_power_balance_max_error=float(np.max(np.abs(long_power + transmission - 1))),
                matched_power=(np.abs(s11(np.array([-1, 0, 1]), row['m'], row['g'], duration)) ** 2).tolist(),
                largest_difference=dict(omega=float(FIG_GRID[index]), power=float(long_power[index]),
                                        reference_power=float(reference[index]),
                                        absolute_linear_difference=float(abs(long_power[index] - reference[index])),
                                        cause='unknown'))


def main():
    """Run both gates before finite searches and serialize factual JSON, with no verdicts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'n4c_chebyshev.json')
    parser.add_argument('--chunk-rows', type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.chunk_rows <= 256:
        parser.error('--chunk-rows must be in [1,256] to retain the memory bound')
    started, cpu = time.perf_counter(), time.process_time()
    finite_gate = finite_comparator()
    infinite = search(np.inf, args.chunk_rows)
    baseline = infinite_comparator(infinite)
    band_enabled = True
    band_faults = []
    for row in infinite['minima']:
        metrics(row, baseline, band_enabled)
        if row['band']['status'].startswith('code fault'):
            band_enabled = False
            band_faults.append(dict(alpha_T='infinity', m=row['m'], g=row['g'], diagnostic=row['band']))
    cases = []
    for alpha_t in sorted(set(MAIN_TIMES) | set(PC_TIMES)):
        duration = alpha_t / baseline['g']
        result = search(duration, args.chunk_rows)
        result.update(alpha_T=alpha_t, T_prime=duration)
        for row in result['minima']:
            metrics(row, baseline, band_enabled)
            if row['band']['status'].startswith('code fault'):
                band_enabled = False
                band_faults.append(dict(alpha_T=alpha_t, m=row['m'], g=row['g'], diagnostic=row['band']))
            if alpha_t in MAIN_TIMES:
                row['curve'] = curve_data(row, duration, baseline)
        cases.append(result)
        print(f"alphaT={alpha_t:g} status={result['status']} counts={result['counts']}", flush=True)
    record = dict(design='',
                  comparator_finite=finite_gate, comparator_infinite=baseline,
                  infinite_search=infinite, cases=cases, predictions=prediction_inputs(cases),
                  band_code_faults=band_faults,
                  expectation=dict(omega=FIG_GRID.tolist(), power=(np.abs(
                      s11(FIG_GRID, baseline['m'], baseline['g'])) ** 2).tolist()),
                  formulas=dict(T_prime='alpha_T/g_infinity', rho_T='(m/g)/(m_infinity/g_infinity)-1',
                                delta_k_Q_L='(m-m_infinity)/g_infinity',
                                delta_Q_e_over_Q_e='g_infinity/g-1',
                                D_T='10*log10(max_grid(|S11,infinity|^2)/0.01)',
                                C_T='sum_{Omega=-1,0,1} (|S11,T|^2-0.01)^2',
                                band='(g^2+m^2-Omega^2)^2+4*g^2*Omega^2=4*g^2*m^2/(1-r)'),
                  execution=dict(chunk_rows=args.chunk_rows, grid_step=.002, frequency_step=1e-4,
                                 wall_seconds=time.perf_counter() - started,
                                 process_cpu_seconds=time.process_time() - cpu, gpu_hours=0,
                                 memory='estimated: <1 GiB working arrays at 64 rows; RSS not measured'))
    args.output.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print('wrote', args.output, flush=True)


if __name__ == '__main__':
    main()
