"""Evaluate the Route D definition on staggered openEMS port records."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n2-route-d-input-1', 'n2-route-d-input-2', 'n2-route-d-input-3'])
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from round5_common import dft


RUNGS = (1.5, 2, 3, 4, 5, 6)
FORMULAS = {
    'dft': 'median(diff(t))*sum(y[t<=T]*exp(-2j*pi*f*t[t<=T])); all samples when T absent',
    'B': 'dft(u_time,V,f,T)-50*dft(i_time,I,f,T)',
    'A': 'dft(u_time,V,f,T)+50*dft(i_time,I,f,T)',
    'g': '(B_plus(T)/A_plus(T)-B_minus(T)/A_minus(T))/(2*h)',
    'g_ref': '(B_plus/A_plus-B_minus/A_minus)/(2*h)',
    'g_b': '(B_plus(T)/A_plus-B_minus(T)/A_minus)/(2*h)',
    'epsilon_g': 'abs(g(T)-g_ref)/abs(g_ref)',
    'epsilon_b': 'abs(g_b(T)-g_ref)/abs(g_ref)',
    'R_b': 'epsilon_b/((1+alpha*T)*exp(-alpha*T))',
    'R_b_over_F_D': 'R_b/F_D',
    'difference': 'R_b/F_D-R/F_D',
    'floor_over_epsilon_b': 'floor/epsilon_b',
    'reproduction_relative_error': 'abs(epsilon_g/law_measured-1)',
    'bar': 'abs(R_b/F_D-1)<=0.02 at all six T',
}


def waves(record, frequency, T=None):
    """Return B and A with each channel cut on its own native time grid."""
    voltage = dft(record['u_time'], record['voltage'], [frequency], T)[0]
    current = dft(record['i_time'], record['current'], [frequency], T)[0]
    return voltage - 50 * current, voltage + 50 * current


def reference_gradient(plus, minus, frequency, h):
    'Numerical simulation or post-processing.'
    bp, ap = waves(plus, frequency)
    bm, am = waves(minus, frequency)
    return (bp / ap - bm / am) / (2 * h)


def epsilon_g(plus, minus, frequency, h, T):
    """Return the normalized error with incident and reflected waves cut at T."""
    bp, ap = waves(plus, frequency, T)
    bm, am = waves(minus, frequency, T)
    gradient = (bp / ap - bm / am) / (2 * h)
    reference = reference_gradient(plus, minus, frequency, h)
    return float(abs(gradient - reference) / abs(reference))


def epsilon_b(plus, minus, frequency, h, T):
    """Return the normalized error with only reflected waves cut at T."""
    bp, _ = waves(plus, frequency, T)
    bm, _ = waves(minus, frequency, T)
    _, ap = waves(plus, frequency)
    _, am = waves(minus, frequency)
    gradient = (bp / ap - bm / am) / (2 * h)
    reference = reference_gradient(plus, minus, frequency, h)
    return float(abs(gradient - reference) / abs(reference))


def run(input_root, analysis_path, output_path):
    """Write reproduction first; stop before epsilon_b if any row misses."""
    meta_path = input_root / 'meta.json'
    law_path = input_root / 'law.csv'
    meta = json.loads(meta_path.read_text())
    analysis = json.loads(analysis_path.read_text())
    frequency, h = meta['frequency_hz'], meta['h']
    alpha = -analysis['routes'][0]['s'][0]
    with law_path.open() as handle:
        law = list(csv.DictReader(handle))
    selected = []
    for rung in RUNGS:
        matches = [row for row in law if float(row['T_over_tau']) == rung]
        if len(matches) != 1:
            raise RuntimeError(f'expected one law row at {rung}')
        selected.append(matches[0])
    records = {}
    paths = [meta_path, law_path, analysis_path]
    for label in ('reference', 'plus', 'minus'):
        path = input_root / f'{label}.npz'
        with np.load(path) as archive:
            records[label] = {key: archive[key] for key in ('u_time', 'voltage', 'i_time', 'current')}
        paths.append(path)
    result = dict(verdict='', formulas=FORMULAS, frequency_hz=frequency, h=h,
                  alpha_per_s=alpha, declared_words=dict(comparator_percent=0.115,
                  comparator_db=0.108, stop_step=41647),
                  inputs={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                  rows=[])
    for stored in selected:
        T = float(stored['T_s'])
        matches = [row for row in analysis['rows'] if row['T_s'] == T]
        if len(matches) != 1:
            raise RuntimeError(f'expected exact analysis T_s match at {T!r}')
        row = matches[0]
        actual = epsilon_g(records['plus'], records['minus'], frequency, h, T)
        measured = float(stored['measured'])
        relative = abs(actual / measured - 1)
        result['rows'].append(dict(T_over_tau=float(stored['T_over_tau']), T_s=T,
                                  alpha_T=alpha*T, epsilon_g=actual, law_measured=measured,
                                  reproduction_relative_error=relative, reproduction_pass=bool(relative <= 1e-9),
                                  floor=float(stored['floor']), R=row['R'], F_D=row['F_D'],
                                  R_over_F_D=row['R_over_F_D']))
    result['reproduction_pass'] = all(row['reproduction_pass'] for row in result['rows'])
    if result['reproduction_pass']:
        for row in result['rows']:
            error = epsilon_b(records['plus'], records['minus'], frequency, h, row['T_s'])
            R_b = error / ((1 + alpha*row['T_s']) * np.exp(-alpha*row['T_s']))
            ratio = R_b / row['F_D']
            row.update(epsilon_b=error, R_b=float(R_b), R_b_over_F_D=float(ratio),
                       difference=float(ratio-row['R_over_F_D']), floor_over_epsilon_b=row['floor']/error,
                       absolute_departure=float(abs(ratio-1)), inside_bar=bool(abs(ratio-1) <= .02))
        result['all_six_inside_bar'] = all(row['inside_bar'] for row in result['rows'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['reproduction_pass'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path(_public_input('n2-route-d-input-1')))
    parser.add_argument('--analysis', type=Path, default=Path(_public_input('n2-route-d-input-2')))
    parser.add_argument('--output', type=Path, default=Path(_public_input('n2-route-d-input-3')))
    args = parser.parse_args()
    sys.exit(run(args.input_root, args.analysis, args.output))
