"""A3: final sustained threshold crossing by log-error interpolation in time."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import math
from common import FIG, csv_rows, result, missing


def crossing(times, errors, threshold=0.01):
    if len(times) != len(errors) or len(times) < 2:
        raise ValueError('matching series of at least two samples required')
    if any(b <= a for a, b in zip(times, times[1:])) or any(e < 0 for e in errors):
        raise ValueError('increasing time and nonnegative errors required')
    failures = [i for i, e in enumerate(errors) if e >= threshold]
    if not failures:
        return {'time': None, 'upper_bound': times[0], 'bracket': [0, 0]}
    i = failures[-1]
    if i == len(times)-1:
        return {'time': None, 'lower_bound': times[-1], 'bracket': [i, i]}
    if errors[i+1] == 0:
        raise ValueError('log-linear crossing requires a positive bracketing error')
    fraction = math.log(threshold/errors[i]) / math.log(errors[i+1]/errors[i])
    return {'time': times[i]+fraction*(times[i+1]-times[i]), 'bracket': [i, i+1]}


def run():
    path = FIG / 'energy_stop_cavity_s11_gradient.csv'
    rows = csv_rows(path)
    value = crossing([float(r['T_s']) for r in rows], [float(r['gradient_relative_error']) for r in rows])
    value['time_us'] = None if value['time'] is None else value['time']*1e6
    bracket = [rows[i]['csv_line'] for i in value['bracket']]
    return result('A3', '1.6–1.8 us', {'board_2': value, 'board_1': None},
                  {'board_2_us': None if value['time_us'] is None else f"{value['time_us']:.1f}", 'board_1_us': None},
                  'not stored', [path, _public_sim/'end_criteria/s11_gradient_curve.py'],
                  {'board_2': {'all_lines': [r['csv_line'] for r in rows], 'crossing_lines': bracket}},
                  'CSV is one record, board 2 per round21b/check.json. Crossing is the last downward crossing, sustained through the final stored sample; no assertion beyond the record.',
                  [missing('energy_stop_cavity_s11_gradient.csv has no board column and one T series; round21b_results/check.json identifies board_2.',
                           'Analyse the board_1 reference prefixes at TM110 to produce its direct-DFT gradient error curve; the supplied CSV supplies only board_2.')])
