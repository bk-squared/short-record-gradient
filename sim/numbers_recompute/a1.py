"""A1: normalize counted off-resonance ratios by the reference sensitivity."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from collections import defaultdict
from common import ROOT, csv_rows, truth, result


def normalized(row):
    return float(row['r_over_eps']) * (1 + float(row['delta_hwhm']) ** 2) * 10 ** (float(row['dS_ref_rel_fres_db']) / 20)


def run():
    path = _PublicPath('runs/round30d_results/per_pair.csv')
    groups = defaultdict(list)
    for row in csv_rows(path):
        if truth(row['counted']) and 5 <= abs(float(row['delta_hwhm'])) <= 20:
            groups[(row['solver'], row['structure'])].append(row)
    values, rounded, used = {}, {}, {}
    expected = {'Meep/2D_cavity_Qd3000': ['1.00–1.01', '0.91–1.12'],
                'Meep/2D_cavity_Qd1000': ['1.00–1.04', '0.77–1.41'],
                'Meep/2D_cavity_Qd300': ['0.97–1.17', '0.50–3.76'],
                'openEMS/cavity_Qd1000': ['0.91–1.16', '0.52–1.00']}
    for pair, rows in groups.items():
        key = '/'.join(pair)
        n, raw = [normalized(r) for r in rows], [float(r['r_over_eps']) for r in rows]
        values[key] = {'normalized': [min(n), max(n)], 'r_over_eps': [min(raw), max(raw)]}
        rounded[key] = ['–'.join(f'{v:.2f}' for v in values[key][name]) for name in ('normalized', 'r_over_eps')]
        used[key] = [r['csv_line'] for r in rows]
    return result('A1', expected, values, rounded, 'same' if rounded == expected else 'differs',
                  [path, _PublicPath(__file__).with_name('d_offres_measure.py')], used,
                  'Producer lines 50–55 and 75–80 define dS_ref_rel_fres_db=20log10(|dref(bin)|/|dref(resonance)|). Formula: (r/eps)*(1+delta²)*10^(dB/20).')
