"""A4: derive widths, separation and overlap from each stored mesh row."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import math
import re
from common import HERE, result


def mesh_values(frequencies_hz, qs):
    widths = [f/(2*q) for f, q in zip(frequencies_hz, qs)]
    alpha = [2*math.pi*w for w in widths]
    delta = 2*math.pi*abs(frequencies_hz[1]-frequencies_hz[0])
    return {'halfwidth_MHz': [w/1e6 for w in widths],
            'delta_omega_over_mean_alpha': delta/(sum(alpha)/2),
            'overlap_per_mode': [a/math.hypot(a, delta) for a in alpha]}


def run():
    path = HERE / 'inputs/20261122-mesh-trend.md'
    values, used = {}, {}
    for line, text in enumerate(path.read_text().splitlines(), 1):
        cells = [v.strip() for v in text.split('|')]
        if len(cells) < 5 or not re.fullmatch(r'0\.(?:5 mm \(ND9\)|25 mm|125 mm)', cells[1]):
            continue
        fs = [float(cells[i].split()[0])*1e9 for i in (2, 3)]
        qs = [float(v.strip()) for v in cells[4].split('/')]
        values[cells[1]] = mesh_values(fs, qs)
        used[cells[1]] = line
    if len(values) != 3:
        raise ValueError('three mesh rows required')
    rounded = {k: {'halfwidth_MHz': [f'{x:.1f}' for x in v['halfwidth_MHz']],
                   'delta_omega_over_mean_alpha': f"{v['delta_omega_over_mean_alpha']:.0f}",
                   'overlap_percent': [f'{100*x:.1f}%' for x in v['overlap_per_mode']]} for k, v in values.items()}
    matches = [k for k, v in rounded.items() if v['halfwidth_MHz'] == ['15.4', '15.5']]
    return result('A4', '15.4 and 15.5 MHz; Delta omega/alpha ≈15; overlap at most 6.7%',
                  {'meshes': values, 'mesh_matching_both_widths': matches}, rounded,
                  'same' if matches and all(max(v['overlap_per_mode']) <= .067 for v in values.values()) else 'differs',
                  [path], used, 'Halfwidth=f/(2Q); alpha=2pi*halfwidth; Delta omega=2pi*|f2-f1|; separation divided by mean alpha; overlap alpha_i/hypot(alpha_i,Delta omega). Precision is limited by the rounded f and Q stored in the mesh table.')
