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
    import csv
    path = HERE / "inputs/box_modes.csv"
    values, used = {}, {}
    with path.open() as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            key = row["mesh_mm"] + " mm"
            fs = [float(row[k])*1e9 for k in ("f120_GHz", "f210_GHz")]
            qs = [float(row[k]) for k in ("Q120", "Q210")]
            values[key] = mesh_values(fs, qs)
            used[key] = line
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
