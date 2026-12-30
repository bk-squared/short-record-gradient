"""Measure the shift of the single-pole optimum with three- and five-point fits."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / 'single_pole'), str(SIM)]
from n10_stage2 import quadratic

LABEL = (1, 1.5, 2, 3, 4.6, 6.6, 6.64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', choices=('0p5', '0p25', '0p167'))
    parser.add_argument('--out', type=Path, default=Path('runs/one_pole_dense'))
    parser.add_argument('--controls', type=Path, default=Path('data/supplementary/single_pole_meshes'))
    args = parser.parse_args()
    mesh, root = args.mesh, args.out
    controls = args.controls / mesh
    with (controls / 'readout.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    with (controls / 'fit.csv').open(newline='') as stream:
        fit = {r['T']: r for r in csv.DictReader(stream)}
    rows = sorted((r for r in rows if r['label'].startswith('s2_') and r['window_check'] == 'True'), key=lambda r: float(r['x']))
    d = [np.load(root / f'{mesh}_{r["label"]}.npz') for r in rows]
    for r, z in zip(rows, d):
        assert abs(float(r['delta_epsilon']) - float(z['delta_epsilon'])) < 1e-9 and np.array_equal(z['steps'], d[0]['steps'])
    x = np.array([float(r['x']) for r in rows])
    steps = d[0]['steps']
    dt, peak, tau = (float(d[0][k]) for k in ('dt', 'peak', 'tau'))
    J = np.array([(abs(z['s21']) ** 2) @ [.5, 1, .5] for z in d])
    T = (steps * dt - peak) / tau

    def vertex(j, n):
        q = quadratic([dict(label=r['label'], x=a, J_t=b) for r, a, b in zip(rows, x, j)], 't', n)
        return q['vertex'] if q['valid'] else np.nan

    full = {n: vertex(J[:, -1], n) for n in (3, 5)}
    grid = np.linspace(x[0], x[-1], 8001)
    V = np.vander(grid, len(x)) @ np.linalg.inv(np.vander(x, len(x)))

    def top(j):
        v = V @ j
        k = int(np.clip(v.argmax(), 1, len(v) - 2))
        a, b, c = v[k-1:k+2]
        return grid[k] + (grid[1] - grid[0]) * .5 * (a - c) / (a - 2 * b + c)

    ftop = top(J[:, -1])
    worst_j = worst_d = 0.
    for t in LABEL:
        i = int(np.searchsorted(steps, round((peak + t * tau) / dt)))
        worst_j = max(worst_j, *(abs(J[k, i] / float(r[f'J_{t:g}tau']) - 1) for k, r in enumerate(rows)))
        worst_d = max(worst_d, *(abs(vertex(J[:, i], n) - full[n] - float(fit[f'{t:g}tau'][f'd_{n}'])) for n in (3, 5)))
    at = np.flatnonzero((T >= 1 - 1e-9) & (T <= 6.6 + 1e-9))
    s3, s5, si = (np.array(v) for v in zip(*[(vertex(J[:, i], 3) - full[3], vertex(J[:, i], 5) - full[5], top(J[:, i]) - ftop)
                                            for i in at]))
    t = T[at]

    def big(s, lo=1.):
        m = np.where(t >= lo - 1e-9, abs(s), 0.)
        k = int(np.nanargmax(m))
        return [float(s[k]), float(t[k])]

    both = np.fmax(abs(s3), abs(s5))
    row = dict(mesh=mesh,
               designs=len(x),
               times=len(t),
               step_between_times_ps=float(np.median(np.diff(steps)) * dt * 1e12),
               control_J_relative=worst_j,
               control_shift=worst_d,
               control_ok=bool(worst_d <= 1e-3),
               failed_fits=int(np.isnan(s3).sum() + np.isnan(s5).sum()),
               largest_3=big(s3),
               largest_5=big(s5),
               largest_interpolated=big(si),
               largest_3_from_1p5=big(s3, 1.5),
               largest_5_from_1p5=big(s5, 1.5),
               share_above_0p016=float(np.mean(both > .016)),
               last_above_0p016=float(t[both > .016].max()) if (both > .016).any() else None,
               last_above_0p01=float(t[both > .01].max()) if (both > .01).any() else None)
    (root / f'judge_{mesh}.json').write_text(json.dumps(row, indent=1))
    print(json.dumps(row), flush=True)
    with open(root / f'curve_{mesh}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['alpha_T', 'shift_3', 'shift_5', 'shift_interpolated'])
        w.writerows(zip(t, s3, s5, si))


if __name__ == '__main__':
    main()
