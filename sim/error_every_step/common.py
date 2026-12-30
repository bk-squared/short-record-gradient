import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import DEFAULTS


def arguments(description, choices=None):
    parser = argparse.ArgumentParser(description=description)
    if choices:
        parser.add_argument('case', choices=choices)
    parser.add_argument('--runs', type=Path, default=Path(DEFAULTS['g1-other-modes-input-1']))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    (args.out / 'curves').mkdir(parents=True, exist_ok=True)
    return args


def added_cavity(runs, q):
    steps = {'1000': 499104, '3000': 1128257}[q]
    with np.load(runs / 'e4' / f'q{q}' / 'e4_record.npz') as d:
        dt, z0 = float(d['dt']), float(d['port_z0_ohm'])
        cols = np.column_stack([d['primal_series__theta_1'][:, :2], d['tangent_series__theta_1'][:, :2]]).astype(float)
        if float(d['q_d']) != int(q) or len(cols) != int(d['n_R']):
            raise ValueError(f'Expected a complete record for dielectric Q {q}')
    if not np.isclose(dt, 9.532874347654823e-13, rtol=1e-12, atol=0) or len(cols) < steps:
        raise ValueError(f'Expected at least {steps} steps at the cavity time step')
    return dt, z0, cols[:steps]


def running(columns, f, dt, times=None):
    out, last = [], np.zeros(columns.shape[1], complex)
    for lo in range(0, len(columns), 262144):
        block = columns[lo:lo + 262144]
        t = dt * np.arange(lo, lo + len(block)) if times is None else times[lo:lo + len(block)]
        phase = np.exp(-2j * np.pi * f * t)
        c = np.cumsum(block * (phase if phase.ndim == 2 else phase[:, None]), axis=0) * dt + last
        out.append(c); last = c[-1]
    return np.concatenate(out)

def reflection(c, f, dt, z=50., half=True):
    p = np.exp(1j * np.pi * f * dt) if half else 1.
    v, i = c[..., 0], c[..., 1] * p
    s = (v - z * i) / (v + z * i)
    if c.shape[-1] == 2:
        return s
    dv, di = c[..., 2], c[..., 3] * p
    return s, ((dv - z * di) - s * (dv + z * di)) / (v + z * i)

def judge(out, name, mode, error, T, alpha, f, floor, stored, tolerance, last=8.):
    x = T * alpha
    ratio = error / ((1 + x) * np.exp(-x))
    keep = (x >= 1) & (x <= last) & (error >= 10 * floor)
    q = np.pi * f / alpha
    lo, hi = np.flatnonzero(keep)[[ratio[keep].argmin(), ratio[keep].argmax()]]
    checks = [(m, float(np.interp(t, T, ratio)), r) for m, t, r in stored]
    worst = max((abs(a - b) for _, a, b in checks), default=None)
    row = dict(case=name, mode=mode, frequency_ghz=f / 1e9, Q=q, times=int(keep.sum()), x_last=float(x[keep].max()), floor=floor,
               ratio_min=float(ratio[lo]), x_at_min=float(x[lo]), ratio_max=float(ratio[hi]), x_at_max=float(x[hi]),
               outside=float(np.mean((ratio[keep] < .98) | (ratio[keep] > 1.04))), controls=len(checks), control_worst=worst,
               control_ok=None if worst is None else bool(worst <= tolerance))
    pick = np.flatnonzero(keep)[::max(1, keep.sum() // 1500)]
    above = np.flatnonzero(keep & (error > .01))
    pick = np.union1d(pick, np.r_[lo, hi, above[-1:]])
    with open(out / 'curves' / f'curve_{name}_{mode}.csv', 'w', newline='') as s:
        w = csv.writer(s); w.writerow(['alpha_T', 'error', 'ratio']); w.writerows(zip(x[pick], error[pick], ratio[pick]))
    (out / f'row_{name}_{mode}.json').write_text(json.dumps(row))
    print(json.dumps(row), flush=True)
    return ratio, keep
