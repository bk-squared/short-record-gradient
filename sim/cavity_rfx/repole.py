"""Identify TM110, TM210 and TM120 from the two wire-port signals in three windows."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import DEFAULTS


def poles_near(y, dt, f0, t0, t1, width, stride):
    w = np.hanning(width + 2)[1:-1]; w /= w.sum()
    starts = np.arange(int(t0 / dt), int(t1 / dt) - width, stride)
    n = np.arange(starts[0], starts[-1] + width)
    ph = np.exp(-2j * np.pi * f0 * dt * n)
    z = np.empty((len(starts), y.shape[1]), complex)
    for c in range(y.shape[1]):
        x = y[n, c] * ph
        for i, s in enumerate(starts - starts[0]):
            z[i, c] = w @ x[s:s + width]
    m = len(z); L = m // 3
    H = np.concatenate([np.lib.stride_tricks.sliding_window_view(z[:, c] / abs(z[:, c]).max(), L + 1) for c in range(z.shape[1])])
    u, s, vh = np.linalg.svd(H, full_matrices=False); r = int((s > 1e-7 * s[0]).sum()); V = vh[:r].T
    lam = np.linalg.eigvals(np.linalg.lstsq(V[:-1], V[1:], rcond=None)[0])
    return np.log(lam) / (stride * dt) + 2j * np.pi * f0, r


def identify(cols, dt):
    N = len(cols)
    found = {}
    for name, target, near in (('TM110', 6.08e9, 6.08e9), ('TM210', 9.6e9, 9.47e9), ('TM120', 9.6e9, 9.72e9)):
        pick = []
        for t0, t1 in ((2e-9, 150e-9), (6e-9, 220e-9), (10e-9, 120e-9)):
            p, r = poles_near(cols[:, :2], dt, target, t0, min(t1, .9 * N * dt), 2000, 500)
            p = p[(-p.real > 1e5) & (-p.real < 3e8)]
            pick.append(p[abs(p.imag / 2 / np.pi - near).argmin()])
        found[name] = pick
        a = np.array([-v.real for v in pick])
        spread = float(abs(a / a[0] - 1).max())
        if not spread <= .0025:
            raise ValueError(f'{name} decay rate varies by {spread:.6%} across windows (limit 0.25%)')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=Path(DEFAULTS['g1-other-modes-input-1']) / DEFAULTS['g1-other-modes-record-3'])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or args.source / 'e4_poles.json'
    result = {}
    for q in (1000, 3000):
        with np.load(args.source / f'q{q}' / 'e4_record.npz') as record:
            cols = record['primal_series__theta_1'][:, :2].astype(float)
            if float(record['q_d']) != q or len(cols) != int(record['n_R']):
                raise ValueError(f'Expected a complete record for dielectric Q {q}')
            found = identify(cols, float(record['dt']))
        result[str(q)] = [[float(v[0].real), float(v[0].imag)] for v in found.values()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
