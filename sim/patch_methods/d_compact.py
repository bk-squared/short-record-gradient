"""Compare forward AD, central differences and the discrete adjoint on the patch."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sim = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(sim), str(sim / 'n2_residue_term'), str(sim / 'patch_notch_rfx')]
import n2_analyse as n2


def running(columns, f, dt, times=None):
    out, last = [], np.zeros(columns.shape[1], complex)
    for lo in range(0, len(columns), 262144):
        block = columns[lo:lo + 262144]
        t = dt * np.arange(lo, lo + len(block)) if times is None else times[lo:lo + len(block)]
        phase = np.exp(-2j * np.pi * f * t)
        c = np.cumsum(block * (phase if phase.ndim == 2 else phase[:, None]), axis=0) * dt + last
        out.append(c)
        last = c[-1]
    return np.concatenate(out)


def reflection(c, f, dt, z=50., half=True):
    p = np.exp(1j * np.pi * f * dt) if half else 1.
    v, i = c[..., 0], c[..., 1] * p
    s = (v - z * i) / (v + z * i)
    if c.shape[-1] == 2:
        return s
    dv, di = c[..., 2], c[..., 3] * p
    return s, ((dv - z * di) - s * (dv + z * di)) / (v + z * i)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--record', type=Path, required=True)
parser.add_argument('--reverse', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--patch', type=Path, default=Path('software/rfx-patch'))
args = parser.parse_args()
os.environ['N2_ACQUISITION'] = str(args.patch.resolve())
folder = args.record
meta = json.loads((folder / 'analysis.json').read_text())['meta']
h, f, a = meta['h'], meta['frequency_hz'], meta['alpha0_per_s']
S = {}
for k in ('reference', 'plus', 'minus'):
    t, v, _, i, d = n2.port_data(folder, k, meta)
    dt = float(t[1] - t[0])
    y = np.stack([v, i, d[:, 0], d[:, 1]], axis=1).astype(float)
    s, g = reflection(running(y, f, dt), f, dt, 50.)
    with np.load(folder / f'{k}.npz') as z:
        print(k, 'f', f, z['freqs_hz'], 'S end', s[-1], 'stored', z['S'],
              'g end', g[-1], 'stored', z['g'], flush=True)
    S[k] = s, g

ad = S['reference'][1]
fd = (S['plus'][0] - S['minus'][0]) / (2 * h)


def errors(n):
    return dict(error_AD=abs(ad[n - 1] - ad[-1]) / abs(ad[-1]),
                error_FD=abs(fd[n - 1] - fd[-1]) / abs(fd[-1]),
                AD_FD=abs(ad[n - 1] - fd[n - 1]) / abs(ad[n - 1]))


rows = []
for u in (1, 1.5, 2, 3, 4, 6.64):
    n = int(round(u / a / dt))
    rows.append(dict(alpha_T=u, steps=n, **errors(n)))
    print(rows[-1], flush=True)
print('converged AD-FD', abs(ad[-1] - fd[-1]) / abs(ad[-1]), 'record alpha T', len(ad) * dt * a, 'h', h)
with args.reverse.open(newline='') as stream:
    rev = list(csv.DictReader(stream))
for r in rev:
    fw = complex(float(r['forward_re']), float(r['forward_im']))
    rv = complex(float(r['reverse_re']), float(r['reverse_im']))
    row = next(x for x in rows if x['alpha_T'] == float(r['T_over_tau']))
    for m in range(-2, 3):
        n = row['steps'] + m
        control = abs(ad[n - 1] - fw) / abs(fw)
        reverse_forward = abs(rv - fw) / abs(fw)
        fd_reverse = abs(fd[n - 1] - rv) / abs(rv)
        reverse_error = abs(rv - ad[-1]) / abs(ad[-1])
        print('step', n, 'ours-forward', control, 'reverse-forward', reverse_forward,
              'FD-reverse', fd_reverse, 'reverse error', reverse_error, flush=True)
        if n == int(r['n_steps']):
            row['same_steps'] = dict(steps=n, **errors(n), error_reverse=reverse_error,
                                     reverse_forward=reverse_forward, FD_reverse=fd_reverse,
                                     forward_control=control)
    if 'same_steps' not in row:
        raise ValueError(f"No matching step count at {row['alpha_T']} decay times")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(rows, indent=1, allow_nan=False) + '\n')
