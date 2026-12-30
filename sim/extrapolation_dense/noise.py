"""Identify the decay rate with white noise at each signal-to-noise ratio."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--record', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--shard', type=int, choices=range(4), required=True)
args = parser.parse_args()
import rfx.ringdown as rd

shard, count = args.shard, 4
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
B = args.record
plan = json.loads((B / 'plan.json').read_text())
dt = plan['dt']
ref = plan['identification']['selected']
with np.load(B / 'reference.npz') as z:
    y = np.asarray(z['y'], np.float64)
steps = sorted(plan['completed_steps'])
sigma0 = np.sqrt(np.mean(y[13789:27578] ** 2, axis=0))
cases = [(np.inf, 0)] + [(s, k) for s in (80, 60, 40, 30, 20) for k in range(5)]
rows = []
for snr, seed in cases[shard::count]:
    yy = y[:steps[-1], :5].copy()
    if np.isfinite(snr):
        yy += np.random.default_rng(seed).normal(size=y.shape)[:steps[-1], :5] * (sigma0 * 10 ** (-snr / 20))[:5]
    for ch in (2, 5):
        for n in steps:
            began = time.time()
            row = dict(snr=None if np.isinf(snr) else snr, seed=seed, channels=ch, steps=n, T_ns=n * dt * 1e9, alpha_T=n * dt * ref['decay_per_s'])
            try:
                m = rd.identify(yy[:n, :ch], dt, round(n * .5), n, freq_max=12e9, guard=.9, sv_rel=1e-6 if np.isinf(snr) else 10 ** (-snr / 20), unit_tol=1e-6)
                j = int(np.argmin(abs(m.s.imag / (2 * np.pi) - ref['f_hz'])))
                a = -m.s[j].real
                V = np.exp(np.outer(np.arange(m.n_decimated) * m.D * dt, m.s))
                row.update(df_halfwidths=float(abs(m.s[j].imag / (2 * np.pi) - ref['f_hz']) / (ref['decay_per_s'] / (2 * np.pi))), decay_error=float(abs(a / ref['decay_per_s'] - 1)), rank=int(m.rank), poles=len(m.s),
                           cond_hankel=float(m.singular_values[0] / m.singular_values[m.rank - 1]), cond_basis=float(np.linalg.cond(V / np.linalg.norm(V, axis=0))))
            except Exception as e:
                row['failure'] = f'{type(e).__name__}: {e}'
            row['wall_s'] = time.time() - began
            rows.append(row)
            print(json.dumps(row), flush=True)
(OUT / f'b_noise_{shard}.json').write_text(json.dumps(rows))
