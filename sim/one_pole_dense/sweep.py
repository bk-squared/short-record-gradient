"""Accumulate S21 at three frequencies on the single-pole design grid."""
import argparse
import json
import os
import resource
import sys
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / 'single_pole'), str(SIM)]
from n10_scene import build, pulse_times
from n10_prelim import forward, port_signals
from n10_stage1 import design_theta, objective_bins
from _paths import source_checkout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', choices=('0p5', '0p25', '0p167'))
    parser.add_argument('--out', type=Path, default=Path('runs/one_pole_dense'))
    parser.add_argument('labels', nargs='*', help='optional subset of the nine design labels')
    parser.add_argument('--placement', type=Path)
    parser.add_argument('--arms', type=Path, default=SIM / 'single_pole/inputs/arms.json')
    os.environ.setdefault('REPRO_RFX_CHECKOUT', 'software/rfx-design')
    sys.path.insert(0, str(source_checkout()))
    args = parser.parse_args()
    mesh, labels, out = args.mesh, args.labels, args.out
    out.mkdir(parents=True, exist_ok=True)
    placement = args.placement or Path(f'runs/single/{mesh}/initial/placement_{mesh}.json')
    plan = json.loads(placement.read_text())
    theta_b = json.loads(args.arms.read_text())['B']['theta']
    scene = build(mesh)
    dt = scene[1]['dt_s']
    peak = pulse_times()[0]
    bins = objective_bins(plan['target_hz'], plan['half_width_hz'])
    stride = {'0p5': 16, '0p25': 32, '0p167': 48}[mesh]
    for row in plan['designs']:
        target = out / f'{mesh}_{row["label"]}.npz'
        if (labels and row['label'] not in labels) or target.exists():
            continue
        r = forward(scene, design_theta(theta_b, row['delta_epsilon']), 16 * plan['tau_s'], bins)
        y = port_signals(r['raw'], scene)
        n = len(y)
        keep = np.unique(np.concatenate([np.arange(stride, n, stride), [n],
                                         [round((peak + t * plan['tau_s']) / dt)
                                          for t in (1, 1.5, 2, 3, 4.6, 6.6, 6.64)]]))
        s = np.empty((len(keep), 3), complex)
        for k, f in enumerate(bins):
            acc, last = np.empty((len(keep), 4), complex), np.zeros(4, complex)
            for lo in range(0, n, 262144):
                hi = min(n, lo + 262144)
                c = np.cumsum(y[lo:hi] * np.exp(-2j * np.pi * f * dt * np.arange(lo, hi))[:, None], axis=0) * dt + last
                last = c[-1].copy()
                i = (keep > lo) & (keep <= hi)
                acc[i] = c[keep[i] - lo - 1]
            h = 50 * np.exp(1j * np.pi * f * dt)
            s[:, k] = (acc[:, 2] - acc[:, 3] * h) / (acc[:, 0] + acc[:, 1] * h)
        np.savez(target.with_suffix('.tmp.npz'), steps=keep, s21=s, dt=dt, peak=peak, tau=plan['tau_s'],
                 delta_epsilon=row['delta_epsilon'], bins=bins)
        target.with_suffix('.tmp.npz').rename(target)
        print(mesh, row['label'], n, 'steps', round(r['solve_s'], 1),
              's, device peak', r['device_memory']['peak_bytes_in_use'],
              'host peak kB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


if __name__ == '__main__':
    main()
