"""Round 21b: add |S11| at TM110 versus record length to the energy-stop curve (same record, same cuts, same DFT as r21_energy_stop.py).
Read-only on the frozen reference.npz; check: the gradient column must reproduce round21_results/energy_stop/gradient_curve.csv exactly."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv, json, math, sys
from pathlib import Path
import numpy as np
import s11_analyse as spectra

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/energy-stop"))
    parser.add_argument("--out", type=Path, default=Path("runs/energy-stop"))
    args = parser.parse_args()
    run = h = args.source
    out = args.out
    z = np.load(run / 'reference.npz'); y, dy, dt = z['y'], z['dy'], float(z['dt'])
    mode = json.load(open(h / 'reference_gate.json'))['mode']; f0, alpha = mode['f_hz'], mode['alpha_per_s']; tau = 1 / alpha
    n = len(y)
    old = list(csv.DictReader(open(h / 'gradient_curve.csv')))
    cuts = sorted(int(round(float(r['T_s']) / dt)) for r in old)
    spec = spectra.dft(y[:, :2], dy[:, :2], dt, np.array([f0]), set(cuts))
    vals = {k: spectra.wire(*v, np.array([f0]), dt) for k, v in spec.items()}
    sr, gr = (v[0] for v in vals[n])
    rows, worst = [], 0.0
    for r, cut in zip(sorted(old, key=lambda r: float(r['T_s'])), cuts):
        s, g = (v[0] for v in vals[cut]); ge = float(abs(g - gr) / abs(gr))
        worst = max(worst, abs(ge - float(r['gradient_relative_error'])))
        rows.append(dict(T_s=cut * dt, T_over_tau=cut * dt / tau, S11_magnitude_error_db=float(abs(20 * np.log10(abs(s) / abs(sr)))),
                         S11_relative_error=float(abs(s - sr) / abs(sr)), gradient_relative_error=ge,
                         estimate=(1 + alpha * cut * dt) * np.exp(-alpha * cut * dt)))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 's11_gradient_curve.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(source=str(run / 'reference.npz'), max_abs_diff_gradient_vs_round21=worst, n_cuts=len(rows), f0_hz=f0, tau_s=tau),
              open(out / 'check.json', 'w'), indent=1)
    print('max diff vs stored gradient curve', worst)

if __name__ == "__main__":
    main()
