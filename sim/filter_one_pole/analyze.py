"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv, json
import numpy as np
from scipy.interpolate import CubicSpline
FT, HW = 6.091415157384745e9, 1.220626795775488e6
R = sorted(csv.DictReader(open('scan.csv')), key=lambda r: float(r['f110_hz']))
x = np.array([(float(r['f110_hz']) - FT) / HW for r in R])
dev = max(abs(float(r['J_dev']) / float(r['J_host_full']) - 1) for r in R)
xs = np.linspace(x[0], x[-1], 24001); out = dict(comparator_max_rel=dev, x_min=x.min(), x_max=x.max(), spacing=float(np.median(np.diff(x))))
for k in ('1.0', '1.5', '2.0', '3.0', '4.6', '6.6', '16.0'):
    J = np.array([float(r['J_T_' + k]) for r in R]); g = CubicSpline(x, J)(xs); j = int(np.argmax(g)); jr = int(np.argmax(J))
    out[k] = dict(x_star=float(xs[j]), bracketed=bool(0 < j < len(xs) - 1 and 0 < jr < len(J) - 1), peak=float(g[j]))
for k in list(out):
    if isinstance(out[k], dict): out[k]['shift_vs_6.6'] = out[k]['x_star'] - out['6.6']['x_star']; out[k]['shift_vs_16'] = out[k]['x_star'] - out['16.0']['x_star']
json.dump(out, open('optimum.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
for r, xx in zip(R, x): print(f"{xx:7.3f} Q={float(r['Q']):7.1f} " + ' '.join(f"{float(r['J_T_'+k]):.5f}" for k in ('1.0','2.0','6.6','16.0')))
