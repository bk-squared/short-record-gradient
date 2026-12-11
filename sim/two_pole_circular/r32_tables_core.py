"""Verbatim copy of round29_results/r29_tables.py zc() and predict() (r29_tables runs its whole analysis at import, so the two
functions are copied, not imported). Only change: none."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import r32_common as cm


def zc(x): return complex(x['re'], x['im']) if isinstance(x, dict) else complex(x)


def predict(row, q, T):
    alpha = row['alpha_mean_per_s']; r = np.array([zc(x) for x in row['residues']]); b0 = zc(row['background_b0']); b1 = zc(row['background_b1'])
    wfc = 2*np.pi*q['fc_hz']; bins = 2*np.pi*cm.bins(q['fc_hz'], q['HWHM_q_hz'])
    def resp(x, w):
        wc = wfc+x[0]*2*alpha; d = x[1]*alpha; off = np.asarray(w)-wc
        den = alpha+1j*(off[..., None]-d*np.array([-1, 1]))
        return np.sum(r*(1-np.exp(-den*T))/den, axis=-1)+b0+b1*off
    obj = lambda x: float(-np.sum(np.log(np.abs(resp(x, bins))**2)))
    o = minimize(obj, [0., 1.4], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-12))
    o1 = minimize_scalar(lambda d: obj([0., d]), bounds=(.02, 5), method='bounded', options=dict(xatol=1e-9))
    return dict(delta_over_alpha_2d=float(o.x[1]), centre_linewidths_2d=float(o.x[0]), success=bool(o.success), delta_over_alpha_centre_fixed=float(o1.x))


