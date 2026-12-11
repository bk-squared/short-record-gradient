"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import numpy as np


def _terms(omega, s, r):
    omega = np.asarray(omega, dtype=np.float64)
    s = np.asarray(s, dtype=np.complex128)
    r = np.asarray(r, dtype=np.complex128)
    if s.ndim != 1 or r.shape != s.shape or not s.size:
        raise ValueError("s and r must be nonempty, matching one-dimensional arrays")
    if not all(np.all(np.isfinite(x)) for x in (omega, s, r)):
        raise ValueError("inputs must be finite")
    return 1j * omega[..., None] - s, s, r


def _relative(tail, reference):
    denominator = np.abs(reference)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, np.abs(tail) / denominator, np.nan)


def _time(T):
    T = np.asarray(T, dtype=np.float64)
    if np.any(~np.isfinite(T)) or np.any(T < 0):
        raise ValueError("T must be finite and nonnegative")
    return T[..., None]


def pred_v(omega, T, s, r, *, v_inf=None):
    """|sum V_k exp((s_k-j omega)T)| / |V_inf|.

    omega and T follow NumPy broadcasting (use T[:, None] for a time/bin grid).
    """
    z, s, r = _terms(omega, s, r)
    v = r / z
    tail = np.sum(v * np.exp(-z * _time(T)), axis=-1)
    return _relative(tail, np.sum(v, axis=-1) if v_inf is None else v_inf)


def pred_g(omega, T, s, r, ds, dr, *, dv_inf=None):
    """|sum exp((s-j omega)T)(dV + V T ds)| / |dV_inf|."""
    z, s, r = _terms(omega, s, r)
    ds, dr = np.asarray(ds, np.complex128), np.asarray(dr, np.complex128)
    if ds.shape != s.shape or dr.shape != r.shape:
        raise ValueError("ds and dr must match the mode arrays")
    if not np.all(np.isfinite(ds)) or not np.all(np.isfinite(dr)):
        raise ValueError("derivatives must be finite")
    v = r / z
    dv = dr / z + r * ds / z**2
    t = _time(T)
    tail = np.sum(np.exp(-z * t) * (dv + v * t * ds), axis=-1)
    return _relative(tail, np.sum(dv, axis=-1) if dv_inf is None else dv_inf)


def complex_tails(omega, T, s, c, ds, dc, *, time_origin=0.):
    """Simulation input or post-processing routine."""
    s=np.asarray(s,np.complex128);c=np.asarray(c,np.complex128)
    ds=np.asarray(ds,np.complex128);dc=np.asarray(dc,np.complex128)
    omega=np.asarray(omega,np.float64)
    z=1j*omega[:,None]-s[None,:]
    e=np.exp(s[None,:]*(T-time_origin)-1j*omega[:,None]*T)
    v=c[None,:,:]/z[:,:,None]
    dv=dc[None,:,:]/z[:,:,None]+c[None,:,:]*ds[None,:,None]/z[:,:,None]**2
    return (np.sum(e[:,:,None]*v,axis=1),
            np.sum(e[:,:,None]*(dv+v*(T-time_origin)*ds[None,:,None]),axis=1))
