"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import importlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

KS = (1.0, 1.5, 2.0, 3.0, 6.6)
U_LIST = (0.008,) + tuple(round(0.010+0.001*i, 3) for i in range(11)) + (0.022, 0.024, 0.026, 0.028, 0.030, 0.032)
S_LINE = 2.18520
U_MID = 0.016
WINDOW_S = (24e-9, 48e-9)
F_PAIR = 9.4e9
PAIR_HALF_WIDTH = 50e6


def load_ringdown(product_root):
    """Product rfx.ringdown without executing rfx/__init__ (which imports jax).

    ringdown imports rfx.harminv at module level; both files are numpy/scipy only. A namespace stub for the
    package lets the two product files load from the exported tree byte for byte.
    """
    if 'rfx' not in sys.modules:
        pkg = types.ModuleType('rfx'); pkg.__path__ = [str(Path(product_root)/'rfx')]; sys.modules['rfx'] = pkg
    try:
        import jax  # noqa: F401
    except ImportError:
        # ringdown registers RingdownForwardResult as a pytree at import (last line of the module). identify()
        # and its helpers (_pencil, decimation, _fit_residues, harminv) are numpy/scipy only. Without jax in the
        # openEMS image a stub exposing only that registration call (no-op) lets the product file load unchanged.
        jx = types.ModuleType('jax'); tu = types.ModuleType('jax.tree_util')
        tu.register_pytree_node_class = lambda c: c; jx.tree_util = tu; jx.__r29_stub__ = True
        sys.modules['jax'] = jx; sys.modules['jax.tree_util'] = tu
    return importlib.import_module('rfx.ringdown')


def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, complex): return dict(re=v.real, im=v.imag)
    if isinstance(v, float) and not math.isfinite(v): return None
    return v


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(v), indent=2, allow_nan=False, ensure_ascii=False)+'\n')


def poles(identify, Y, dt, fallback=False):
    """r28_tp2_measure.poles with the probe matrix Y (n, 3) and its own sample interval dt."""
    lo = math.ceil(WINDOW_S[0]/dt); hi = min(len(Y), math.ceil(WINDOW_S[1]/dt))
    model = identify(Y, dt, lo, hi, freq_max=12e9)
    p = np.asarray(model.s); idx = np.where(abs(p.imag/(2*np.pi)-F_PAIR) <= PAIR_HALF_WIDTH)[0]; idx = idx[np.argsort(p[idx].imag)]
    every = idx.copy(); strict = bool(len(idx) == 2 and np.all(p[idx].real < 0))
    if not strict and fallback:
        # Round 28 requires exactly two passive poles in the window. When the pencil also returns other poles there,
        # the pair is taken as the two least-damped passive poles; every pole in the window stays reported.
        passive = idx[p[idx].real < 0]
        idx = passive[np.argsort(-p[passive].real)][:2]; idx = idx[np.argsort(p[idx].imag)]
    info = dict(window_steps=[lo, hi], window_s=[lo*dt, hi*dt], sample_dt_s=dt, channels='three field probes Ez(18,17,5) Ez(12,11.5,5) Hy(22,3,8) mm',
                all_identified_poles=p, all_time_channel_amplitudes=model.c, rank=model.rank,
                poles_within_50MHz=[dict(p=p[i], frequency_hz=p[i].imag/(2*np.pi), alpha_per_s=-p[i].real,
                                         time_channel_amplitudes=model.c[i], S21_residue=None) for i in idx],
                every_pole_within_50MHz=[dict(p=p[i], frequency_hz=p[i].imag/(2*np.pi), alpha_per_s=-p[i].real, selected_as_pair=bool(i in idx)) for i in every],
                strict_round28_rule_exactly_two=strict, pair_selection='exact-two-passive-pole rule' if strict else
                ('two least-damped passive poles within +-50 MHz (fallback; exact-two-passive-pole rule not met)' if fallback else 'none'))
    if len(idx) != 2 or np.any(p[idx].real >= 0):
        return None, info, None
    p = p[idx]; alpha = -p.real; abar = float(np.mean(alpha)); wc = float(np.mean(p.imag)); delta = float(np.diff(p.imag)[0]/2)
    md = dict(centre_hz=wc/(2*np.pi), omega_c_per_s=wc, alpha_mean_per_s=abar, delta_per_s=delta, delta_over_alpha=delta/abar,
              tau_s=1/abar, max_tau_s=float(max(1/alpha)), HWHM_hz=abar/(2*np.pi), alpha_minus_per_s=alpha[0], alpha_plus_per_s=alpha[1],
              omega_minus_per_s=p[0].imag, omega_plus_per_s=p[1].imag)
    return p, info, md


def fit(s21_of_f, p, fc, hwhm):
    """r28_tp2_measure.fit with the S21 evaluator passed in (host float64 DFT of the full record)."""
    f = fc+np.linspace(-6, 6, 1201)*hwhm; w = 2*np.pi*f; wc = float(np.mean(p.imag)); z = s21_of_f(f)
    basis = np.column_stack([1/(1j*w-p[0]), 1/(1j*w-p[1]), np.ones(len(w)), w-wc]); norm = np.linalg.norm(basis, axis=0)
    coef = np.linalg.lstsq(basis/norm, z, rcond=None)[0]/norm; pred = basis@coef; r = coef[:2]; alpha = -p.real; abar = np.mean(alpha)
    phase = float(abs(np.angle(r[1]/r[0], deg=True))); ratio = float(abs(r[1])/abs(r[0])); err = float(np.max(abs(z-pred))/np.max(abs(z)))
    cond = dict(opposite_residue_phase_deg=phase, residue_phase_in_150_180=bool(150 <= phase <= 180),
                alpha_relative_difference=float(abs(np.diff(alpha)[0])/abar), alpha_difference_le_0p1=bool(abs(np.diff(alpha)[0])/abar <= .1),
                residue_magnitude_ratio=ratio, residue_ratio_in_0p8_1p25=bool(.8 <= ratio <= 1.25),
                reconstruction_max_relative_error=err, reconstruction_le_0p05=bool(err <= .05))
    return (dict(residues=r, background_b0=coef[2], background_b1=coef[3], fit_window_hz=[f[0], f[-1]], fit_bins=len(f), conditions=cond),
            dict(frequency_hz=f, S21=z, fitted_S21=pred, poles=p, residues=r, background=coef[2:]))


def bins(fc, hwhm):
    return np.array([fc, fc+hwhm, fc-hwhm], float)


def objective(z):
    power = np.abs(z)**2
    return float(-np.sum(np.log(power))), power
