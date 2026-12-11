"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parents[2]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[2]))

DECLARATION = ('')
APPLICABLE_EG = 1.0e-4
SOURCE_OFF_TOL = 1.0e-6
RHO_LO, RHO_HI, RG_A_FRAC = 0.5, 10.0, 0.8
RG_B_EG, RG_B_BAR, RG_B_FRAC = 1.0e-3, 1.0e-2, 0.8
K_PAD = 8


def windows(n):
    """The three identification windows of a record of ``n`` samples."""
    import e1_completion as ec
    idx = ec.truncation_indices(n)
    return {"half": (idx["n_start"], idx["n_stop"]),
            "q1": (int(round(0.25 * n)), int(n)),
            "split": (idx["n_start"], idx["n_split"])}


def _model_facts(model, n_real, k_max, k_static):
    pen = getattr(model, "pencil", None)
    lam = np.abs(np.exp(np.asarray(model.s) * model.dt))
    return {"D": int(model.D), "factors": list(model.factors), "n_window": int(model.n_window),
            "n_decimated": int(model.n_decimated),
            "rank": int(pen.rank) if pen is not None else None,
            "n_real": int(n_real), "k_max": int(k_max), "k_static_bound": int(k_static),
            "kept_growing": int(np.sum(lam > 1.0)),
            "max_abs_lambda_kept": float(lam.max()) if lam.size else None}


def gradients_on_windows(y, tangents, dt, freqs, z0, n):
    """S11 and dS11/dtheta (one jvp per tangent) of E3''s map on the record ``y[:n]``
    for each of the three windows. Call inside ``e4_method.cached_host_identification``
    (and, for E4, ``e4_method.decimation_fmax``). Returns ``{window: {...}}``."""
    import e3_completion_jax as e3
    import e4_method as em

    yn = np.ascontiguousarray(np.asarray(y)[:n])
    vn = [np.ascontiguousarray(np.asarray(v)[:n]) for v in tangents]
    out = {}
    for name, (n0, n1) in windows(n).items():
        t0 = time.time()
        rec = {"window": [int(n0), int(n1)]}
        try:
            n_real, model = em.host_model(yn[n0:n1], dt)
            k_static = e3.static_k_max(n1 - n0, yn.shape[1], dt)
            k_max = n_real + K_PAD
            s11, grads, _C = em.e3prime_s11_jvp(yn, vn, dt, freqs, z0, n0, n1, k_max)
            rec.update(ok=True, s11=s11, grads=grads,
                       model=_model_facts(model, n_real, k_max, k_static))
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
            rec.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        rec["wall_s"] = time.time() - t0
        out[name] = rec
    return out


def _cmax(a, b):
    return float(np.max(np.abs(np.asarray(a, np.complex128) - np.asarray(b, np.complex128))))


def row_metrics(win, p_index, g_ref, src_ratio_q1):
    """Simulation input or post-processing routine."""
    G = float(np.max(np.abs(g_ref)))
    h, q, sp = win["half"], win["q1"], win["split"]
    row = {"max_abs_g_ref": G, "source_ratio_q1_to_T": float(src_ratio_q1),
           "source_rule_ok": bool(src_ratio_q1 <= SOURCE_OFF_TOL)}
    if not h.get("ok"):
        row.update(e_g=None, WE_g=None, rho_g=None, W2_g=None, determined=False, applicable=None,
                   note=f"[T/2, T] identification failed: {h.get('error')}")
        return row
    gh = h["grads"][p_index]
    row["e_g"] = _cmax(gh, g_ref) / G
    row["applicable"] = bool(row["e_g"] > APPLICABLE_EG)
    row["finite_half"] = bool(np.all(np.isfinite(gh)))
    notes = []
    if q.get("ok"):
        gq = q["grads"][p_index]
        we = _cmax(gh, gq) / G
        row["e_g_q1_window_info"] = _cmax(gq, g_ref) / G
        row["finite_q1"] = bool(np.all(np.isfinite(gq)))
    else:
        we = None
        row["finite_q1"] = False
        notes.append(f"[T/4, T] identification failed: {q.get('error')}")
    det = bool(row["source_rule_ok"] and we is not None and row["finite_half"] and row["finite_q1"]
               and math.isfinite(we))
    if not row["source_rule_ok"]:
        notes.append(f"a source reaches {src_ratio_q1:.3e} of its peak in [T/4, T) "
                     f"(> {SOURCE_OFF_TOL:g}): WE_g not formed")
        row["WE_g_if_read_anyway"] = we
    row["WE_g"] = we if det else None
    row["determined"] = det
    row["rho_g"] = (we / row["e_g"]) if (det and row["e_g"] > 0) else None
    if sp.get("ok"):
        row["W2_g"] = _cmax(gh, sp["grads"][p_index]) / G
        row["rho_W2_info"] = row["W2_g"] / row["e_g"] if row["e_g"] > 0 else None
    else:
        row["W2_g"] = None
        notes.append(f"[T/2, 0.9 T] identification failed: {sp.get('error')}")
    row["windows"] = {k: {"window": v["window"], "ok": v.get("ok"), "wall_s": v["wall_s"],
                          **({"model": v["model"]} if v.get("ok") else {"error": v.get("error")})}
                      for k, v in win.items()}
    row["note"] = "; ".join(notes)
    return row


def fmt(v, spec=".3e"):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return format(v, spec)


def to_json(obj):
    import json

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, complex):
            return [o.real, o.imag]
        raise TypeError(type(o))
    return json.dumps(obj, indent=1, default=conv)
