"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e1_completion as ec  # noqa: E402

#: Relative data step of the central difference (see module docstring).
H_REL = 1.0e-4

H_DIVISOR = 4.0

#: E1's channel order (``e1_run.METHOD_CHANNELS``), restated from the same

FIELD_PROBE_NAMES = ("ez_sub_edge", "ex_above_centre", "ez_gnd_edge",
                     "ez_near_cpml", "hy_sub_centre")
METHOD_CHANNELS = ("V_port", "I") + FIELD_PROBE_NAMES


# ---------------------------------------------------------------------------
# E1's channels
# ---------------------------------------------------------------------------

def method_channels(ts, probe_names, live, d_par, mid, dz_mid, dual_x, dual_y):
    """The seven E1 channels from the raw probe columns ``ts (n, n_probes)``.

    The expressions are ``e1_run.py``'s (the block after "the port as the run
    realized it"), in the same order and with the same Python ``sum``, so on
    E1's own raw record this returns E1's ``method_series`` bit for bit (the
    unit test checks it on the committed record). Returns
    ``(method_series (n, 7), v_mid (n,))``.
    """
    ts = np.asarray(ts, dtype=np.float64)
    names = [str(n) for n in probe_names]
    col = {n: i for i, n in enumerate(names)}
    live = [tuple(int(v) for v in c) for c in live]
    mid = tuple(int(v) for v in mid)
    d_par = [float(v) for v in d_par]
    dz_mid, dual_x, dual_y = float(dz_mid), float(dual_x), float(dual_y)
    ez_cells = [ts[:, col[f"port_ez_cell{n}"]] for n in range(len(live))]
    v_port = -sum(e * dp for e, dp in zip(ez_cells, d_par))
    k_mid = live.index(mid)
    v_mid = -ez_cells[k_mid] * dz_mid
    i_port = ((ts[:, col["port_hy_m"]] - ts[:, col["port_hy_m_minus_x"]]) * dual_y
              - (ts[:, col["port_hx_m"]] - ts[:, col["port_hx_m_minus_y"]]) * dual_x)
    method_series = np.stack(
        [v_port, i_port] + [ts[:, col[n]] for n in FIELD_PROBE_NAMES], axis=1)
    return method_series, v_mid


# ---------------------------------------------------------------------------
# E1's completion map, and its directional derivative in data space
# ---------------------------------------------------------------------------

def completed_spectra(Y, dt, freqs, n_record, n_start, n_stop, plain_prefix):
    """E1's completed DFT of the record prefix ``Y[:n_record]``.

    Poles and residues from ``ec.identify`` on samples ``[n_start, n_stop)``
    (absolute indices of ``Y``), the tail from sample ``n_record`` on
    (``ec.tail_dft`` with ``n_last = n_record - 1``), added to
    ``plain_prefix`` = ``ec.plain_dft(Y[:n_record])``. Exactly the arithmetic
    of ``e1_analyse.analyse``: ``comp = plain[n_c] + tail``.
    Returns ``(spectra (nf, C), tail (nf, C), model)``.
    """
    model = ec.identify(Y, dt, n_start, n_stop)
    tail = ec.tail_dft(model.s, model.c, model.n_ref, int(n_record) - 1, dt, freqs)
    return plain_prefix + tail, tail, model


def model_signature(model):
    pen = model.pencil
    return {"rank": int(pen.rank), "n_kept": int(model.s.size),
            "n_growing_discarded": int(pen.n_growing_discarded),
            "n_invalid": int(pen.n_invalid), "factors": list(model.factors),
            "D": int(model.D), "L": int(pen.L), "M": int(pen.M)}


def compare_models(m_plus, m_minus):
    """Simulation input or post-processing routine."""
    a, b = model_signature(m_plus), model_signature(m_minus)
    keys = ("rank", "n_kept", "n_growing_discarded", "n_invalid", "factors")
    same = {k: a[k] == b[k] for k in keys}
    out = {"plus": a, "minus": b, "same": same,
           "consistent": bool(all(same.values())),
           "max_matched_displacement_hz": None, "matching_ambiguity": None}
    if a["n_kept"] == b["n_kept"] and a["n_kept"] > 0:
        from scipy.optimize import linear_sum_assignment
        sp, sm = np.asarray(m_plus.s), np.asarray(m_minus.s)
        cost = np.abs(sp[:, None] - sm[None, :])
        r, c = linear_sum_assignment(cost)
        disp = cost[r, c]
        if sp.size > 1:
            dd = np.abs(sp[:, None] - sp[None, :])
            np.fill_diagonal(dd, np.inf)
            nearest = dd.min(axis=1)[r]
            with np.errstate(divide="ignore", invalid="ignore"):
                amb = float(np.max(np.where(nearest > 0, disp / nearest, np.inf)))
        else:
            amb = 0.0
        out["max_matched_displacement_hz"] = float(disp.max() / (2.0 * np.pi))
        out["matching_ambiguity"] = amb
        if not np.isfinite(amb) or amb > 0.5:
            out["consistent"] = False
    return out


def choose_h(Y, V, n_start, n_stop, h_rel=H_REL):
    """``h = h_rel * min_c(max|Y_c| / max|V_c|)`` over the window ``[n_start, n_stop)``.

    Channels whose tangent is identically zero on the window are skipped.
    Returns ``(h, info)``; ``info`` has the realized ``max|h V_c| / max|Y_c|``
    per channel on the window.
    """
    Yw = np.abs(np.asarray(Y[n_start:n_stop]))
    Vw = np.abs(np.asarray(V[n_start:n_stop]))
    ymax, vmax = Yw.max(axis=0), Vw.max(axis=0)
    ok = (vmax > 0) & (ymax > 0)
    if not np.any(ok):
        raise ValueError("the tangent is identically zero on the window")
    h = float(h_rel * np.min(ymax[ok] / vmax[ok]))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(ymax > 0, h * vmax / ymax, np.nan)
    return h, {"h": h, "h_rel": float(h_rel),
               "realized_rel_perturbation_per_channel": [float(v) for v in rel],
               "zero_tangent_channels": [int(i) for i in np.where(~ok)[0]]}


def directional_derivative(Y, V, dt, freqs, n_record, n_start, n_stop,
                           plain_v_prefix, h, *, plain_y_prefix=None):
    """``[C(y + h v) - C(y - h v)] / 2h`` for E1's completion map ``C``.

    ``C`` is :func:`completed_spectra` with the given record prefix and window.
    ``plain_v_prefix`` = ``ec.plain_dft(V[:n_record])``. Only samples up to
    ``n_stop`` enter the identification, so only those are perturbed.
    Returns ``(dC (nf, C), info)``; ``info`` holds :func:`compare_models` and,
    when ``plain_y_prefix`` is given, the two perturbed completed spectra
    ``C(y +- h v)`` themselves (for the caller's diagnostic that differences
    S11 directly).
    """
    out, models = directional_derivative_multi(
        Y, V, dt, freqs, n_start, n_stop, h,
        [(n_record, plain_v_prefix, plain_y_prefix)])
    dC, extra = out[0]
    info = {"h": float(h), "models": models}
    info.update(extra)
    return dC, info


def directional_derivative_multi(Y, V, dt, freqs, n_start, n_stop, h, targets):
    """:func:`directional_derivative` for several record ends sharing one window.

    ``targets`` is a list of ``(n_record, plain_v_prefix, plain_y_prefix or
    None)``. The two identifications (of ``y + h v`` and ``y - h v`` on
    ``[n_start, n_stop)``) are made once; each target gets its own tail from
    its own last sample. Returns ``([(dC, extra), ...], compare_models(...))``.
    """
    n_stop = int(n_stop)
    Yw = np.asarray(Y[:n_stop], dtype=np.float64)
    Vw = np.asarray(V[:n_stop], dtype=np.float64)
    m_p = ec.identify(Yw + h * Vw, dt, n_start, n_stop)
    m_m = ec.identify(Yw - h * Vw, dt, n_start, n_stop)
    out = []
    for n_record, pv, py in targets:
        tail_p = ec.tail_dft(m_p.s, m_p.c, m_p.n_ref, int(n_record) - 1, dt, freqs)
        tail_m = ec.tail_dft(m_m.s, m_m.c, m_m.n_ref, int(n_record) - 1, dt, freqs)
        dC = pv + (tail_p - tail_m) / (2.0 * h)
        extra = {}
        if py is not None:
            extra["C_plus"] = py + h * pv + tail_p
            extra["C_minus"] = py - h * pv + tail_m
        out.append((dC, extra))
    return out, compare_models(m_p, m_m)


# ---------------------------------------------------------------------------
# S11 through rfx's own assembly, and its linearisation
# ---------------------------------------------------------------------------

def _assembly_setup(freqs, dt):
    from types import SimpleNamespace
    return SimpleNamespace(
        dt=float(dt), dft_planes=None, flux_monitors=None,
        wire_ports=[{"stand_in": True}], waveguide_meta=None,
        wp_meta=[(0, 0, 0, "ez", 0.0, 0.0, 0.0, True, "-x",
                  0.0, 0.0, 0.0, 0.0, (), ())],
        sp_freqs=np.asarray(freqs, dtype=np.float64), use_wire_ports=True,
        use_dft_planes=False, use_flux_monitors=False, use_lumped_rlc=False,
        use_ntff=False, use_waveguide_ports=False)


def s11_value_and_jvp(v_port_dft, i_dft, dv_port_dft, di_dft, *, z0, freqs, dt,
                      check_against_e1=True):
    """S11 and dS11 along ``(dV_port, dI)``, through rfx's own wire assembly.

    Inputs are the port DFTs as E1's analysis feeds them to
    ``e1_scene.rfx_wire_port_s11``: ``V_port`` and ``I`` with the half-step
    factor already applied. The stand-in setup is the one
    ``e1_scene.rfx_wire_port_s11`` builds (one excited wire port at ``z0``;
    ``_assemble_nu_result`` reads only ``meta[4]`` and ``meta[7]``); the only
    difference is that the inputs stay JAX values so ``jax.jvp`` can carry a
    tangent. JAX converts them to its default dtype (complex64 without x64),
    exactly as the E1 call does. With ``check_against_e1`` the primal is
    compared bit for bit with ``e1_scene.rfx_wire_port_s11`` and a mismatch
    raises. Returns ``(s11, ds11)`` as complex128 numpy arrays.
    """
    import jax
    import jax.numpy as jnp
    from rfx.nonuniform import _assemble_nu_result

    freqs = np.asarray(freqs, dtype=np.float64)
    nf = freqs.size
    meta = (0, 0, 0, "ez", float(z0), 0.0, 0.0, True, "-x",
            0.0, 0.0, 0.0, 0.0, (), ())
    setup = _assembly_setup(freqs, dt)
    setup.wp_meta = [meta]
    cdt = jnp.asarray(np.zeros(1, dtype=np.complex128)).dtype

    def f(vp, ii):
        zeros = jnp.zeros(nf)
        accs = (zeros, ii, zeros, vp)
        r = _assemble_nu_result(setup, {"fdtd": None, "wire_sparams": (accs,)}, None)
        return r["s_params"][0, 0, :]

    args = (jnp.asarray(np.asarray(v_port_dft), dtype=cdt),
            jnp.asarray(np.asarray(i_dft), dtype=cdt))
    tans = (jnp.asarray(np.asarray(dv_port_dft), dtype=cdt),
            jnp.asarray(np.asarray(di_dft), dtype=cdt))
    s, ds = jax.jvp(f, args, tans)
    s = np.asarray(s).astype(np.complex128)
    ds = np.asarray(ds).astype(np.complex128)
    if check_against_e1:
        import e1_scene
        s_e1 = e1_scene.rfx_wire_port_s11(v_port_dft, i_dft, z0=z0, freqs=freqs, dt=dt)
        if not np.array_equal(s, s_e1):
            raise RuntimeError(
                "the JVP wrapper's primal S11 is not E1's S11 bit for bit: max diff "
                f"{np.max(np.abs(s - s_e1)):.3e}; the S11 step would not be E1's")
    return s, ds


def s11_of_spectra(C, half, *, z0, freqs, dt):
    """E1's S11 from a (nf, 7) spectra array: ``rfx_wire_port_s11(C[:,0], C[:,1]*half)``."""
    import e1_scene
    return e1_scene.rfx_wire_port_s11(C[:, 0], C[:, 1] * half, z0=z0, freqs=freqs, dt=dt)


def s11_grad_of_spectra(C, dC, half, *, z0, freqs, dt):
    """``(S11, dS11)`` from spectra ``C`` and their derivative ``dC`` (nf, 7)."""
    return s11_value_and_jvp(C[:, 0], C[:, 1] * half, dC[:, 0], dC[:, 1] * half,
                             z0=z0, freqs=freqs, dt=dt)


# ---------------------------------------------------------------------------
# Per-bin readings of a gradient
# ---------------------------------------------------------------------------

def gradient_traces(s, g):
    """Per bin: d|S11|/dtheta in dB, d arg S11/dtheta in degrees (per unit theta).

    ``d(20 log10|S|) = (20/ln 10) Re(conj(S) dS) / |S|^2``;
    ``d arg S = Im(dS / S)`` (radians), reported in degrees.
    """
    s = np.asarray(s, dtype=np.complex128)
    g = np.asarray(g, dtype=np.complex128)
    ddb = (20.0 / np.log(10.0)) * np.real(np.conj(s) * g) / np.abs(s) ** 2
    darg = np.degrees(np.imag(g / s))
    return ddb, darg


def rel_max_error(g, g_ref):
    """Simulation input or post-processing routine."""
    g = np.asarray(g, dtype=np.complex128)
    g_ref = np.asarray(g_ref, dtype=np.complex128)
    return float(np.max(np.abs(g - g_ref)) / np.max(np.abs(g_ref)))
