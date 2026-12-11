"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import contextlib
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e1_completion as ec  # noqa: E402
import e2_gradient as eg  # noqa: E402
import e3_completion_jax as e3  # noqa: E402

#: E3''s pad on the real pole count (E3-post's ``real+8`` rule).
K_PAD = 8

#: >= this fraction of the largest (E1 identification of [R/2, R]).
TAU_S_RESIDUE_FRACTION = 1.0e-3

LADDER_TAU_S = (0.1, 0.2, 0.5, 1.0, 2.0)
LADDER_FLOOR_S = 3.0e-9


# ---------------------------------------------------------------------------
# E1's channels from the E4 probe columns
# ---------------------------------------------------------------------------

def method_channels(ts, probe_names, live, d_par, mid, dz_mid, dual_x, dual_y,
                    field_probe_names):
    """``(V_port, I, field probes...)`` from the raw probe columns ``ts (n, n_probes)``.

    The V and I expressions are ``e1_run.py``'s (and ``e2_gradient.method_channels``'s)
    line for line, in the same order with the same Python ``sum``; only the list
    of field probes is a parameter (E1 had five, E4 has three). The unit test
    applies this to E1's committed raw record with E1's five names and gets E1's
    ``method_series`` bit for bit. Returns ``(method_series (n, 2 + P), v_mid (n,))``.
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
        [v_port, i_port] + [ts[:, col[n]] for n in field_probe_names], axis=1)
    return method_series, v_mid


# ---------------------------------------------------------------------------
# E1's map at the E4 band
# ---------------------------------------------------------------------------

def _e1_copies():
    return e3._e1_completion_copies()


def current_decimation_fmax():
    """The ``f_max`` default ``e1_completion.identify`` would use now."""
    return float(ec.identify.__kwdefaults__["f_max"])


@contextlib.contextmanager
def decimation_fmax(f_max_hz):
    """E1's map with its decimation target at ``4 x f_max_hz`` (see module docstring)."""
    f = float(f_max_hz)
    mods = _e1_copies()
    saved = []
    for m in mods:
        saved.append((m, dict(m.identify.__kwdefaults__), m.decimation_plan.__defaults__,
                      dict(m.holdout_residual.__kwdefaults__)))
        m.identify.__kwdefaults__["f_max"] = f
        m.decimation_plan.__defaults__ = (f,)
        m.holdout_residual.__kwdefaults__["f_max"] = f
    try:
        yield f
    finally:
        for m, idk, dpd, hrk in saved:
            m.identify.__kwdefaults__.clear()
            m.identify.__kwdefaults__.update(idk)
            m.decimation_plan.__defaults__ = dpd
            m.holdout_residual.__kwdefaults__.clear()
            m.holdout_residual.__kwdefaults__.update(hrk)


@contextlib.contextmanager
def e1_map_context(f_max_hz):
    """E1's map as E4 runs it: the E2' guard 0.9 and the decimation f_max."""
    with e3.e2prime_guard(), decimation_fmax(f_max_hz):
        yield


def e1_completed(Y, dt, freqs, n_record, n_start, n_stop, plain_prefix):
    """E1's completed spectra of ``Y[:n_record]`` from the window ``[n_start, n_stop)``.

    ``e2_gradient.completed_spectra`` (E1's ``identify`` + ``tail_dft`` +
    the plain prefix). Call inside :func:`e1_map_context`.
    """
    return eg.completed_spectra(Y, dt, freqs, n_record, n_start, n_stop, plain_prefix)


def e1_completed_cached(Y, dt, freqs, n_record, n_start, n_stop, plain_prefix):
    """:func:`e1_completed` with the identification taken through the cached host path.

    ``host_model`` runs E1's ``identify`` (guard 0.9) on the window slice
    ``Y[n_start:n_stop]``; ``identify`` itself slices exactly that window and refers
    the residues to its first sample, so the poles and residues are the same numbers
    (unit test: bit for bit); the tail is taken with ``n_ref = n_start``. Sharing the
    cache means a window identified for the value is not identified again for E3''s
    gradient when the two records are the same bits. Call inside
    :func:`decimation_fmax` and :func:`cached_host_identification`.
    Returns ``(spectra, tail, model)``; ``model.n_ref`` is 0 (the slice's own index).
    """
    _n, model = host_model(np.asarray(Y)[int(n_start):int(n_stop)], dt)
    tail = ec.tail_dft(model.s, model.c, int(n_start), int(n_record) - 1, dt, freqs)
    return plain_prefix + tail, tail, model


# ---------------------------------------------------------------------------
# E3''s host identification, cached
# ---------------------------------------------------------------------------

class _IdentCache:
    def __init__(self):
        self.store = {}
        self.hits = 0
        self.misses = 0


@contextlib.contextmanager
def cached_host_identification():
    """Wrap ``e3_completion_jax.identify_padded`` with a result cache (see module docstring)."""
    orig = e3.identify_padded
    cache = _IdentCache()

    def cached(y_window, dt, k_max):
        Y = np.ascontiguousarray(np.asarray(y_window, dtype=np.float64))
        if Y.ndim == 1:
            Y = Y[:, None]
        key = (hashlib.sha1(Y.tobytes()).hexdigest(), Y.shape, float(dt),
               current_decimation_fmax(), ec.NYQUIST_GUARD, e3.NYQUIST_GUARD)
        hit = cache.store.get(key)
        if hit is None:
            cache.misses += 1
            s, mask, model = orig(Y, dt, int(k_max))
            k = int(np.sum(mask > 0))
            cache.store[key] = (np.asarray(s[:k]).copy(), model)
            s_real = cache.store[key][0]
        else:
            cache.hits += 1
            s_real, model = hit
        k = s_real.size
        if k > int(k_max):
            raise ValueError(f"the pencil returned {k} poles, more than k_max = {k_max}")
        out = np.full(int(k_max), np.log(e3.INERT_LAMBDA) / float(dt), dtype=np.complex128)
        out[:k] = s_real
        mask = np.zeros(int(k_max), dtype=np.float64)
        mask[:k] = 1.0
        return out, mask, model

    e3.identify_padded = cached
    try:
        yield cache
    finally:
        e3.identify_padded = orig


def host_model(y_window, dt):
    """E1's identification of a window as E3''s callback makes it (guard 0.9, cached).

    Call inside :func:`decimation_fmax` and :func:`cached_host_identification`.
    Returns ``(n_real, model)``.
    """
    Y = np.asarray(y_window, dtype=np.float64)
    k_static = e3.static_k_max(Y.shape[0], Y.shape[1], dt)
    _s, mask, model = e3.identify_padded(Y, dt, k_static)
    return int(np.sum(mask > 0)), model


def e3prime_s11_jvp(y, tangents, dt, freqs, z0, n_start, n_stop, k_max):
    """S11 of E3''s completed spectra of ``y`` and its JVP along each tangent.

    ``y (n, C)`` is the record prefix (tail after sample n-1), the window
    ``[n_start, n_stop)``. One ``jax.jvp`` per tangent (E3-post's route; the
    host identification is shared through the cache). Returns
    ``(s11 complex128 (nf,), [g complex128 (nf,)], spectra complex128 (nf, C))``.
    Call inside :func:`decimation_fmax` and :func:`cached_host_identification`.
    """
    import jax
    import jax.numpy as jnp

    def fmap(a):
        C = e3.completion_e3prime(a, dt, freqs, n_start=n_start, n_stop=n_stop, k_max=k_max)
        return e3.s11_from_spectra(C, z0=z0, freqs=freqs, dt=dt), C

    f = jax.jit(lambda a, b: jax.jvp(fmap, (a,), (b,)))
    yj = jnp.asarray(y)
    s11 = C = None
    grads = []
    for v in tangents:
        (s, Cj), (g, _dC) = f(yj, jnp.asarray(v))
        s, g, Cj = jax.block_until_ready((s, g, Cj))
        s11 = np.asarray(s).astype(np.complex128)
        C = np.asarray(Cj).astype(np.complex128)
        grads.append(np.asarray(g).astype(np.complex128))
    return s11, grads, C


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def in_band(f_hz, band):
    f = np.asarray(f_hz, dtype=np.float64)
    return (f >= band[0]) & (f <= band[1])


def tau_s_rule(model, band, *, channel=0, fraction=TAU_S_RESIDUE_FRACTION):
    """tau_s: the amplitude decay time of the slowest in-band pole whose |residue| on V
    is >= ``fraction`` of the largest (E1 identification of [R/2, R]).

    Primary reading: residues referred to the window's first sample (E1's
    ``Model.c``, i.e. the amplitude each pole has where the identification sees
    it), "the largest" over every kept pole. Referred to sample 0 the residues of
    fast poles are back-extrapolated over R/2 (``lambda**(-n_start)``), which for
    a pole decaying in 1 ns over 400 ns overflows; that reading is not usable and
    is not computed. The alternative "largest over the in-band poles only" is
    returned beside the primary. Poles are listed by positive frequency (each
    conjugate pair once).
    """
    f, alpha, q = model.pole_table()
    rV = np.abs(np.asarray(model.c)[:, channel])
    pos = f > 0
    ib = pos & in_band(f, band)
    out = {"channel": int(channel), "fraction": float(fraction), "band_hz": list(band),
           "residue_reference": "window start (sample n_start of the identification)"}
    for label, denom_mask in (("primary_largest_over_all_kept", np.ones_like(pos)),
                              ("alt_largest_over_in_band", ib)):
        if not np.any(denom_mask) or not np.any(ib):
            out[label] = None
            continue
        largest = float(rV[denom_mask].max())
        ok = ib & (rV >= fraction * largest)
        if not np.any(ok):
            out[label] = None
            continue
        k = np.where(ok)[0][np.argmin(alpha[ok])]
        out[label] = {
            "tau_s_s": float(1.0 / alpha[k]), "f_hz": float(f[k]), "Q": float(q[k]),
            "decay_per_s": float(alpha[k]), "abs_residue_V": float(rV[k]),
            "residue_over_largest": float(rV[k] / largest), "largest_abs_residue_V": largest,
            "n_candidates": int(np.sum(ok)),
            "candidates": [{"f_hz": float(f[j]), "Q": float(q[j]), "tau_s": float(1.0 / alpha[j]),
                            "residue_over_largest": float(rV[j] / largest)}
                           for j in np.where(ok)[0]],
        }
    return out


def ladder(tau_s, dt, n_record, *, multiples=LADDER_TAU_S, floor_s=LADDER_FLOOR_S):
    """Simulation input or post-processing routine."""
    rows = []
    for k in multiples:
        t = float(k) * float(tau_s)
        clamped = t < floor_s
        tc = max(t, floor_s)
        n_c = int(math.ceil(tc / float(dt) - 1e-9))
        beyond = n_c > int(n_record)
        rows.append({"label": f"{k:g} tau_s", "multiple": float(k), "T_c_s": tc,
                     "T_c_over_tau_s": tc / float(tau_s), "clamped_to_floor": bool(clamped),
                     "n_record": None if beyond else n_c, "beyond_record": bool(beyond)})
    return rows


def match_modes(model, targets_hz, band):
    """Each target frequency -> the nearest kept positive-frequency in-band pole.

    Returns a dict per target: the pole's index, f, Q, decay, |residue| per
    channel at the window start, the relative distance to the target, the second
    nearest pole's distance (ambiguity), and whether two targets took the same pole.
    """
    f, alpha, q = model.pole_table()
    idx = np.where((f > 0) & in_band(f, band))[0]
    out = {}
    taken = {}
    for name, ft in targets_hz.items():
        if idx.size == 0:
            out[name] = None
            continue
        d = np.abs(f[idx] - ft)
        order = np.argsort(d)
        k = int(idx[order[0]])
        out[name] = {
            "pole_index": k, "f_hz": float(f[k]), "Q": float(q[k]), "decay_per_s": float(alpha[k]),
            "tau_s": float(1.0 / alpha[k]) if alpha[k] > 0 else None,
            "target_hz": float(ft), "rel_distance_to_target": float(abs(f[k] - ft) / ft),
            "second_nearest_rel_distance": (float(d[order[1]] / ft) if order.size > 1 else None),
            "abs_residue_at_window_start": [float(v) for v in np.abs(np.asarray(model.c)[k])],
        }
        taken.setdefault(k, []).append(name)
    out["_shared_poles"] = {str(k): v for k, v in taken.items() if len(v) > 1}
    return out


def pair_against_reference(model, ref_pair, band, *, bar=1.0e-3):
    """E4-c at one rung: the rung's poles nearest the REFERENCE identification's
    TM210 and TM120 poles, their relative frequency errors, and whether they are two
    separate poles."""
    targets = {k: v["f_hz"] for k, v in ref_pair.items() if v is not None}
    m = match_modes(model, targets, band)
    rows = {}
    for k in targets:
        r = m[k]
        rows[k] = None if r is None else {
            "f_hz": r["f_hz"], "Q": r["Q"], "ref_f_hz": targets[k],
            "rel_freq_error": r["rel_distance_to_target"],
            "second_nearest_rel_distance": r["second_nearest_rel_distance"]}
    idxs = [m[k]["pole_index"] for k in targets if m.get(k) is not None]
    separate = len(idxs) == len(targets) == 2 and idxs[0] != idxs[1]
    return {"bar_rel": bar, "pair": rows, "two_separate_poles": bool(separate),
            "within_bar": bool(separate and all(rows[k] is not None and rows[k]["rel_freq_error"] <= bar
                                                for k in targets))}


def pole_rows(model, channel_names, band=None):
    """E1's pole list (f, Q, decay, |lambda|, |residue| per channel at the window start)."""
    f, alpha, q = model.pole_table()
    c = np.abs(np.asarray(model.c))
    lam = np.abs(np.exp(np.asarray(model.s) * model.dt))
    rows = []
    for k in range(model.s.size):
        if f[k] < 0:
            continue
        rows.append({"f_hz": float(f[k]), "Q": float(q[k]), "decay_per_s": float(alpha[k]),
                     "abs_lambda_step": float(lam[k]),
                     "in_band": bool(band is not None and band[0] <= f[k] <= band[1]),
                     "abs_residue_at_window_start": {n: float(c[k, j])
                                                     for j, n in enumerate(channel_names)}})
    rows.sort(key=lambda r: r["f_hz"])
    return rows


def value_metrics(s, s_ref):
    """max |delta|S11|| (dB), max |delta arg| (deg), max |delta S11| (complex), per-bin arrays."""
    s = np.asarray(s, np.complex128)
    s_ref = np.asarray(s_ref, np.complex128)
    d_db = np.abs(20.0 * np.log10(np.abs(s)) - 20.0 * np.log10(np.abs(s_ref)))
    d_deg = np.abs(np.degrees(np.angle(s / s_ref)))
    d_c = np.abs(s - s_ref)
    return {"max_abs_dmag_db": float(d_db.max()), "max_abs_darg_deg": float(d_deg.max()),
            "max_abs_dcomplex": float(d_c.max()),
            "rel_dcomplex": float(d_c.max() / np.max(np.abs(s_ref))),
            "per_bin_dmag_db": d_db, "per_bin_darg_deg": d_deg, "per_bin_dcomplex": d_c}


def strip_arrays(d):
    """A copy of a metrics dict without its per-bin arrays (for JSON headlines)."""
    return {k: v for k, v in d.items() if not k.startswith("per_bin")}
