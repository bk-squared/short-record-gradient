"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import contextlib
import inspect
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e1_completion as ec  # noqa: E402
import e2_gradient as eg  # noqa: E402

DECLARATION = ('')


#: 0.9 of the decimated Nyquist are dropped before the residue fit.
NYQUIST_GUARD = 0.9
#: The inert padding pole, per step. Any |lambda| < 1 away from the band works;
#: its basis column underflows to zero and is masked anyway.
INERT_LAMBDA = 0.5
#: Block length of the plain DFT (host-built float64 kernel, cast per block).
DFT_BLOCK = 1024

#: open; recorded by every script that uses this module).
GN_CHANNEL_WEIGHTS = ("1 / RMS of each channel over the identification window at the "
                      "original rate (the pencil's per-channel scaling), stop_gradient")
MUTATIONS = (None, "no_gn_step", "hold_residues")


def _jax():
    import jax
    import jax.numpy as jnp
    return jax, jnp


def working_dtypes():
    """``(real, complex)`` dtypes of the map: float64 only if the caller enabled x64."""
    jax, jnp = _jax()
    if bool(jax.config.read("jax_enable_x64")):
        return jnp.float64, jnp.complex128
    return jnp.float32, jnp.complex64


def _e1_completion_copies():
    """Every loaded module object of ``e1_completion.py``.

    The lane modules import it as the top-level ``e1_completion`` (after putting
    their directory on ``sys.path``) while the unit tests import
    ``validation.research.fdtd_acc.e1_completion``: two module objects, each with
    its own ``NYQUIST_GUARD``. The guard has to be set on all of them, or a
    caller holding the other copy silently runs E1 attempt 1 (no guard).
    """
    target = Path(ec.__file__).resolve()
    out = []
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve() == target and hasattr(mod, "NYQUIST_GUARD"):
            out.append(mod)
    return out


@contextlib.contextmanager
def e2prime_guard(guard=NYQUIST_GUARD):
    """E1's identify with the E2' guard, on every loaded copy of E1's module,
    restored on exit (not leaked to E1/E2 callers)."""
    mods = _e1_completion_copies()
    prev = [m.NYQUIST_GUARD for m in mods]
    for m in mods:
        m.NYQUIST_GUARD = float(guard)
    try:
        yield
    finally:
        for m, p in zip(mods, prev):
            m.NYQUIST_GUARD = p


# ---------------------------------------------------------------------------
# Poles on the host
# ---------------------------------------------------------------------------

def static_k_max(n_window, n_channels, dt):
    """Simulation input or post-processing routine."""
    factors, kept = ec.decimation_plan(int(n_window), float(dt))
    nd = int(kept) if factors else int(n_window)
    L = int(ec._H._pencil_columns(nd, ec.PENCIL_PARAMETER))
    m_pen = nd - L
    return int(min(m_pen, int(n_channels) * L))


def identify_padded(y_window, dt, k_max):
    """E1's identify (guard 0.9) on the window, padded to ``k_max`` poles.

    Returns ``(s (k_max,) complex128, mask (k_max,) float64, model)``; the real
    poles come first, in E1's order. Raises if the pencil returned more than
    ``k_max`` poles (never silently drops one).
    """
    Y = np.asarray(y_window, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    with e2prime_guard():
        model = ec.identify(Y, float(dt), 0, Y.shape[0])
    s = np.asarray(model.s, dtype=np.complex128)
    k = s.size
    if k > int(k_max):
        raise ValueError(f"the pencil returned {k} poles, more than k_max = {k_max}")
    out = np.full(int(k_max), np.log(INERT_LAMBDA) / float(dt), dtype=np.complex128)
    out[:k] = s
    mask = np.zeros(int(k_max), dtype=np.float64)
    mask[:k] = 1.0
    return out, mask, model


def pencil_poles(y_window, dt, k_max):
    """Simulation input or post-processing routine."""
    jax, jnp = _jax()
    rdt, cdt = working_dtypes()
    K = int(k_max)
    part = np.dtype(rdt)                       # float64 or float32 (one sample / pole part)
    n_words = part.itemsize // 4               # uint32 words per value
    M, C = int(y_window.shape[0]), int(y_window.shape[1])

    def host(words_in):
        yw = np.ascontiguousarray(np.asarray(words_in, dtype=np.uint32)).view(part).reshape(M, C)
        s, mask, _m = identify_padded(yw, dt, K)
        parts = np.ascontiguousarray(np.stack([s.real, s.imag], axis=-1).astype(part))
        return (parts.view(np.uint32).reshape(K, 2, n_words),
                (mask > 0).astype(np.int32))

    yw_words = jax.lax.bitcast_convert_type(jax.lax.stop_gradient(y_window).astype(rdt),
                                            jnp.uint32)            # (M, C) or (M, C, 2)

    shapes = (jax.ShapeDtypeStruct((K, 2, n_words), jnp.uint32),
              jax.ShapeDtypeStruct((K,), jnp.int32))
    
    # knows ``vectorized`` and would pass an unknown keyword to ``host`` as an
    
    # a vmapped call runs the host function once per batch element.
    _vm = ({"vmap_method": "sequential"}
           if "vmap_method" in inspect.signature(jax.pure_callback).parameters
           else {"vectorized": False})
    words, mask_i = jax.pure_callback(host, shapes, yw_words, **_vm)
    if n_words == 1:
        parts = jax.lax.bitcast_convert_type(words[..., 0], rdt)          # (K, 2)
    else:
        parts = jax.lax.bitcast_convert_type(words, rdt)                  # (K, 2)
    s = jax.lax.complex(parts[:, 0], parts[:, 1]).astype(cdt)
    return s, mask_i.astype(rdt)


# ---------------------------------------------------------------------------
# DFTs
# ---------------------------------------------------------------------------

def plain_dft(y, dt, freqs, block=DFT_BLOCK):
    """``dt * sum_{n=0}^{n-1} y_n exp(-j 2 pi f n dt)``, ``y (n, C)`` -> ``(nf, C)``.

    E1's ``plain_dft`` convention. Blocked so no ``nf x n`` kernel is formed:
    ``exp(-j 2 pi f dt (b B + m)) = exp(-j 2 pi f dt b B) exp(-j 2 pi f dt m)``,
    both factors built on the host in float64 and cast to the working dtype.
    """
    jax, jnp = _jax()
    rdt, cdt = working_dtypes()
    n, C = int(y.shape[0]), int(y.shape[1])
    freqs = np.asarray(freqs, dtype=np.float64)
    B = int(min(block, n))
    nb = -(-n // B)
    w = -2.0 * np.pi * freqs * float(dt)
    k_blk = np.exp(1j * np.outer(w, np.arange(B, dtype=np.float64)))          # (nf, B)
    z_off = np.exp(1j * np.outer(np.arange(nb, dtype=np.float64) * B, w))     # (nb, nf)
    yp = jnp.zeros((nb * B, C), dtype=rdt).at[:n].set(y.astype(rdt))
    yb = yp.reshape(nb, B, C).astype(cdt)
    inner = jnp.einsum("fm,bmc->bfc", jnp.asarray(k_blk, dtype=cdt), yb)
    return float(dt) * jnp.einsum("bf,bfc->fc", jnp.asarray(z_off, dtype=cdt), inner)


def tail_dft(s, c, n_ref, n_last, dt, freqs):
    """E1's ``tail_dft`` in JAX: ``dt sum_k c_k lambda_k**(N+1-n_ref) z**(N+1)/(1 - lambda_k z)``.

    ``1 - lambda z = -expm1(s dt - j 2 pi f dt)``. ``c (K, C)``; returns ``(nf, C)``.
    """
    jax, jnp = _jax()
    rdt, cdt = working_dtypes()
    freqs = np.asarray(freqs, dtype=np.float64)
    dt = float(dt)
    logz = jnp.asarray(-2j * np.pi * freqs * dt, dtype=cdt)                  # (nf,)
    zN1 = jnp.asarray(np.exp(-2j * np.pi * freqs * dt * (int(n_last) + 1)), dtype=cdt)
    sdt = s * dt
    one_minus_lz = -jnp.expm1(sdt[None, :] + logz[:, None])                   # (nf, K)
    amp = jnp.exp(sdt * float(int(n_last) + 1 - int(n_ref)))[:, None] * c     # (K, C)
    return dt * ((zN1[:, None] / one_minus_lz) @ amp)


# ---------------------------------------------------------------------------
# Masked least squares (QR on normalised columns, padded columns decoupled)
# ---------------------------------------------------------------------------

def _basis(s, M, dt):
    """``B[m, k] = exp(s_k m dt)``, ``m = 0..M-1`` (the window's first sample is m = 0)."""
    jax, jnp = _jax()
    rdt, _cdt = working_dtypes()
    t = jnp.arange(int(M), dtype=rdt) * float(dt)
    return jnp.exp(t[:, None] * s[None, :]), t


def _qr_masked(A, mask):
    """QR of ``[A_n * mask; diag(1 - mask)]``, ``A_n`` = ``A`` with unit-norm real columns.

    Returns ``(Q, R, norms)``; ``norms`` are ``stop_gradient``-ed (a column
    scaling does not change a full-rank least-squares solution, so treating it
    as a constant leaves the derivative unchanged) and 1 on padded columns.
    """
    jax, jnp = _jax()
    mask = jnp.real(mask)
    A = A * mask.astype(A.dtype)[None, :]
    norms = jnp.sqrt(jnp.sum(jnp.abs(A) ** 2, axis=0))
    norms = jax.lax.stop_gradient(jnp.where(mask > 0, norms, 1.0))
    aug = jnp.diag((1.0 - mask).astype(A.dtype))
    A_aug = jnp.concatenate([A / norms.astype(A.dtype)[None, :], aug], axis=0)
    Q, R = jnp.linalg.qr(A_aug, mode="reduced")
    return Q, R, norms


def _solve_qr(Q, R, norms, mask, b):
    """Least-squares solution for the factorised system against ``[b; 0]``, masked."""
    jax, jnp = _jax()
    from jax.scipy.linalg import solve_triangular
    K = R.shape[0]
    b = b.astype(Q.dtype)
    b_aug = jnp.concatenate([b, jnp.zeros((K, b.shape[1]), dtype=b.dtype)], axis=0)
    x = solve_triangular(R, jnp.conj(Q).T @ b_aug, lower=False)
    return (x / norms.astype(x.dtype)[:, None]) * jnp.real(mask).astype(x.dtype)[:, None]


def lstsq_masked(A, b, mask):
    Q, R, norms = _qr_masked(A, mask)
    return _solve_qr(Q, R, norms, mask, b)


# ---------------------------------------------------------------------------
# The completion map
# ---------------------------------------------------------------------------

def completion(y, dt, freqs, *, n_start=None, n_stop=None, k_max=None,
               mutation=None, return_aux=False):
    """E3's completed spectra of the record ``y (n, C)`` (samples 0..n-1).

    Window ``[n_start, n_stop)``; default E1's ``truncation_indices(n)``
    (``[round(n/2), n)``). The tail starts after sample ``n - 1``.
    ``k_max`` defaults to :func:`static_k_max` of the window.

    ``mutation`` exists only for the unit tests' falsification checks:
    ``"no_gn_step"`` holds the poles at the pencil values (step 2 skipped);
    ``"hold_residues"`` stops the gradient of the final residues.
    """
    jax, jnp = _jax()
    rdt, cdt = working_dtypes()
    if mutation not in MUTATIONS:
        raise ValueError(f"mutation {mutation!r} not in {MUTATIONS}")
    n, C = int(y.shape[0]), int(y.shape[1])
    if n_start is None or n_stop is None:
        idx = ec.truncation_indices(n)
        n_start = idx["n_start"] if n_start is None else n_start
        n_stop = idx["n_stop"] if n_stop is None else n_stop
    n_start, n_stop = int(n_start), int(n_stop)
    if not (0 <= n_start < n_stop <= n):
        raise ValueError(f"window [{n_start}, {n_stop}) outside {n} samples")
    M = n_stop - n_start
    if k_max is None:
        k_max = static_k_max(M, C, dt)
    y = y.astype(rdt)
    yw = y[n_start:n_stop]
    Yw = yw.astype(cdt)

    # 0. poles from the host (constants)
    s_p, mask = pencil_poles(yw, dt, int(k_max))
    mask_c = mask.astype(cdt)

    # 1. residues at the pencil poles (linear in the data)
    B_p, t = _basis(s_p, M, dt)
    Q_p, R_p, nrm_p = _qr_masked(B_p, mask_c)
    c0 = _solve_qr(Q_p, R_p, nrm_p, mask_c, Yw)                               # (K, C)

    # 2. one Gauss-Newton step on the poles (Kaufman, residues held at c0)
    if mutation == "no_gn_step":
        ds = jnp.zeros_like(s_p)
    else:
        resid = Yw - (B_p * mask_c[None, :]) @ c0                             # (M, C)
        rms = jnp.sqrt(jnp.mean(jnp.abs(yw) ** 2, axis=0))
        w = jax.lax.stop_gradient(1.0 / rms).astype(cdt)                      # (C,)
        D = (t.astype(cdt)[:, None, None] * (B_p * mask_c[None, :])[:, None, :]
             * (c0.T * w[:, None])[None, :, :])                               # (M, C, K)
        QB = Q_p[:M] * mask_c[None, :]
        PD = D - jnp.einsum("mk,kcj->mcj", QB, jnp.einsum("mk,mcj->kcj", jnp.conj(QB), D))
        A = PD.reshape(M * C, int(k_max))
        b = (resid * w[None, :]).reshape(M * C, 1)
        ds = lstsq_masked(A, b, mask_c)[:, 0]
    s_r = s_p + ds

    # 3. residues at the refined poles
    B_r, _t = _basis(s_r, M, dt)
    c_r = lstsq_masked(B_r, Yw, mask_c)
    if mutation == "hold_residues":
        c_r = jax.lax.stop_gradient(c_r)

    # 4. plain DFT of the record + closed-form tail
    spectra = plain_dft(y, dt, freqs) + tail_dft(s_r, c_r, n_start, n - 1, dt, freqs)
    if not return_aux:
        return spectra
    resid_r = Yw - (B_r * mask_c[None, :]) @ c_r
    aux = {
        "s_pencil": s_p, "mask": mask, "delta_s": ds, "s_refined": s_r,
        "c_step1": c0, "c_refined": c_r,
        "n_real": jnp.sum(mask),
        "resid_rms_step1": jnp.sqrt(jnp.mean(jnp.abs(Yw - (B_p * mask_c[None, :]) @ c0) ** 2,
                                             axis=0)),
        "resid_rms_refined": jnp.sqrt(jnp.mean(jnp.abs(resid_r) ** 2, axis=0)),
        "signal_rms": jnp.sqrt(jnp.mean(jnp.abs(yw) ** 2, axis=0)),
        "k_max": int(k_max), "n_start": n_start, "n_stop": n_stop, "n_record": n,
    }
    return spectra, aux


# ---------------------------------------------------------------------------
# E3': value = E1's map; derivative of the poles = the frozen Gauss-Newton

# ---------------------------------------------------------------------------

MUTATIONS_E3PRIME = (None, "poles_constant", "live_jacobian")


def completion_e3prime(y, dt, freqs, *, n_start=None, n_stop=None, k_max=None,
                       mutation=None, return_aux=False):
    """E3''s completed spectra of the record ``y (n, C)``.

    VALUE: exactly E1's map with the 0.9 guard -- the pencil poles ``s0`` (host,
    constants) and their least-squares residues; no pole step is taken.

    DERIVATIVE of the poles: the Gauss-Newton implicit derivative at ``s0`` with
    the Jacobian and weights held at their primal values,

        s(y) = s0 + Dmat (y - stop_gradient(y)),
        Dmat = -(J^H W J)^-1 J^H W dr/dy,

    ``r = P_B^perp y`` the variable-projection residual, ``J = -P_B^perp D`` its
    Kaufman Jacobian (``D[:, ch, k] = m dt exp(s_k m dt) c_{k,ch}`` at the primal
    residues), ``W`` the 1/RMS channel weights. Because ``J^H W dr/dy = -A^H``
    with ``A = W^(1/2) P_B^perp D`` (the projector is idempotent), ``Dmat dy``
    is the least-squares solution of ``A ds = W^(1/2) dy``, with ``A``
    ``stop_gradient``-ed: the residual-proportional terms of the full
    variable-projection derivative are dropped. The right-hand side is exactly
    zero in value, so ``s(y) == s0`` bit for bit.

    RESIDUES re-fitted differentiably at ``s(y)`` (QR of the traced basis); in
    value that is E1's residue fit at the pencil poles.

    ``mutation`` (unit tests / diagnostics only): ``"poles_constant"`` drops
    ``Dmat`` (poles constant); ``"live_jacobian"`` replaces the frozen-Jacobian
    derivative by attempt 1's: ``s0 + (step(y) - stop_gradient(step(y)))`` with
    ``step`` the live Kaufman Gauss-Newton step of attempt 1 -- the value is
    still ``s0``, the derivative carries the residual-proportional terms.
    Padding as in :func:`completion`: padded residues and pole derivatives are
    exactly zero in value and derivative.
    """
    jax, jnp = _jax()
    rdt, cdt = working_dtypes()
    if mutation not in MUTATIONS_E3PRIME:
        raise ValueError(f"mutation {mutation!r} not in {MUTATIONS_E3PRIME}")
    n, C = int(y.shape[0]), int(y.shape[1])
    if n_start is None or n_stop is None:
        idx = ec.truncation_indices(n)
        n_start = idx["n_start"] if n_start is None else n_start
        n_stop = idx["n_stop"] if n_stop is None else n_stop
    n_start, n_stop = int(n_start), int(n_stop)
    if not (0 <= n_start < n_stop <= n):
        raise ValueError(f"window [{n_start}, {n_stop}) outside {n} samples")
    M = n_stop - n_start
    if k_max is None:
        k_max = static_k_max(M, C, dt)
    K = int(k_max)
    y = y.astype(rdt)
    yw = y[n_start:n_stop]
    Yw = yw.astype(cdt)

    # poles from the host (constants) and E1's residue fit at them
    s0, mask = pencil_poles(yw, dt, K)
    mask_c = mask.astype(cdt)
    B0, t = _basis(s0, M, dt)
    B0m = B0 * mask_c[None, :]
    Q0, R0, nrm0 = _qr_masked(B0, mask_c)
    c0 = _solve_qr(Q0, R0, nrm0, mask_c, Yw)                                  # (K, C)
    rms = jnp.sqrt(jnp.mean(jnp.abs(yw) ** 2, axis=0))
    w = jax.lax.stop_gradient(1.0 / rms).astype(cdt)                          # (C,)

    def projected_model_derivative(c):
        """``A = W^(1/2) P_B^perp D`` at residues ``c``, flattened over (m, channel)."""
        D = t.astype(cdt)[:, None, None] * B0m[:, None, :] * (c.T * w[:, None])[None, :, :]
        QB = Q0[:M] * mask_c[None, :]
        PD = D - jnp.einsum("mk,kcj->mcj", QB, jnp.einsum("mk,mcj->kcj", jnp.conj(QB), D))
        return PD.reshape(M * C, K)

    if mutation == "poles_constant":
        ds = jnp.zeros_like(s0)
    elif mutation == "live_jacobian":
        A = projected_model_derivative(c0)
        resid = ((Yw - B0m @ c0) * w[None, :]).reshape(M * C, 1)
        step = lstsq_masked(A, resid, mask_c)[:, 0]
        ds = step - jax.lax.stop_gradient(step)
    else:
        A = jax.lax.stop_gradient(projected_model_derivative(c0))
        dyw = ((Yw - jax.lax.stop_gradient(Yw)) * w[None, :]).reshape(M * C, 1)
        ds = lstsq_masked(A, dyw, mask_c)[:, 0]
    s = s0 + ds

    # residues re-fitted differentiably at s(y); in value, E1's fit at s0
    B, _t = _basis(s, M, dt)
    c = lstsq_masked(B, Yw, mask_c)

    spectra = plain_dft(y, dt, freqs) + tail_dft(s, c, n_start, n - 1, dt, freqs)
    if not return_aux:
        return spectra
    resid_c = Yw - (B * mask_c[None, :]) @ c
    aux = {
        # keys shared with attempt 1's aux so the same diagnostics read both
        "s_pencil": s0, "mask": mask, "delta_s": ds, "s_refined": s,
        "c_step1": c0, "c_refined": c, "n_real": jnp.sum(mask),
        "resid_rms_step1": jnp.sqrt(jnp.mean(jnp.abs(Yw - B0m @ c0) ** 2, axis=0)),
        "resid_rms_refined": jnp.sqrt(jnp.mean(jnp.abs(resid_c) ** 2, axis=0)),
        "signal_rms": rms,
        "k_max": K, "n_start": n_start, "n_stop": n_stop, "n_record": n,
    }
    return spectra, aux


COMPLETIONS = {"attempt1": completion, "e3prime": completion_e3prime}


# ---------------------------------------------------------------------------
# S11 through rfx's own assembly; E1's channels from raw probe columns
# ---------------------------------------------------------------------------

def s11_from_spectra(C, *, z0, freqs, dt):
    """S11 from spectra ``C (nf, >=2)`` (V_port, I first), by rfx's own wire assembly.

    ``I`` is multiplied by E1's half-step factor ``exp(+j pi f dt)`` (float64
    constant), then ``rfx.nonuniform._assemble_nu_result`` with E2's stand-in
    setup (``e2_gradient._assembly_setup``, one excited wire port at ``z0``) --
    the call ``e2_gradient.s11_value_and_jvp`` linearises. Returns complex64
    (rfx allocates S as complex64).
    """
    jax, jnp = _jax()
    _rdt, cdt = working_dtypes()
    from rfx.nonuniform import _assemble_nu_result

    freqs = np.asarray(freqs, dtype=np.float64)
    nf = freqs.size
    half = jnp.asarray(np.exp(1j * np.pi * freqs * float(dt)), dtype=cdt)
    setup = eg._assembly_setup(freqs, dt)
    setup.wp_meta = [(0, 0, 0, "ez", float(z0), 0.0, 0.0, True, "-x",
                      0.0, 0.0, 0.0, 0.0, (), ())]
    zeros = jnp.zeros(nf)
    accs = (zeros, C[:, 1] * half, zeros, C[:, 0])
    r = _assemble_nu_result(setup, {"fdtd": None, "wire_sparams": (accs,)}, None)
    return r["s_params"][0, 0, :]


def channel_plan(probe_names, live, d_par, mid, dz_mid, dual_x, dual_y):
    """Column indices and metrics for :func:`method_channels` (host, static)."""
    names = [str(n) for n in probe_names]
    col = {n: i for i, n in enumerate(names)}
    live = [tuple(int(v) for v in c) for c in live]
    return {
        "ez_cols": [col[f"port_ez_cell{k}"] for k in range(len(live))],
        "d_par": [float(v) for v in d_par],
        "hy_m": col["port_hy_m"], "hy_mx": col["port_hy_m_minus_x"],
        "hx_m": col["port_hx_m"], "hx_my": col["port_hx_m_minus_y"],
        "dual_x": float(dual_x), "dual_y": float(dual_y),
        "probe_cols": [col[n] for n in eg.FIELD_PROBE_NAMES],
        "channel_names": list(eg.METHOD_CHANNELS),
    }


def method_channels(ts, plan):
    """E1's seven channels from the raw probe columns ``ts (n, n_probes)``, in JAX.

    The expressions of ``e2_gradient.method_channels`` (``e1_run.py``'s), in
    the same order with the same Python ``sum``, computed in the working
    real dtype (float64 under x64, as E1's host arithmetic; float32 otherwise).
    """
    jax, jnp = _jax()
    rdt, _cdt = working_dtypes()
    ts = ts.astype(rdt)
    ez = [ts[:, c] for c in plan["ez_cols"]]
    v_port = -sum(e * dp for e, dp in zip(ez, plan["d_par"]))
    i_port = ((ts[:, plan["hy_m"]] - ts[:, plan["hy_mx"]]) * plan["dual_y"]
              - (ts[:, plan["hx_m"]] - ts[:, plan["hx_my"]]) * plan["dual_x"])
    return jnp.stack([v_port, i_port] + [ts[:, c] for c in plan["probe_cols"]], axis=1)


def completed_s11(y, dt, freqs, *, z0, method="attempt1", **kw):
    """S11 of the completed V_port / I spectra (the map E3-post differentiates).

    ``method``: ``"attempt1"`` (:func:`completion`, the default, unchanged) or
    ``"e3prime"`` (:func:`completion_e3prime`).
    """
    return s11_from_spectra(COMPLETIONS[method](y, dt, freqs, **kw), z0=z0, freqs=freqs, dt=dt)


def plain_s11(y, dt, freqs, *, z0):
    """S11 of the plain DFT of the record ``y`` (what a truncated objective sees)."""
    return s11_from_spectra(plain_dft(y, dt, freqs), z0=z0, freqs=freqs, dt=dt)
