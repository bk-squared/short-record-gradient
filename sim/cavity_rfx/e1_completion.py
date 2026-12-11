"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import importlib.util
import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from _paths import source_checkout
REPO_ROOT = source_checkout()


F_MAX_DECIMATION_HZ = 4.0e9
SV_REL_RANK = 1.0e-6
UNIT_CIRCLE_TOL = 1.0e-6

# attempt 1 (every kept pole is used). A float g in (0, 1): when the window was
# decimated (D > 1), a decimated pole with |arg lambda_dec| > g * pi is dropped
# before the residue fit -- it lies in the anti-alias filter's transition band,
# carries no in-band content, and its original-rate frequency sits on the
# principal log's branch cut, so which side it maps to is decided by rounding.
NYQUIST_GUARD = None


def _load_harminv():
    """``rfx/harminv.py`` of THIS checkout, without importing the rfx package.

    ``import rfx.harminv`` would run ``rfx/__init__.py`` and import JAX; the
    harminv module itself needs only numpy and scipy. If the package module is
    already imported (e1_run / e1_analyse import rfx), that object is reused.
    """
    mod = sys.modules.get("rfx.harminv")
    if mod is not None:
        return mod
    name = "_acc_e1_rfx_harminv"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / "rfx" / "harminv.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_H = _load_harminv()
# harminv's own defaults, read from its signature rather than re-typed.
_HARMINV_DEFAULTS = {
    k: v.default for k, v in inspect.signature(_H.harminv).parameters.items()
    if v.default is not inspect.Parameter.empty
}
PENCIL_PARAMETER = float(_HARMINV_DEFAULTS["pencil_parameter"])
HARMINV_MAX_MODES = int(_HARMINV_DEFAULTS["max_modes"])


# ---------------------------------------------------------------------------
# DFTs
# ---------------------------------------------------------------------------

def plain_dft(y, dt, freqs, ends=None, *, chunk=4096):
    """``dt * sum_{n=0}^{E-1} y_n exp(-j 2 pi f n dt)`` for every prefix end E.

    ``y`` is ``(n,)`` or ``(n, C)``. ``ends`` is a list of prefix lengths
    (number of samples kept, ``N + 1``); ``None`` means the whole record.
    Returns ``(len(ends), nf, C)`` (or ``(nf, C)`` / ``(nf,)`` for a single
    end on 1-D / 2-D input when ``ends`` is None). One pass over the record,
    float64/complex128 throughout.
    """
    y = np.asarray(y)
    one_d = y.ndim == 1
    Y = y[:, None] if one_d else y
    n = Y.shape[0]
    single = ends is None
    ends = [n] if single else [int(e) for e in ends]
    if any(e < 0 or e > n for e in ends):
        raise ValueError(f"prefix ends {ends} outside a record of {n} samples")
    freqs = np.asarray(freqs, dtype=np.float64)
    order = np.argsort(ends)
    out = np.zeros((len(ends), freqs.size, Y.shape[1]), dtype=np.complex128)
    acc = np.zeros((freqs.size, Y.shape[1]), dtype=np.complex128)
    w = -2.0 * np.pi * freqs * float(dt)
    pos = 0
    for oi in order:
        e = ends[oi]
        while pos < e:
            stop = min(pos + chunk, e)
            nn = np.arange(pos, stop, dtype=np.float64)
            ker = np.exp(1j * np.outer(w, nn))            # (nf, m)
            acc = acc + ker @ Y[pos:stop].astype(np.complex128)
            pos = stop
        out[oi] = acc * float(dt)
    if single:
        res = out[0]
        return res[:, 0] if one_d else res
    return out[..., 0] if one_d else out


def tail_dft(s, c, n_ref, n_last, dt, freqs):
    """The unrecorded part of the DFT: samples ``n_last + 1 .. inf``.

    ``dt * sum_k r_k lambda_k**(N+1) z**(N+1) / (1 - lambda_k z)`` with
    ``N = n_last``, ``lambda_k = exp(s_k dt)`` and
    ``r_k lambda_k**(N+1) = c_k lambda_k**(N+1-n_ref)``. ``c`` is ``(K, C)``.
    Returns ``(nf, C)``.
    """
    s = np.asarray(s, dtype=np.complex128)
    c = np.asarray(c, dtype=np.complex128)
    if c.ndim == 1:
        c = c[:, None]
    freqs = np.asarray(freqs, dtype=np.float64)
    dt = float(dt)
    if s.size == 0:
        return np.zeros((freqs.size, c.shape[1]), dtype=np.complex128)
    lam = np.exp(s * dt)
    z = np.exp(-2j * np.pi * freqs * dt)
    zN1 = np.exp(-2j * np.pi * freqs * dt * (n_last + 1))
    amp = np.exp(s * dt * (n_last + 1 - n_ref))[:, None] * c          # (K, C)
    term = zN1[:, None] / (1.0 - lam[None, :] * z[:, None])           # (nf, K)
    return dt * (term @ amp)


def complete_dft(y_rec, dt, freqs, s, c, n_ref):
    """Plain DFT of the whole record ``y_rec`` (samples 0..N) plus its tail."""
    y_rec = np.asarray(y_rec)
    Y = y_rec[:, None] if y_rec.ndim == 1 else y_rec
    n_last = Y.shape[0] - 1
    out = plain_dft(Y, dt, freqs) + tail_dft(s, c, n_ref, n_last, dt, freqs)
    return out[:, 0] if y_rec.ndim == 1 else out


# ---------------------------------------------------------------------------
# Identification
# ---------------------------------------------------------------------------

def decimation_plan(n_samples, dt, f_max=F_MAX_DECIMATION_HZ):
    """Simulation input or post-processing routine."""
    factors, kept = _H._decimation_plan(
        int(n_samples), float(dt), float(f_max), "auto",
        pencil_parameter=PENCIL_PARAMETER, max_modes=HARMINV_MAX_MODES)
    return tuple(int(q) for q in factors), int(kept)


def decimate_channels(Y, factors):
    """harminv's FIR stage, per channel, per factor. Returns ``(Nd, C)``."""
    half = int(_H._FIR_HALF_OUTPUT_SAMPLES)
    cols = []
    for ch in range(Y.shape[1]):
        y = np.asarray(Y[:, ch], dtype=np.float64 if np.isrealobj(Y) else np.complex128)
        for q in factors:
            y = _H.scipy_decimate(y, q, n=2 * half * q, ftype="fir",
                                  zero_phase=True)[half:-half]
        cols.append(y)
    return np.stack(cols, axis=1)


@dataclass
class PencilResult:
    lam: np.ndarray                 # kept eigenvalues at the DECIMATED rate
    rank: int
    sv: np.ndarray                  # singular values of the stacked Y0
    n_growing_discarded: int
    n_invalid: int
    L: int
    M: int
    rms: np.ndarray                 # per-channel scaling used


def multichannel_pencil(Yd, *, sv_rel=SV_REL_RANK, unit_tol=UNIT_CIRCLE_TOL,
                        pencil_parameter=PENCIL_PARAMETER):
    """Side-by-side stacked matrix pencil on the decimated window ``Yd (Nd, C)``."""
    from numpy.lib.stride_tricks import sliding_window_view

    Yd = np.asarray(Yd)
    Nd, C = Yd.shape
    L = int(_H._pencil_columns(Nd, pencil_parameter))
    M = Nd - L
    if M < 1 or L < 1:
        raise ValueError(f"window of {Nd} decimated samples is too short for a pencil")
    rms = np.sqrt(np.mean(np.abs(Yd) ** 2, axis=0))
    if np.any(rms <= 0) or not np.all(np.isfinite(rms)):
        raise ValueError(f"a channel has zero or non-finite RMS over the window: {rms}")
    b0, b1 = [], []
    for ch in range(C):
        y = Yd[:, ch].astype(np.complex128) / rms[ch]
        b0.append(sliding_window_view(y, L)[:M])          # [i, j] = y[i + j]
        b1.append(sliding_window_view(y[1:], L)[:M])      # [i, j] = y[i + j + 1]
    Y0 = np.concatenate(b0, axis=1)
    Y1 = np.concatenate(b1, axis=1)
    U, sv, Vh = np.linalg.svd(Y0, full_matrices=False)
    if sv[0] <= 0:
        raise ValueError("stacked Hankel matrix is zero")
    rank = int(np.sum(sv > sv_rel * sv[0]))
    rank = max(rank, 1)
    Ur, sr, Vr = U[:, :rank], sv[:rank], Vh[:rank].conj().T
    Z = (Ur.conj().T @ Y1 @ Vr) / sr[:, None]
    lam = np.linalg.eigvals(Z)
    valid = np.isfinite(lam) & (np.abs(lam) > 0)
    n_invalid = int(np.sum(~valid))
    lam = lam[valid]
    growing = np.abs(lam) > 1.0 + unit_tol
    return PencilResult(lam=lam[~growing], rank=rank, sv=sv,
                        n_growing_discarded=int(np.sum(growing)),
                        n_invalid=n_invalid, L=L, M=M, rms=rms)


def fit_residues(Y_win, s, dt):
    """Least-squares residues at the original rate, poles fixed.

    ``Y_win (n, C)``; basis ``exp(s_k * m dt)``, ``m = 0..n-1``, so the
    returned ``c (K, C)`` is referred to the window's first sample. Columns
    are normalised before ``lstsq`` (harminv's ``_fit_mode_amplitudes``).
    """
    Y_win = np.asarray(Y_win)
    if Y_win.ndim == 1:
        Y_win = Y_win[:, None]
    s = np.asarray(s, dtype=np.complex128)
    if s.size == 0:
        return np.zeros((0, Y_win.shape[1]), dtype=np.complex128)
    m = np.arange(Y_win.shape[0], dtype=np.float64) * float(dt)
    basis = np.exp(np.outer(m, s))
    norms = np.linalg.norm(basis, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    coef = np.linalg.lstsq(basis / norms, Y_win.astype(np.complex128), rcond=None)[0]
    return coef / norms[:, None]


@dataclass
class Model:
    s: np.ndarray                   # poles at the original rate (1/s), complex
    c: np.ndarray                   # (K, C) residues referred to sample n_ref
    n_ref: int
    dt: float
    factors: tuple
    D: int
    n_window: int
    n_decimated: int
    pencil: PencilResult
    notes: dict = field(default_factory=dict)

    @property
    def lam(self):
        return np.exp(self.s * self.dt)

    def predict(self, n):
        """Model samples at absolute indices ``n`` -> ``(len(n), C)``."""
        n = np.asarray(n, dtype=np.float64)
        return np.exp(np.outer((n - self.n_ref) * self.dt, self.s)) @ self.c

    def residue_at(self, n):
        """``|r_k|`` referred to absolute sample ``n`` (``(K, C)``)."""
        return np.abs(self.c * np.exp(self.s * self.dt * (n - self.n_ref))[:, None])

    def pole_table(self):
        """f (Hz, signed), Q (from |f| and the decay rate), for each pole."""
        f = self.s.imag / (2.0 * np.pi)
        alpha = -self.s.real
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(alpha != 0, np.pi * np.abs(f) / np.abs(alpha), np.inf)
        return f, alpha, q


def identify(Y, dt, n_start, n_stop, *, f_max=F_MAX_DECIMATION_HZ):
    """Steps 2-4 of the method on samples ``[n_start, n_stop)`` of ``Y (n, C)``."""
    Y = np.asarray(Y)
    if Y.ndim == 1:
        Y = Y[:, None]
    n_start, n_stop = int(n_start), int(n_stop)
    if not (0 <= n_start < n_stop <= Y.shape[0]):
        raise ValueError(f"window [{n_start}, {n_stop}) outside {Y.shape[0]} samples")
    win = Y[n_start:n_stop]
    factors, _kept = decimation_plan(win.shape[0], dt, f_max)
    Yd = decimate_channels(win, factors) if factors else win.astype(np.float64 if np.isrealobj(win) else np.complex128)
    D = int(np.prod(factors)) if factors else 1
    pen = multichannel_pencil(Yd)
    lam_dec = pen.lam.astype(np.complex128)
    n_guard = 0
    if NYQUIST_GUARD is not None and D > 1:
        keep = np.abs(np.angle(lam_dec)) <= float(NYQUIST_GUARD) * np.pi
        n_guard = int(np.sum(~keep))
        lam_dec = lam_dec[keep]
    s = np.log(lam_dec) / (D * float(dt))
    c = fit_residues(win, s, dt)
    return Model(s=s, c=c, n_ref=n_start, dt=float(dt), factors=factors, D=D,
                 n_window=win.shape[0], n_decimated=Yd.shape[0], pencil=pen,
                 notes={"nyquist_guard": NYQUIST_GUARD, "n_dropped_by_guard": n_guard})


def holdout_residual(Y, dt, n_start, n_split, n_stop, *, f_max=F_MAX_DECIMATION_HZ):
    """Fit on ``[n_start, n_split)``, predict ``[n_split, n_stop)``.

    Returns ``(rel_rms (C,), model)``: RMS of (prediction - data) over RMS of
    the data on the held-out samples, per channel.
    """
    Y = np.asarray(Y)
    if Y.ndim == 1:
        Y = Y[:, None]
    model = identify(Y, dt, n_start, n_split, f_max=f_max)
    n = np.arange(n_split, n_stop)
    pred = model.predict(n)
    data = Y[n_split:n_stop]
    num = np.sqrt(np.mean(np.abs(pred - data) ** 2, axis=0))
    den = np.sqrt(np.mean(np.abs(data) ** 2, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(den > 0, num / den, np.inf)
    return rel, model


def truncation_indices(n_record, holdout_fraction=0.9):
    """Sample indices for a record of ``n_record`` samples (0..n_record-1).

    Window ``[T_c/2, T_c]`` -> ``[round(n_record/2), n_record)``; hold-out
    split at ``round(0.9 * n_record)``. Returned as a dict.
    """
    n_record = int(n_record)
    return {
        "n_record": n_record,
        "n_last": n_record - 1,
        "n_start": int(round(0.5 * n_record)),
        "n_split": int(round(holdout_fraction * n_record)),
        "n_stop": n_record,
    }
