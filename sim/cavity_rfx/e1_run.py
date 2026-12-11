"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e1_scene  # noqa: E402
from e1_completion import plain_dft  # noqa: E402

DECLARATION = ('')


PERIODS_DEFAULT = 250.0
F_LO_HZ, F_STEP_HZ, N_FREQS = 1.5e9, 1.0e7, 201
W0_ACC_REL_BAR = 1e-5
W0_S11_BAR = 1e-5

METHOD_CHANNELS = ("V_port", "I") + tuple(n for n, _c in e1_scene.FIELD_PROBES)


def sparam_freqs():
    """1.5-3.5 GHz, 10 MHz: exact multiples of 10 MHz in float64."""
    return F_LO_HZ + F_STEP_HZ * np.arange(N_FREQS, dtype=np.float64)


def _git_head(repo):
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def rfx_convention_dfts(series, dt, freqs, *, half_step, chunk=4096):
    """DFT of ``series (n, C)`` with rfx's wire-port kernel, summed in float64.

    The kernel is built with the expressions of rfx's scan body (see module
    docstring), jitted, on JAX's default device.
    """
    import jax
    import jax.numpy as jnp
    from rfx.core.dft_utils import half_step_current_phase

    series = np.asarray(series, dtype=np.float64)
    if series.ndim == 1:
        series = series[:, None]
    n = series.shape[0]
    sp_freqs = jnp.asarray(np.asarray(freqs, dtype=np.float64), dtype=jnp.float32)
    dt = float(dt)

    @jax.jit
    def kernel(steps):
        t = steps.astype(jnp.float32) * dt
        t_f64 = t.astype(jnp.float64)
        phase = jnp.exp(-1j * 2.0 * jnp.pi * sp_freqs.astype(jnp.float64)[None, :]
                        * t_f64[:, None]).astype(jnp.complex64) * dt
        if half_step:
            phase = phase * half_step_current_phase(
                sp_freqs.astype(jnp.float64), dt).astype(jnp.complex64)[None, :]
        return phase

    acc = np.zeros((len(freqs), series.shape[1]), dtype=np.complex128)
    with warnings.catch_warnings():
        # float64 requests are float32 without jax_enable_x64: that is rfx's
        # own behaviour here, and the point is to reproduce it.
        warnings.simplefilter("ignore")
        for n0 in range(0, n, chunk):
            n1 = min(n0 + chunk, n)
            ker = np.asarray(kernel(jnp.arange(n0, n1, dtype=jnp.int32)))
            acc += ker.astype(np.complex128).T @ series[n0:n1].astype(np.complex128)
    return acc


def emulate_rfx_accumulators(ez_cells32, h4_32, meta, dt, freqs):
    """rfx's wire-port accumulation, re-run on the saved float32 samples.

    ``ez_cells32 (n, n_live)``: Ez on the port's live edges, in live-cell
    order; ``h4_32 (n, 4)``: ``Hy[m], Hy[m-x], Hx[m], Hx[m-y]``. The scan body
    below is the wire block of ``rfx.nonuniform._build_nu_scan`` with the
    field reads replaced by these samples; the metric objects are the run's
    own (``meta`` slots 9-14), so their dtypes are the ones rfx multiplied by.
    Returns ``(v_dft, i_dft, v_port_dft)`` as complex128 copies of the
    complex64 carries.
    """
    import jax
    import jax.numpy as jnp
    from rfx.core.dft_utils import half_step_current_phase as _half_i_phase

    (mi, mj, mk, comp, _z0, dxi, dyj, _excite, _dir, dual_xi, dual_yj,
     dz_local, _dual_zk, live_cells, d_par_cells) = meta
    if comp != "ez":
        raise ValueError(f"emulation written for an ez port, got {comp!r}")
    k_mid = [tuple(int(v) for v in c) for c in live_cells].index((int(mi), int(mj), int(mk)))
    sp_freqs = jnp.asarray(np.asarray(freqs, dtype=np.float64), dtype=jnp.float32)
    nf = int(sp_freqs.shape[0])
    dt = float(dt)

    def step_fn(carry, xs):
        step_idx, e, h = xs
        v_dft, i_dft, v_port_dft = carry
        v = -e[k_mid] * dz_local
        v_port = -sum(e[c] * dp for c, dp in enumerate(d_par_cells))
        # wire_port_current, ez branch: (Hy[m] - Hy[m-x]) * dual_y
        #                               - (Hx[m] - Hx[m-y]) * dual_x
        i_val = (h[0] - h[1]) * dual_yj - (h[2] - h[3]) * dual_xi
        t = step_idx.astype(jnp.float32) * dt
        t_f64 = t.astype(jnp.float64) if hasattr(t, "astype") else jnp.float64(t)
        phase = jnp.exp(-1j * 2.0 * jnp.pi * sp_freqs.astype(jnp.float64) * t_f64).astype(jnp.complex64) * dt
        i_phase = phase * _half_i_phase(sp_freqs.astype(jnp.float64), dt).astype(jnp.complex64)
        return (v_dft + v * phase, i_dft + i_val * i_phase,
                v_port_dft + v_port * phase), None

    init = tuple(jnp.zeros(nf, dtype=jnp.complex64) for _ in range(3))
    n = ez_cells32.shape[0]
    xs = (jnp.arange(n, dtype=jnp.int32),
          jnp.asarray(np.asarray(ez_cells32, dtype=np.float32)),
          jnp.asarray(np.asarray(h4_32, dtype=np.float32)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final, _ = jax.jit(lambda c, x: jax.lax.scan(step_fn, c, x))(init, xs)
    return tuple(np.asarray(a).astype(np.complex128) for a in final)


def _rel_per_bin(mine, ref):
    ref = np.asarray(ref, dtype=np.complex128)
    return np.abs(np.asarray(mine) - ref) / np.maximum(np.abs(ref), 1e-300)


def _envelope_db(y):
    """End-of-record envelope against the peak, the tutorial's witness shape:
    max |y| over the last 5 % of the record over max |y|, in dB."""
    e = np.abs(np.asarray(y))
    if e.size == 0 or e.max() <= 0:
        return None
    return float(20.0 * np.log10(max(e[int(e.size * 0.95):].max(), 1e-300) / e.max()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--periods", type=float, default=PERIODS_DEFAULT)
    ap.add_argument("--smoke-steps", type=int, default=None)
    ap.add_argument("--w0-gate", choices=("emulated", "float64"), default="emulated")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    import jax
    import rfx

    t_start = time.time()
    rec = {
        "kind": "acc_E1_run", "declaration": DECLARATION,
        "status": "started",
        "rfx_file": str(Path(rfx.__file__).resolve()),
        "commit": _git_head(e1_scene.REPO_ROOT),
        "jax_version": jax.__version__,
        "jax_devices": [str(d) for d in jax.devices()],
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "host": platform.node(),
        "argv": list(sys.argv),
    }
    print(f"rfx from {rec['rfx_file']}; jax {jax.__version__} on {rec['jax_devices']}; "
          f"x64={rec['jax_enable_x64']}", flush=True)

    sim, info = e1_scene.build_e1_scene(quiet=False)
    e1_scene.print_realized(info)
    rec["scene"] = info
    grid = sim._build_nonuniform_grid()
    dt = float(grid.dt)
    freqs = sparam_freqs()
    f_max = float(sim._freq_max)

    n_formula = int(sim._nu_n_steps(args.periods))
    rec["periods"] = float(args.periods)
    rec["n_steps_formula"] = {
        "rule": "Simulation._nu_n_steps(P) = ceil(P / (freq_max * dt))",
        "periods": float(args.periods), "freq_max_hz": f_max, "dt_s": dt,
        "n_steps": n_formula, "record_s": n_formula * dt,
    }
    n_250 = int(sim._nu_n_steps(PERIODS_DEFAULT))
    cells = int(info["grid"]["cells_padded"])
    rec["estimate_250_periods"] = {
        "n_steps": n_250, "record_s": n_250 * dt,
        "cell_updates": float(cells) * n_250,
    }
    print(f"step count for {args.periods:g} periods of {f_max / 1e9:g} GHz: "
          f"{n_formula} steps ({n_formula * dt * 1e9:.4f} ns); 250 periods = {n_250} "
          f"steps, {cells:,} cells x {n_250} = {cells * n_250:.3e} cell-updates",
          flush=True)

    smoke = args.smoke_steps is not None
    n_expected = int(args.smoke_steps) if smoke else n_formula
    rec["smoke"] = bool(smoke)

    # ---- the run -------------------------------------------------------
    run_kw = dict(compute_s_params=True, s_param_freqs=freqs)
    if smoke:
        run_kw["n_steps"] = n_expected
    else:
        run_kw["num_periods"] = float(args.periods)
    t_run = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        result = sim.run(**run_kw)
        ts = np.asarray(result.time_series, dtype=np.float64)
    rec["run_wall_s"] = time.time() - t_run
    rec["run_warnings"] = [f"{w.category.__name__}: {w.message}" for w in wl]
    print(f"run: {rec['run_wall_s']:.1f} s wall (compile + {n_expected} steps)", flush=True)
    print(f"run() emitted {len(wl)} warning(s), quoted verbatim:")
    for w in rec["run_warnings"]:
        print(f"  | {w}")

    n_probes = len(info["channels"])
    if ts.shape != (n_expected, n_probes):
        raise RuntimeError(f"time series shape {ts.shape}, expected ({n_expected}, {n_probes})")
    rec["n_steps"] = int(ts.shape[0])
    rec["record_s"] = ts.shape[0] * dt
    rec["rfx_settling_db"] = (None if getattr(result, "settling_db", None) is None
                              else float(result.settling_db))

    # ---- the port as the run realized it --------------------------------
    if not result.wire_port_sparams or len(result.wire_port_sparams) != 1:
        raise RuntimeError("expected exactly one wire port in Result.wire_port_sparams")
    meta, accs = result.wire_port_sparams[0]
    mid = tuple(int(v) for v in meta[0:3])
    live = [tuple(int(v) for v in c) for c in meta[13]]
    d_par = [float(v) for v in meta[14]]
    dual_x, dual_y = float(meta[9]), float(meta[10])
    dz_mid, dual_z = float(meta[11]), float(meta[12])
    z0, excite = float(meta[4]), bool(meta[7])
    pred_cells = [tuple(c) for c in info["port"]["predicted_cells"]]
    pred_mid = tuple(info["port"]["predicted_mid"])
    port_check = {
        "run_mid": list(mid), "predicted_mid": list(pred_mid),
        "run_live_cells": [list(c) for c in live],
        "predicted_cells": [list(c) for c in pred_cells],
        "n_live": len(live), "d_par_m": d_par, "dual_x_m": dual_x,
        "dual_y_m": dual_y, "dz_mid_m": dz_mid, "dual_z_m": dual_z,
        "z0_ohm": z0, "excite": excite, "component": str(meta[3]),
    }
    rec["port_realized"] = port_check
    if mid != pred_mid or live != pred_cells or str(meta[3]) != "ez" or not excite:
        rec["status"] = "port_mismatch"
        _write(args.out, rec, None)
        raise RuntimeError(f"run's wire port differs from the prediction: {port_check}")
    print(f"wire port realized: {len(live)} live Ez edges {live}, Ampere loop at {mid}, "
          f"dz per edge {[round(v * 1e6, 3) for v in d_par]} um, Z0 = {z0} ohm")

    names = [ch["name"] for ch in info["channels"]]
    col = {n: i for i, n in enumerate(names)}
    ez_cells = [ts[:, col[f"port_ez_cell{n}"]] for n in range(len(live))]
    v_port = -sum(e * dp for e, dp in zip(ez_cells, d_par))
    k_mid = live.index(mid)
    v_mid = -ez_cells[k_mid] * dz_mid
    i_port = ((ts[:, col["port_hy_m"]] - ts[:, col["port_hy_m_minus_x"]]) * dual_y
              - (ts[:, col["port_hx_m"]] - ts[:, col["port_hx_m_minus_y"]]) * dual_x)

    method_series = np.stack(
        [v_port, i_port] + [ts[:, col[n]] for n, _c in e1_scene.FIELD_PROBES], axis=1)

    # ---- W0 ---------------------------------------------------------------
    acc_v = np.asarray(accs[0]).astype(np.complex128)
    acc_i = np.asarray(accs[1]).astype(np.complex128)
    acc_vinc = np.asarray(accs[2]).astype(np.complex128)
    acc_vport = np.asarray(accs[3]).astype(np.complex128)
    s11_rfx = np.asarray(result.s_params)[0, 0, :].astype(np.complex128)
    freqs_rfx = np.asarray(result.freqs, dtype=np.float64)

    t_w0 = time.time()
    # (1) emulated: rfx's scan-body arithmetic on the saved float32 samples.
    ez32 = np.stack([ts[:, col[f"port_ez_cell{n}"]] for n in range(len(live))], 1)
    h4_32 = np.stack([ts[:, col[k]] for k in ("port_hy_m", "port_hy_m_minus_x",
                                             "port_hx_m", "port_hx_m_minus_y")], 1)
    em_v, em_i, em_vport = emulate_rfx_accumulators(ez32, h4_32, meta, dt, freqs)
    # (2) float64: rfx's kernel, float64 sum over steps.
    rc_v = rfx_convention_dfts(np.stack([v_port, v_mid], 1), dt, freqs, half_step=False)
    rc_i = rfx_convention_dfts(i_port, dt, freqs, half_step=True)[:, 0]
    rc_vport, rc_vmid = rc_v[:, 0], rc_v[:, 1]
    # (3) exact float64 kernel (the analysis' convention).
    half_exact = np.exp(1j * np.pi * freqs * dt)
    ex = plain_dft(np.stack([v_port, v_mid, i_port], 1), dt, freqs)
    ex_vport, ex_vmid, ex_i = ex[:, 0], ex[:, 1], ex[:, 2] * half_exact

    readings = {"emulated": (em_vport, em_i, em_v),
                "float64": (rc_vport, rc_i, rc_vmid),
                "exact_kernel": (ex_vport, ex_i, ex_vmid)}

    def chan(mine, ref):
        r = _rel_per_bin(mine, ref)
        k = int(np.argmax(r))
        return {"max_rel": float(r.max()), "at_freq_hz": float(freqs[k]),
                "median_rel": float(np.median(r))}

    def s11cmp(a):
        d = np.abs(a - s11_rfx)
        return {"max_abs": float(d.max()),
                "max_rel": float((d / np.maximum(np.abs(s11_rfx), 1e-300)).max()),
                "at_freq_hz": float(freqs[int(np.argmax(d))])}

    s11_rfx_accs = e1_scene.rfx_wire_port_s11(acc_vport, acc_i, z0=z0, freqs=freqs,
                                              dt=dt, v_dft=acc_v, meta=meta)
    s11_rfx_accs_min = e1_scene.rfx_wire_port_s11(acc_vport, acc_i, z0=z0, freqs=freqs,
                                                  dt=dt, v_dft=acc_v)
    by_reading = {}
    per_bin = {}
    for name, (vp, ii, vm) in readings.items():
        s11_r = e1_scene.rfx_wire_port_s11(vp, ii, z0=z0, freqs=freqs, dt=dt, v_dft=vm)
        by_reading[name] = {
            "v_port_dft": chan(vp, acc_vport),
            "i_dft": chan(ii, acc_i),
            "v_dft_midpoint": chan(vm, acc_v),
            "s11_vs_result": s11cmp(s11_r),
        }
        per_bin[name] = {"v_port_rel": _rel_per_bin(vp, acc_vport).tolist(),
                         "i_rel": _rel_per_bin(ii, acc_i).tolist()}

    w0 = {
        "bars": {"accumulator_rel_per_bin": W0_ACC_REL_BAR,
                 "s11_abs_per_bin": W0_S11_BAR},
        "gate_reading": args.w0_gate,
        "note_s11_bar": ("the declaration says 'reproduces Result.s_params to "
                         "<= 1e-5' without 'relative'; gated here on the absolute "
                         "difference, relative reported beside it"),
        "note_readings": ("emulated = rfx's scan-body arithmetic (complex64 "
                          "sequential sum) on the saved float32 samples; float64 = "
                          "rfx's kernel, float64 sum; exact_kernel = exp(-j 2 pi f n dt) "
                          "in float64 at the declared bins, float64 sum"),
        # rfx casts s_param_freqs to float32 before accumulating
        # (``sp_freqs = jnp.asarray(s_param_freqs, dtype=jnp.float32)``), so
        # above 2**31 Hz an odd multiple of 10 MHz is accumulated 128 Hz off
        
        
        "result_freqs_minus_declared_max_abs_hz": float(np.max(np.abs(freqs_rfx - freqs))),
        "result_freqs_minus_float32_declared_max_abs_hz": float(np.max(np.abs(
            freqs_rfx - freqs.astype(np.float32).astype(np.float64)))),
        "readings": by_reading,
        "per_bin": per_bin,
        "v_inc_dft_max_abs": float(np.max(np.abs(acc_vinc))),
        "s11_rfx_accumulators_via_call_vs_result": s11cmp(s11_rfx_accs),
        "s11_rfx_accumulators_minimal_meta_vs_run_meta_max_abs":
            float(np.max(np.abs(s11_rfx_accs_min - s11_rfx_accs))),
        "wall_s": time.time() - t_w0,
    }
    g = by_reading[args.w0_gate]
    passed = (
        g["v_port_dft"]["max_rel"] <= W0_ACC_REL_BAR
        and g["i_dft"]["max_rel"] <= W0_ACC_REL_BAR
        and g["s11_vs_result"]["max_abs"] <= W0_S11_BAR
        and w0["s11_rfx_accumulators_via_call_vs_result"]["max_abs"] == 0.0
        and w0["s11_rfx_accumulators_minimal_meta_vs_run_meta_max_abs"] == 0.0
        and w0["result_freqs_minus_float32_declared_max_abs_hz"] == 0.0
    )
    w0["within_declared_bars"] = bool(passed)
    rec["W0"] = w0
    print("W0 (saved series vs rfx's own accumulators, max over the 201 bins):")
    for name, r in by_reading.items():
        tag = " <- gate" if name == args.w0_gate else ""
        print(f"  [{name}]{tag}")
        for k in ("v_port_dft", "i_dft", "v_dft_midpoint"):
            print(f"    {k:<16} max rel {r[k]['max_rel']:.3e} (at "
                  f"{r[k]['at_freq_hz'] / 1e9:.2f} GHz), median {r[k]['median_rel']:.3e}")
        print(f"    S11 via rfx's call vs Result.s_params: max|dS11| "
              f"{r['s11_vs_result']['max_abs']:.3e}, rel {r['s11_vs_result']['max_rel']:.3e}")
    print(f"  rfx's own accumulators through the stand-in call vs Result.s_params: "
          f"max|dS11| {w0['s11_rfx_accumulators_via_call_vs_result']['max_abs']:.3e}; "
          f"minimal-meta vs run-meta call {w0['s11_rfx_accumulators_minimal_meta_vs_run_meta_max_abs']:.3e}")
    print(f"  v_inc accumulator max |.| {w0['v_inc_dft_max_abs']:.3e} (the graded lane never "
          f"fills it); Result.freqs - declared bins: max {w0['result_freqs_minus_declared_max_abs_hz']:.0f} Hz "
          f"(float32 rounding of the bins)")
    print(f"  W0 within the declared bars on the '{args.w0_gate}' reading: {passed}")

    rec["envelope_end_db"] = {n: _envelope_db(method_series[:, i])
                              for i, n in enumerate(METHOD_CHANNELS)}

    arrays = {
        "dt": np.float64(dt),
        "n_steps": np.int64(ts.shape[0]),
        "periods": np.float64(np.nan if smoke else args.periods),
        "freq_max_hz": np.float64(f_max),
        "s_param_freqs": freqs,
        "method_channel_names": np.asarray(METHOD_CHANNELS),
        "method_series": method_series,
        "v_mid_series": v_mid,
        "probe_names": np.asarray(names),
        "time_series_raw": ts,
        "rfx_s11": s11_rfx,
        "rfx_result_freqs": freqs_rfx,
        "rfx_acc_v_dft": acc_v, "rfx_acc_i_dft": acc_i,
        "rfx_acc_vinc_dft": acc_vinc, "rfx_acc_v_port_dft": acc_vport,
        "port_z0_ohm": np.float64(z0), "port_excite": np.bool_(excite),
        "port_mid": np.asarray(mid), "port_live_cells": np.asarray(live),
        "port_d_par_m": np.asarray(d_par), "port_dual_x_m": np.float64(dual_x),
        "port_dual_y_m": np.float64(dual_y), "port_dual_z_m": np.float64(dual_z),
        "port_dz_mid_m": np.float64(dz_mid),
        "i_half_step_exact": half_exact,
        "rfx_convention_v_port_dft": rc_vport, "rfx_convention_i_dft": rc_i,
        "emulated_v_port_dft": em_vport, "emulated_i_dft": em_i,
    }
    rec["status"] = "ok" if passed else "W0_failed"
    rec["wall_s"] = time.time() - t_start
    _write(args.out, rec, arrays)
    print(f"wrote {args.out / 'e1_record.npz'} and {args.out / 'e1_run.json'} "
          f"({rec['wall_s']:.0f} s)")
    return 0 if passed else 2


def _write(out, rec, arrays):
    if arrays is not None:
        np.savez(out / "e1_record.npz", **arrays)
    (out / "e1_run.json").write_text(json.dumps(rec, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
