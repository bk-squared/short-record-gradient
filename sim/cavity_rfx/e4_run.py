"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e4_scene as es  # noqa: E402  (first: puts the repo root on sys.path)

DECLARATION = es.DECLARATION
W0_ACC_REL_BAR = 1e-5
W0_S11_BAR = 1e-5
W0P_BAR = 1e-5
PARAMS = ("theta_1", "theta_2")
FD_H = {"eps": 1.0e-4, "sigma": 0.5}
PARAM_SPEC = {"theta_1": ("eps", "ln eps_r of the fill: eps = eps_base * exp(theta) on every fill cell"),
              "theta_2": ("sigma", "ln sigma of the fill: sigma = sigma_base * exp(theta) on every fill cell")}


def _git_head(repo):
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _maxrss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def _device_peak_bytes():
    try:
        import jax
        st = jax.local_devices()[0].memory_stats() or {}
        return int(st["peak_bytes_in_use"]) if "peak_bytes_in_use" in st else None
    except Exception:  # noqa: BLE001
        return None


def _write(out, rec, arrays):
    if arrays is not None:
        np.savez(out / "e4_record.npz", **arrays)
    (out / "e4_run.json").write_text(json.dumps(rec, indent=2, default=str))


def _channels(ts, names, pm):
    import e4_method as em

    return em.method_channels(ts, names, pm["live"], pm["d_par"], pm["mid"], pm["dz_mid"],
                              pm["dual_x"], pm["dual_y"], es.FIELD_PROBE_NAMES)


def w0_forward(ts, names, pm, meta, accs, result, dt, freqs):
    """E1's W0 on the forward pass (``e1_run``'s helpers, E1's bars and gate)."""
    import e1_run
    import e1_scene
    from e1_completion import plain_dft

    col = {n: i for i, n in enumerate(names)}
    live = pm["live"]
    ms, v_mid = _channels(ts, names, pm)
    v_port, i_port = ms[:, 0], ms[:, 1]
    acc_v = np.asarray(accs[0]).astype(np.complex128)
    acc_i = np.asarray(accs[1]).astype(np.complex128)
    acc_vinc = np.asarray(accs[2]).astype(np.complex128)
    acc_vport = np.asarray(accs[3]).astype(np.complex128)
    s11_rfx = np.asarray(result.s_params)[0, 0, :].astype(np.complex128)
    freqs_rfx = np.asarray(result.freqs, dtype=np.float64)
    z0 = pm["z0"]

    ez32 = np.stack([ts[:, col[f"port_ez_cell{n}"]] for n in range(len(live))], 1)
    h4_32 = np.stack([ts[:, col[k]] for k in ("port_hy_m", "port_hy_m_minus_x",
                                             "port_hx_m", "port_hx_m_minus_y")], 1)
    em_v, em_i, em_vport = e1_run.emulate_rfx_accumulators(ez32, h4_32, meta, dt, freqs)
    rc_v = e1_run.rfx_convention_dfts(np.stack([v_port, v_mid], 1), dt, freqs, half_step=False)
    rc_i = e1_run.rfx_convention_dfts(i_port, dt, freqs, half_step=True)[:, 0]
    half_exact = np.exp(1j * np.pi * freqs * dt)
    ex = plain_dft(np.stack([v_port, v_mid, i_port], 1), dt, freqs)
    readings = {"emulated": (em_vport, em_i, em_v),
                "float64": (rc_v[:, 0], rc_i, rc_v[:, 1]),
                "exact_kernel": (ex[:, 0], ex[:, 2] * half_exact, ex[:, 1])}

    def chan(mine, ref):
        r = e1_run._rel_per_bin(mine, ref)
        k = int(np.argmax(r))
        return {"max_rel": float(r.max()), "at_freq_hz": float(freqs[k]),
                "median_rel": float(np.median(r))}

    def s11cmp(a):
        d = np.abs(a - s11_rfx)
        return {"max_abs": float(d.max()),
                "max_rel": float((d / np.maximum(np.abs(s11_rfx), 1e-300)).max()),
                "at_freq_hz": float(freqs[int(np.argmax(d))])}

    s11_accs = e1_scene.rfx_wire_port_s11(acc_vport, acc_i, z0=z0, freqs=freqs, dt=dt,
                                          v_dft=acc_v, meta=meta)
    s11_accs_min = e1_scene.rfx_wire_port_s11(acc_vport, acc_i, z0=z0, freqs=freqs, dt=dt,
                                              v_dft=acc_v)
    by = {}
    for name, (vp, ii, vm) in readings.items():
        s11_r = e1_scene.rfx_wire_port_s11(vp, ii, z0=z0, freqs=freqs, dt=dt, v_dft=vm)
        by[name] = {"v_port_dft": chan(vp, acc_vport), "i_dft": chan(ii, acc_i),
                    "v_dft_midpoint": chan(vm, acc_v), "s11_vs_result": s11cmp(s11_r)}
    w0 = {
        "bars": {"accumulator_rel_per_bin": W0_ACC_REL_BAR, "s11_abs_per_bin": W0_S11_BAR},
        "gate_reading": "emulated",
        "readings": by,
        "s11_rfx_accumulators_via_call_vs_result": s11cmp(s11_accs),
        "s11_rfx_accumulators_minimal_meta_vs_run_meta_max_abs":
            float(np.max(np.abs(s11_accs_min - s11_accs))),
        "result_freqs_minus_declared_max_abs_hz": float(np.max(np.abs(freqs_rfx - freqs))),
        "result_freqs_minus_float32_declared_max_abs_hz": float(np.max(np.abs(
            freqs_rfx - freqs.astype(np.float32).astype(np.float64)))),
        "v_inc_dft_max_abs": float(np.max(np.abs(acc_vinc))),
    }
    g = by["emulated"]
    w0["within_declared_bars"] = bool(
        g["v_port_dft"]["max_rel"] <= W0_ACC_REL_BAR and g["i_dft"]["max_rel"] <= W0_ACC_REL_BAR
        and g["s11_vs_result"]["max_abs"] <= W0_S11_BAR
        and w0["s11_rfx_accumulators_via_call_vs_result"]["max_abs"] == 0.0
        and w0["s11_rfx_accumulators_minimal_meta_vs_run_meta_max_abs"] == 0.0
        and w0["result_freqs_minus_float32_declared_max_abs_hz"] == 0.0)
    extra = {"rfx_s11": s11_rfx, "rfx_result_freqs": freqs_rfx, "rfx_acc_v_dft": acc_v,
             "rfx_acc_i_dft": acc_i, "rfx_acc_vinc_dft": acc_vinc, "rfx_acc_v_port_dft": acc_vport,
             "emulated_v_port_dft": em_vport, "emulated_i_dft": em_i}
    return w0, ms, v_mid, extra


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q-d", type=float, required=True, choices=es.Q_D_BOARDS)
    ap.add_argument("--record-tau-d", type=float, default=es.RECORD_TAU_D,
                    help="record length in dielectric decay times (default %(default)g, use 17 for the added cavities)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke-steps", type=int, default=None)
    ap.add_argument("--fd-check", action="store_true")
    ap.add_argument("--warm-timing", action="store_true")
    args = ap.parse_args(argv)
    if not np.isfinite(args.record_tau_d) or args.record_tau_d <= 0:
        ap.error("--record-tau-d must be positive and finite")
    args.out.mkdir(parents=True, exist_ok=True)

    import e1_run
    import e2_run
    import jax
    import jax.numpy as jnp
    import rfx

    t_start = time.time()
    rec = {
        "kind": "acc_E4_run", "declaration": DECLARATION, "status": "started",
        "rfx_file": str(Path(rfx.__file__).resolve()), "commit": _git_head(es.REPO_ROOT),
        "jax_version": jax.__version__, "jax_devices": [str(d) for d in jax.devices()],
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "host": platform.node(), "argv": list(sys.argv),
    }
    print(f"rfx from {rec['rfx_file']}; jax {jax.__version__} on {rec['jax_devices']}; "
          f"x64={rec['jax_enable_x64']}", flush=True)

    t0 = time.time()
    sim, info = es.build_e4_scene(args.q_d, quiet=True, measure_walls=True, record_tau_d=args.record_tau_d)
    rec["scene_build_wall_s"] = time.time() - t0
    es.print_realized(info)
    rec["scene"] = info
    grid = sim._build_nonuniform_grid()
    dt = float(grid.dt)
    freqs = es.sparam_freqs()
    names = [ch["name"] for ch in info["channels"]]
    n_R = info["record_R_steps"]
    smoke = args.smoke_steps is not None
    n_steps = int(args.smoke_steps) if smoke else n_R
    rec.update({"smoke": smoke, "n_steps": n_steps, "record_s": n_steps * dt,
                "record_rule": {"R_s": info["record_R_s"], "tau_d_s": es.tau_d(args.q_d),
                                "rule": f"n = ceil({args.record_tau_d:g} tau_d / dt)", "n_R": n_R}})
    print(f"{n_steps} steps ({n_steps * dt * 1e9:.3f} ns){' [SMOKE]' if smoke else ''}; "
          f"R = {args.record_tau_d:g} tau_d = {n_R} steps", flush=True)
    walls_ok = info["walls"]["all_walls_exact_on_whole_face"] and not info["walls"]["departures_from_declared"]
    if not walls_ok:
        print("!" * 70 + "\nWALLS: a PEC face is not realized where drawn (recorded; the lead judges)\n"
              + "!" * 70, flush=True)

    # ---- 1. forward --------------------------------------------------------
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        result = sim.run(n_steps=n_steps, compute_s_params=True, s_param_freqs=freqs)
        ts = np.asarray(jax.block_until_ready(result.time_series), dtype=np.float64)
    rec["forward"] = {"wall_s": time.time() - t0, "s_per_step_incl_compile": (time.time() - t0) / n_steps,
                      "peak_device_bytes": _device_peak_bytes(), "max_rss_bytes": _maxrss_bytes(),
                      "warnings": sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in wl})}
    print(f"forward: {rec['forward']['wall_s']:.1f} s wall (compile + {n_steps} steps); "
          f"{len(rec['forward']['warnings'])} distinct warning(s), quoted verbatim:", flush=True)
    for w in rec["forward"]["warnings"]:
        print(f"  | {w}")
    if args.warm_timing:
        t0 = time.time()
        r2 = sim.run(n_steps=n_steps, compute_s_params=True, s_param_freqs=freqs)
        jax.block_until_ready(r2.time_series)
        rec["forward"]["warm_wall_s"] = time.time() - t0
        rec["forward"]["warm_s_per_step"] = rec["forward"]["warm_wall_s"] / n_steps
        rec["forward"]["warm_repeat_bit_identical"] = bool(np.array_equal(
            np.asarray(r2.time_series, dtype=np.float64), ts))
        print(f"forward (warm repeat): {rec['forward']['warm_wall_s']:.1f} s = "
              f"{rec['forward']['warm_s_per_step'] * 1e6:.1f} us/step; bit-identical "
              f"{rec['forward']['warm_repeat_bit_identical']}", flush=True)
    if ts.shape != (n_steps, len(names)):
        raise RuntimeError(f"time series {ts.shape}, expected ({n_steps}, {len(names)})")
    rec["rfx_settling_db"] = (None if getattr(result, "settling_db", None) is None
                              else float(result.settling_db))

    if not result.wire_port_sparams or len(result.wire_port_sparams) != 1:
        raise RuntimeError("expected exactly one wire port in Result.wire_port_sparams")
    meta, accs = result.wire_port_sparams[0]
    pm = e2_run.port_meta(meta)
    pred_cells = [tuple(c) for c in info["port"]["predicted_cells"]]
    rec["port_realized"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in pm.items()}
    rec["port_realized"]["predicted_cells"] = [list(c) for c in pred_cells]
    if (pm["mid"] != tuple(info["port"]["predicted_mid"]) or pm["live"] != pred_cells
            or pm["component"] != "ez" or not pm["excite"]):
        rec["status"] = "port_mismatch"
        _write(args.out, rec, None)
        raise RuntimeError(f"the run's wire port differs from the prediction: {pm}")
    print(f"wire port realized: {len(pm['live'])} live Ez edges {pm['live']}, Ampere loop at "
          f"{pm['mid']}, dz per edge {[round(v * 1e6, 3) for v in pm['d_par']]} um, Z0 {pm['z0']} ohm",
          flush=True)

    t0 = time.time()
    w0, ms_fwd, v_mid, extra = w0_forward(ts, names, pm, meta, accs, result, dt, freqs)
    w0["wall_s"] = time.time() - t0
    rec["W0"] = w0
    print("W0 (saved V, I vs rfx's own accumulators, max over the 251 bins):")
    for name, r in w0["readings"].items():
        print(f"  [{name}]{' <- gate' if name == 'emulated' else ''} V_port rel "
              f"{r['v_port_dft']['max_rel']:.3e}, I rel {r['i_dft']['max_rel']:.3e}, S11 via rfx's "
              f"call vs Result {r['s11_vs_result']['max_abs']:.3e}")
    print(f"  rfx's accumulators through the call vs Result: "
          f"{w0['s11_rfx_accumulators_via_call_vs_result']['max_abs']:.3e}; Result.freqs vs "
          f"float32 bins {w0['result_freqs_minus_float32_declared_max_abs_hz']:.0f} Hz -> "
          f"within bars: {w0['within_declared_bars']}", flush=True)
    rec["envelope_end_db_forward"] = {n: e1_run._envelope_db(ms_fwd[:, i])
                                      for i, n in enumerate(es.METHOD_CHANNELS)}

    arrays = {
        "dt": np.float64(dt), "n_steps": np.int64(n_steps), "smoke": np.bool_(smoke),
        "q_d": np.float64(args.q_d), "tau_d_s": np.float64(es.tau_d(args.q_d)),
        "record_R_s": np.float64(info["record_R_s"]), "n_R": np.int64(n_R),
        "freq_max_hz": np.float64(sim._freq_max), "s_param_freqs": freqs,
        "band_hz": np.asarray(es.BAND_HZ),
        "method_channel_names": np.asarray(es.METHOD_CHANNELS),
        "probe_names": np.asarray(names),
        "forward_method_series": ms_fwd, "forward_v_mid": v_mid,
        "forward_raw": ts.astype(np.float32),
        "port_z0_ohm": np.float64(pm["z0"]), "port_mid": np.asarray(pm["mid"]),
        "port_live_cells": np.asarray(pm["live"]), "port_d_par_m": np.asarray(pm["d_par"]),
        "port_dual_x_m": np.float64(pm["dual_x"]), "port_dual_y_m": np.float64(pm["dual_y"]),
        "port_dz_mid_m": np.float64(pm["dz_mid"]),
        "param_names": np.asarray(PARAMS),
        "param_definitions": np.asarray([PARAM_SPEC[p][1] for p in PARAMS]),
        "closed_form_tm_hz_names": np.asarray(list(info["closed_form_hz"]["tm_mn0"])),
        "closed_form_tm_hz": np.asarray(list(info["closed_form_hz"]["tm_mn0"].values())),
    }
    arrays.update(extra)
    _write(args.out, rec, arrays)

    # ---- 2./3. one jvp per parameter ----------------------------------------
    eps_b, sig_b, fill, fill_info = es.fill_realized(sim, grid)
    rec["parameters"] = {p: {"array": PARAM_SPEC[p][0], "definition": PARAM_SPEC[p][1],
                             "mask_n_cells": int(fill.sum())} for p in PARAMS}
    rec["fill_realized"] = fill_info
    if not (fill_info["sigma_positive_equals_fill"] and min(fill_info["sigma_values_on_fill_S_per_m"]) > 0):
        raise RuntimeError("the fill's sigma is not a positive array on exactly the fill cells: "
                           f"{fill_info}")
    e0, s0 = jnp.asarray(eps_b), jnp.asarray(sig_b)
    mask = jnp.asarray(fill)
    rec["jvp"] = {}
    prim_first = None
    for p in PARAMS:
        which = PARAM_SPEC[p][0]
        meta_box = []
        f = e2_run.make_observables(sim, n_steps, freqs, e0, s0, mask, which, meta_box)
        print(f"--- jvp {p} ({which} of the fill, {int(fill.sum())} cells) over {n_steps} steps ---",
              flush=True)
        t0 = time.time()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            prim, tan = jax.jvp(f, (jnp.float32(0.0),), (jnp.float32(1.0),))
            prim = jax.block_until_ready(prim)
            tan = jax.block_until_ready(tan)
        wall = time.time() - t0
        ts_p, s11_p, accv_p, acci_p = (np.asarray(a) for a in prim)
        dts, ds11, daccv, dacci = (np.asarray(a) for a in tan)
        pm_j = e2_run.port_meta(meta_box[-1][0])
        if pm_j != pm:
            raise RuntimeError(f"jvp {p} realized different port metadata: {pm_j} vs {pm}")
        ms_p, _ = _channels(ts_p.astype(np.float64), names, pm)
        dms, _ = _channels(dts.astype(np.float64), names, pm)
        w0p = {nm: float(np.max(np.abs(ms_p[:, c] - ms_fwd[:, c])) / np.max(np.abs(ms_fwd[:, c])))
               for c, nm in enumerate(es.METHOD_CHANNELS)}
        row = {
            "which": which, "jvp_wall_s": wall, "s_per_step_incl_compile": wall / n_steps,
            "peak_device_bytes": _device_peak_bytes(), "max_rss_bytes": _maxrss_bytes(),
            "warnings": sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in wl}),
            "tangent_all_finite": bool(np.all(np.isfinite(dts))),
            "tangent_nonzero": bool(np.any(dts != 0.0)),
            "tangent_rel_norm_per_channel": {
                nm: float(np.linalg.norm(dms[:, c]) / max(np.linalg.norm(ms_p[:, c]), 1e-300))
                for c, nm in enumerate(es.METHOD_CHANNELS)},
            "W0_prime": {"bar": W0P_BAR, "rel_to_peak_per_channel": w0p,
                         "worst": max(w0p.values()), "within_bar": bool(max(w0p.values()) <= W0P_BAR),
                         "rfx_s11_vs_forward_max_abs": float(np.max(np.abs(
                             s11_p.astype(np.complex128) - extra["rfx_s11"])))},
        }
        if prim_first is None:
            prim_first = ts_p
        else:
            row["primal_bit_identical_to_theta_1"] = bool(np.array_equal(ts_p, prim_first))
        rec["jvp"][p] = row
        print(f"  jvp {p}: {wall:.1f} s wall ({wall / n_steps * 1e6:.1f} us/step incl. compile); "
              f"device peak {row['peak_device_bytes']}; host max RSS {row['max_rss_bytes'] / 1e9:.2f} GB; "
              f"tangent finite {row['tangent_all_finite']}, nonzero {row['tangent_nonzero']}; W0' worst "
              f"{row['W0_prime']['worst']:.3e} (bar {W0P_BAR}, reported)", flush=True)
        arrays.update({
            f"primal_series__{p}": ms_p, f"tangent_series__{p}": dms,
            f"primal_raw__{p}": ts_p.astype(np.float32), f"tangent_raw__{p}": dts.astype(np.float32),
            f"rfx_s11_primal__{p}": s11_p.astype(np.complex128),
            f"rfx_s11_tangent__{p}": ds11.astype(np.complex128),
            f"rfx_acc_v_port_tangent__{p}": daccv.astype(np.complex128),
            f"rfx_acc_i_tangent__{p}": dacci.astype(np.complex128),
            f"jvp_wall_s__{p}": np.float64(wall),
        })
        _write(args.out, rec, None)
    rec["jvp_primals_bit_identical"] = bool(rec["jvp"][PARAMS[1]].get("primal_bit_identical_to_theta_1"))
    arrays["jvp_primals_bit_identical"] = np.bool_(rec["jvp_primals_bit_identical"])

    # ---- central difference through the solver (smoke scale) ----------------
    if args.fd_check:
        rec["fd_check"] = {"steps": FD_H, "richardson": "(4 D(h/2) - D(h)) / 3"}
        for p in PARAMS:
            which = PARAM_SPEC[p][0]
            h = FD_H[which]
            t0 = time.time()
            diffs = {}
            for hh in (h, h / 2.0):
                outs = []
                for mult in (1.0 + hh, 1.0 - hh):
                    e, s = e2_run.overrides(e0, s0, mask, which, jnp.float32(mult))
                    ts_m, s11_m = e2_run.run_concrete(sim, n_steps, freqs, e, s)
                    outs.append((_channels(ts_m, names, pm)[0], s11_m))
                (mp, sp), (mm, smm) = outs
                diffs[hh] = ((mp - mm) / (2.0 * hh), (sp - smm) / (2.0 * hh))
            rich = tuple((4.0 * a - b) / 3.0 for a, b in zip(diffs[h / 2.0], diffs[h]))
            tan_ch = arrays[f"tangent_series__{p}"]
            tan_s11 = arrays[f"rfx_s11_tangent__{p}"]

            def rel(fd, fd_s11):
                per = {nm: float(np.max(np.abs(fd[:, c] - tan_ch[:, c]))
                                 / max(np.max(np.abs(tan_ch[:, c])), 1e-300))
                       for c, nm in enumerate(es.METHOD_CHANNELS)}
                return {"per_channel": per, "worst_channel": max(per.values()),
                        "rfx_s11": float(np.max(np.abs(fd_s11 - tan_s11))
                                         / max(np.max(np.abs(tan_s11)), 1e-300))}

            rec["fd_check"][p] = {"h_multiplier": h, "wall_s": time.time() - t0,
                                  "h": rel(*diffs[h]), "h_over_2": rel(*diffs[h / 2.0]),
                                  "richardson": rel(*rich)}
            r = rec["fd_check"][p]
            print(f"  FD check {p} (1 +- {h:g}): max|FD - jvp|/max|jvp|, worst channel: h "
                  f"{r['h']['worst_channel']:.2e}, h/2 {r['h_over_2']['worst_channel']:.2e}, "
                  f"Richardson {r['richardson']['worst_channel']:.2e}; rfx S11 (Richardson) "
                  f"{r['richardson']['rfx_s11']:.2e}", flush=True)
        _write(args.out, rec, None)

    bad = [p for p in PARAMS if not (rec["jvp"][p]["tangent_all_finite"] and rec["jvp"][p]["tangent_nonzero"])]
    rec["status"] = ("ok" if (w0["within_declared_bars"] and not bad) else
                     ("W0_failed" if not w0["within_declared_bars"] else f"tangent_zero_or_nonfinite: {bad}"))
    rec["wall_s"] = time.time() - t_start
    _write(args.out, rec, arrays)
    print(f"wrote {args.out / 'e4_record.npz'} and {args.out / 'e4_run.json'} ({rec['wall_s']:.0f} s); "
          f"status {rec['status']}", flush=True)
    if bad:
        return 6
    return 0 if w0["within_declared_bars"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
