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

import e1_scene  # noqa: E402
import e2_gradient as eg  # noqa: E402
from e1_run import PERIODS_DEFAULT, sparam_freqs  # noqa: E402

DECLARATION = ('')

W0P_BAR = 1.0e-5
FD_H = {"eps": 1.0e-2, "sigma": 0.5}
PARAMS = ("theta_1", "theta_2")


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


# ---------------------------------------------------------------------------
# The parameters
# ---------------------------------------------------------------------------

def base_materials_and_masks(sim, grid, info):
    """Simulation input or post-processing routine."""
    from rfx.runners.nonuniform import assemble_materials_nu

    materials, debye, lorentz, _pec = assemble_materials_nu(
        sim, grid, sheet_specs=[], pec_sheets=[], pec_wires=[])
    if debye is not None or lorentz is not None:
        raise RuntimeError("the board has a dispersive material; the override route "
                           "written here assumes none")
    eps = np.asarray(materials.eps_r)
    sigma = np.asarray(materials.sigma)
    sub = eps > 1.0 + 1e-6
    sig_pos = sigma > 0.0
    xl, yl, zl = e1_scene._node_lines(grid)
    c = info["tutorial_constants"]
    cx = info["centre_xy_m"]

    ii, jj, kk = np.where(sub)
    span = {
        "i": [int(ii.min()), int(ii.max())], "j": [int(jj.min()), int(jj.max())],
        "k": [int(kk.min()), int(kk.max())],
        "x_m": [float(xl[ii.min()]), float(xl[ii.max() + 1])],
        "y_m": [float(yl[jj.min()]), float(yl[jj.max() + 1])],
        "z_m": [float(zl[kk.min()]), float(zl[kk.max() + 1])],
    }
    declared = {"x_m": [cx - c["GP_SIZE"] / 2, cx + c["GP_SIZE"] / 2],
                "y_m": [cx - c["GP_SIZE"] / 2, cx + c["GP_SIZE"] / 2],
                "z_m": [info["z_gnd_m"], info["z_patch_m"]]}
    n_box = (int(ii.max() - ii.min() + 1) * int(jj.max() - jj.min() + 1)
             * int(kk.max() - kk.min() + 1))

    
    # patch and on the side of the patch centre away from the feed (the feed
    # sits at cx + FEED_OFFSET_X, FEED_OFFSET_X < 0, so "away" is x > cx).
    xc = 0.5 * (xl[:-1] + xl[1:])
    yc = 0.5 * (yl[:-1] + yl[1:])
    xc = np.concatenate([xc, [xl[-1]]])[: eps.shape[0]]
    yc = np.concatenate([yc, [yl[-1]]])[: eps.shape[1]]
    under = (np.abs(xc - cx)[:, None, None] <= c["PATCH_W"] / 2) & \
            (np.abs(yc - cx)[None, :, None] <= c["PATCH_L"] / 2)
    away = (xc > cx)[:, None, None] if c["FEED_OFFSET_X"] < 0 else (xc < cx)[:, None, None]
    far_half = sub & under & away

    realized = {
        "n_cells_grid": int(eps.size),
        "substrate_n_cells": int(sub.sum()),
        "substrate_bounding_box_n_cells": n_box,
        "substrate_fills_its_box": bool(int(sub.sum()) == n_box),
        "substrate_index_span": span,
        "substrate_declared_m": declared,
        "eps_r_values_on_substrate": sorted({float(v) for v in eps[sub]}),
        "sigma_values_on_substrate_S_per_m": sorted({float(v) for v in sigma[sub]}),
        "sigma_positive_n_cells": int(sig_pos.sum()),
        "sigma_positive_equals_substrate": bool(np.array_equal(sig_pos, sub)),
        "sigma_tutorial_S_per_m": float(2 * np.pi * 2.45e9 * 8.8541878e-12
                                        * c["SUB_EPS_R"] * c["TAN_DELTA"]),
        "eps_far_half_n_cells": int(far_half.sum()),
        "eps_r_values_off_substrate": sorted({float(v) for v in np.unique(eps[~sub])})[:5],
    }
    err = []
    if abs(span["z_m"][0] - declared["z_m"][0]) > 1e-12 or \
            abs(span["z_m"][1] - declared["z_m"][1]) > 1e-12:
        err.append(f"substrate z span {span['z_m']} != foil planes {declared['z_m']}")
    dx = float(info["grid"]["dx_boundary_m"])
    for ax in ("x_m", "y_m"):
        if any(abs(a - b) > dx + 1e-12 for a, b in zip(span[ax], declared[ax])):
            err.append(f"substrate {ax} span {span[ax]} is more than one cell from "
                       f"the declared {declared[ax]}")
    if not realized["substrate_fills_its_box"]:
        err.append("the substrate cells do not fill their bounding box")
    if err:
        raise RuntimeError("; ".join(err))
    return eps, sigma, {"substrate": sub, "far_half": far_half}, realized


def decide_theta2(choice, realized):
    """``sigma`` unless the substrate carries no conductivity the override can scale."""
    reachable = (realized["sigma_positive_equals_substrate"]
                 and min(realized["sigma_values_on_substrate_S_per_m"]) > 0.0)
    if choice == "sigma" or (choice == "auto" and reachable):
        if not reachable:
            raise RuntimeError("--theta2 sigma, but the substrate's assembled sigma "
                               "is not a positive array on exactly the substrate cells")
        return "sigma", ("the substrate's assembled sigma is "
                         f"{realized['sigma_values_on_substrate_S_per_m']} S/m on exactly "
                         "the substrate cells (tutorial SIGMA_SUB = "
                         f"{realized['sigma_tutorial_S_per_m']:.6e}); sigma_override "
                         "replaces it before the port conductance is added")
    return "eps_far_half", ("declared fallback: " + (
        "requested" if choice == "eps_far_half" else
        "the substrate's assembled sigma is not a positive array on exactly the "
        "substrate cells"))


def param_spec(name, theta2_kind):
    """(which array, which mask) for a parameter."""
    if name == "theta_1":
        return "eps", "substrate"
    if theta2_kind == "sigma":
        return "sigma", "substrate"
    return "eps", "far_half"


PARAM_TEXT = {
    ("eps", "substrate"): "ln eps_r of every substrate cell: eps = eps_base * exp(theta) on the substrate",
    ("sigma", "substrate"): "ln sigma of every substrate cell: sigma = sigma_base * exp(theta) on the substrate",
    ("eps", "far_half"): ("ln eps_r of the substrate under the half of the patch away from the "
                          "feed (declared fallback for theta_2)"),
}


def overrides(e0, s0, mask, which, mult):
    """``(eps, sigma)`` with ``which`` scaled by ``mult`` on ``mask`` (jnp)."""
    import jax.numpy as jnp
    f = jnp.where(mask, mult, jnp.ones((), dtype=e0.dtype))
    return (e0 * f, s0) if which == "eps" else (e0, s0 * f)


def make_observables(sim, n_steps, freqs, e0, s0, mask, which, meta_box):
    """``theta -> (time_series, s11, acc_v_port, acc_i)`` through run_nonuniform_path."""
    import jax.numpy as jnp
    from rfx.runners.nonuniform import run_nonuniform_path

    def f(theta):
        e, s = overrides(e0, s0, mask, which, jnp.exp(theta))
        r = run_nonuniform_path(sim, n_steps=int(n_steps), compute_s_params=True,
                                s_param_freqs=freqs, eps_override=e, sigma_override=s)
        if not r.wire_port_sparams or len(r.wire_port_sparams) != 1:
            raise RuntimeError("expected exactly one wire port in the result")
        meta, accs = r.wire_port_sparams[0]
        meta_box.append((meta, list(getattr(r, "probe_names", []) or [])))
        return (jnp.asarray(r.time_series), jnp.asarray(r.s_params)[0, 0, :],
                jnp.asarray(accs[3]), jnp.asarray(accs[1]))

    return f


def run_concrete(sim, n_steps, freqs, e, s):
    from rfx.runners.nonuniform import run_nonuniform_path
    r = run_nonuniform_path(sim, n_steps=int(n_steps), compute_s_params=True,
                            s_param_freqs=freqs, eps_override=e, sigma_override=s)
    return (np.asarray(r.time_series, dtype=np.float64),
            np.asarray(r.s_params)[0, 0, :].astype(np.complex128))


def port_meta(meta):
    """E1's reading of the wire-port metadata tuple (``e1_run.py``)."""
    def fl(v):
        try:
            return float(v)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"port metadata is not concrete ({type(v)}); the "
                               f"channel map needs fixed metrics") from exc
    return {
        "mid": tuple(int(v) for v in meta[0:3]),
        "component": str(meta[3]), "z0": fl(meta[4]), "excite": bool(meta[7]),
        "dual_x": fl(meta[9]), "dual_y": fl(meta[10]),
        "dz_mid": fl(meta[11]), "dual_z": fl(meta[12]),
        "live": [tuple(int(v) for v in c) for c in meta[13]],
        "d_par": [fl(v) for v in meta[14]],
    }


def _channels(ts, names, pm):
    return eg.method_channels(ts, names, pm["live"], pm["d_par"], pm["mid"],
                              pm["dz_mid"], pm["dual_x"], pm["dual_y"])


def w0_prime(ms, ts, e1, n):
    """Primal channels vs E1's saved series over the first n steps."""
    ref = np.asarray(e1["method_series"], dtype=np.float64)
    raw = np.asarray(e1["time_series_raw"], dtype=np.float64)
    out = {"n_compared": int(n), "bar": W0P_BAR, "channels": {}, "raw": {}}
    names = [str(x) for x in e1["method_channel_names"]]
    for c, nm in enumerate(names):
        d = np.max(np.abs(ms[:n, c] - ref[:n, c]))
        out["channels"][nm] = {
            "max_abs_diff": float(d),
            "rel_to_peak_over_compared": float(d / np.max(np.abs(ref[:n, c]))),
            "rel_to_peak_full_e1_record": float(d / np.max(np.abs(ref[:, c]))),
        }
    for c, nm in enumerate(str(x) for x in e1["probe_names"]):
        d = np.max(np.abs(ts[:n, c] - raw[:n, c]))
        pk = np.max(np.abs(raw[:n, c]))
        out["raw"][nm] = {"max_abs_diff": float(d),
                          "rel_to_peak_over_compared": float(d / pk) if pk > 0 else None}
    worst = max(v["rel_to_peak_over_compared"] for v in out["channels"].values())
    out["worst_channel_rel_to_peak"] = float(worst)
    out["within_bar"] = bool(worst <= W0P_BAR)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--periods", type=float, default=PERIODS_DEFAULT)
    ap.add_argument("--smoke-steps", type=int, default=None)
    ap.add_argument("--e1-record", type=Path, default=None)
    ap.add_argument("--theta2", choices=("auto", "sigma", "eps_far_half"), default="auto")
    ap.add_argument("--fd-check", action="store_true",
                    help="central difference through the solver at +-h (smoke scale)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    import jax
    import jax.numpy as jnp
    import rfx

    t_start = time.time()
    rec = {
        "kind": "acc_E2_run", "declaration": DECLARATION, "status": "started",
        "rfx_file": str(Path(rfx.__file__).resolve()),
        "commit": _git_head(e1_scene.REPO_ROOT),
        "jax_version": jax.__version__,
        "jax_devices": [str(d) for d in jax.devices()],
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "host": platform.node(), "argv": list(sys.argv),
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
    names = [ch["name"] for ch in info["channels"]]

    n_formula = int(sim._nu_n_steps(args.periods))
    smoke = args.smoke_steps is not None
    n_steps = int(args.smoke_steps) if smoke else n_formula
    rec.update({"smoke": smoke, "n_steps": n_steps, "periods": float(args.periods),
                "n_steps_formula": {"rule": "Simulation._nu_n_steps(P) = ceil(P / (freq_max * dt))",
                                    "periods": float(args.periods), "n_steps": n_formula}})
    print(f"{n_steps} steps ({n_steps * dt * 1e9:.4f} ns){' [SMOKE]' if smoke else ''}; "
          f"250 periods = {int(sim._nu_n_steps(PERIODS_DEFAULT))} steps", flush=True)

    e1 = None
    if args.e1_record is not None:
        e1 = np.load(args.e1_record, allow_pickle=False)
        chk = {
            "path": str(args.e1_record),
            "dt_equal": bool(float(e1["dt"]) == dt),
            "freqs_equal": bool(np.array_equal(np.asarray(e1["s_param_freqs"]), freqs)),
            "probe_names_equal": [str(x) for x in e1["probe_names"]] == names,
            "e1_n_steps": int(e1["n_steps"]),
        }
        ms_e1, vmid_e1 = eg.method_channels(
            e1["time_series_raw"], e1["probe_names"], e1["port_live_cells"],
            e1["port_d_par_m"], e1["port_mid"], e1["port_dz_mid_m"],
            e1["port_dual_x_m"], e1["port_dual_y_m"])
        chk["channel_map_reproduces_e1_bit_for_bit"] = bool(
            np.array_equal(ms_e1, e1["method_series"])
            and np.array_equal(vmid_e1, e1["v_mid_series"]))
        rec["e1_record"] = chk
        print(f"E1 record: {chk}", flush=True)
        if not (chk["dt_equal"] and chk["freqs_equal"] and chk["probe_names_equal"]
                and chk["channel_map_reproduces_e1_bit_for_bit"]):
            rec["status"] = "e1_record_mismatch"
            _write(args.out, rec, None)
            raise RuntimeError(f"the E1 record is not this scene's: {chk}")
        if n_steps > chk["e1_n_steps"]:
            raise RuntimeError(f"{n_steps} steps requested; the E1 record has {chk['e1_n_steps']}")

    # ---- the parameters -------------------------------------------------
    eps_b, sig_b, masks, realized = base_materials_and_masks(sim, grid, info)
    theta2_kind, theta2_reason = decide_theta2(args.theta2, realized)
    rec["parameter_regions"] = realized
    rec["theta_2"] = {"kind": theta2_kind, "reason": theta2_reason}
    specs = {p: param_spec(p, theta2_kind) for p in PARAMS}
    rec["parameters"] = {p: {"array": specs[p][0], "mask": specs[p][1],
                             "definition": PARAM_TEXT[specs[p]],
                             "mask_n_cells": int(masks[specs[p][1]].sum())} for p in PARAMS}
    print(f"substrate: {realized['substrate_n_cells']} cells, span "
          f"{realized['substrate_index_span']}, eps_r {realized['eps_r_values_on_substrate']}, "
          f"sigma {realized['sigma_values_on_substrate_S_per_m']} S/m (tutorial "
          f"{realized['sigma_tutorial_S_per_m']:.6e}); sigma>0 cells = substrate: "
          f"{realized['sigma_positive_equals_substrate']}; far-half cells "
          f"{realized['eps_far_half_n_cells']}", flush=True)
    print(f"theta_2 = {theta2_kind}: {theta2_reason}", flush=True)
    for p in PARAMS:
        print(f"  {p}: {rec['parameters'][p]['definition']} "
              f"({rec['parameters'][p]['mask_n_cells']} cells)", flush=True)

    e0 = jnp.asarray(eps_b)
    s0 = jnp.asarray(sig_b)
    arrays = {
        "dt": np.float64(dt), "n_steps": np.int64(n_steps),
        "periods": np.float64(np.nan if smoke else args.periods),
        "freq_max_hz": np.float64(f_max), "s_param_freqs": freqs,
        "method_channel_names": np.asarray(eg.METHOD_CHANNELS),
        "probe_names": np.asarray(names), "param_names": np.asarray(PARAMS),
        "param_definitions": np.asarray([PARAM_TEXT[specs[p]] for p in PARAMS]),
        "theta_2_kind": np.asarray(theta2_kind),
        "mask_substrate_n_cells": np.int64(realized["substrate_n_cells"]),
        "mask_far_half_n_cells": np.int64(realized["eps_far_half_n_cells"]),
        "eps_r_base_on_substrate": np.asarray(realized["eps_r_values_on_substrate"]),
        "sigma_base_on_substrate": np.asarray(realized["sigma_values_on_substrate_S_per_m"]),
        "w0p_bar": np.float64(W0P_BAR),
    }

    # ---- one jvp per parameter -----------------------------------------
    rec["jvp"] = {}
    pm_first = None
    for p in PARAMS:
        which, mname = specs[p]
        mask = jnp.asarray(masks[mname])
        meta_box = []
        f = make_observables(sim, n_steps, freqs, e0, s0, mask, which, meta_box)
        print(f"--- jvp {p} ({which} on {mname}) over {n_steps} steps ---", flush=True)
        t0 = time.time()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            prim, tan = jax.jvp(f, (jnp.float32(0.0),), (jnp.float32(1.0),))
            prim = jax.block_until_ready(prim)
            tan = jax.block_until_ready(tan)
        wall = time.time() - t0
        ts, s11, accv, acci = (np.asarray(a) for a in prim)
        dts, ds11, daccv, dacci = (np.asarray(a) for a in tan)
        ts = ts.astype(np.float64)
        dts = dts.astype(np.float64)
        if ts.shape != (n_steps, len(names)):
            raise RuntimeError(f"time series {ts.shape}, expected ({n_steps}, {len(names)})")
        pm = port_meta(meta_box[-1][0])
        pred_cells = [tuple(c) for c in info["port"]["predicted_cells"]]
        if (pm["mid"] != tuple(info["port"]["predicted_mid"]) or pm["live"] != pred_cells
                or pm["component"] != "ez" or not pm["excite"]):
            raise RuntimeError(f"the run's wire port differs from the prediction: {pm}")
        if pm_first is None:
            pm_first = pm
        elif pm != pm_first:
            raise RuntimeError("the two jvps realized different port metadata")
        ms, _vm = _channels(ts, names, pm)
        dms, _dvm = _channels(dts, names, pm)
        row = {
            "which": which, "mask": mname, "jvp_wall_s": wall,
            "s_per_step": wall / n_steps,
            "peak_device_bytes": _device_peak_bytes(), "max_rss_bytes": _maxrss_bytes(),
            "warnings": sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in wl}),
            "tangent_all_finite": bool(np.all(np.isfinite(dts))),
            "tangent_nonzero": bool(np.any(dts != 0.0)),
            "tangent_rel_norm_per_channel": {
                nm: float(np.linalg.norm(dms[:, c]) / max(np.linalg.norm(ms[:, c]), 1e-300))
                for c, nm in enumerate(eg.METHOD_CHANNELS)},
            "rfx_s11_tangent_max_abs": float(np.max(np.abs(ds11))),
        }
        print(f"  jvp {p}: {wall:.1f} s wall ({wall / n_steps * 1e3:.2f} ms/step incl. compile); "
              f"device peak {row['peak_device_bytes']}; host max RSS "
              f"{row['max_rss_bytes'] / 1e9:.2f} GB; tangent finite {row['tangent_all_finite']}, "
              f"nonzero {row['tangent_nonzero']}", flush=True)
        if e1 is not None:
            w0 = w0_prime(ms, ts, e1, n_steps)
            if n_steps == int(e1["n_steps"]):
                d = np.abs(s11.astype(np.complex128) - np.asarray(e1["rfx_s11"]))
                w0["rfx_s11_vs_e1_max_abs"] = float(d.max())
            row["W0_prime"] = w0
            tag = "within" if w0["within_bar"] else "*** W0' MISS *** outside"
            print(f"  W0' {p}: worst channel max|diff|/peak = "
                  f"{w0['worst_channel_rel_to_peak']:.3e} over {n_steps} steps -- {tag} "
                  f"the 1e-5 bar", flush=True)
            for nm, v in w0["channels"].items():
                print(f"      {nm:<16} {v['rel_to_peak_over_compared']:.3e} "
                      f"(of E1's full-record peak: {v['rel_to_peak_full_e1_record']:.3e})")
            if not w0["within_bar"]:
                print("  " + "!" * 70 + f"\n  W0' MISS for {p}: the primal is not E1's record "
                      "to 1e-5 of peak. The lead judges; exit code unchanged.\n  " + "!" * 70,
                      flush=True)
            arrays[f"w0p_rel_peak__{p}"] = np.asarray(
                [w0["channels"][nm]["rel_to_peak_over_compared"] for nm in eg.METHOD_CHANNELS])
        rec["jvp"][p] = row
        arrays.update({
            f"primal_series__{p}": ms, f"tangent_series__{p}": dms,
            f"primal_raw__{p}": ts, f"tangent_raw__{p}": dts,
            f"rfx_s11_primal__{p}": s11.astype(np.complex128),
            f"rfx_s11_tangent__{p}": ds11.astype(np.complex128),
            f"rfx_acc_v_port_primal__{p}": accv.astype(np.complex128),
            f"rfx_acc_v_port_tangent__{p}": daccv.astype(np.complex128),
            f"rfx_acc_i_primal__{p}": acci.astype(np.complex128),
            f"rfx_acc_i_tangent__{p}": dacci.astype(np.complex128),
            f"jvp_wall_s__{p}": np.float64(wall),
        })
        _write(args.out, rec, None)

    pm = pm_first
    arrays.update({
        "port_z0_ohm": np.float64(pm["z0"]), "port_mid": np.asarray(pm["mid"]),
        "port_live_cells": np.asarray(pm["live"]), "port_d_par_m": np.asarray(pm["d_par"]),
        "port_dual_x_m": np.float64(pm["dual_x"]), "port_dual_y_m": np.float64(pm["dual_y"]),
        "port_dz_mid_m": np.float64(pm["dz_mid"]),
        "i_half_step_exact": np.exp(1j * np.pi * freqs * dt),
    })
    rec["port_realized"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in pm.items()}
    a, b = arrays[f"primal_series__{PARAMS[0]}"], arrays[f"primal_series__{PARAMS[1]}"]
    rec["primal_theta1_vs_theta2_max_abs_over_peak"] = float(
        np.max(np.abs(a - b) / np.max(np.abs(a), axis=0)))
    print(f"the two jvps' primals differ by max {rec['primal_theta1_vs_theta2_max_abs_over_peak']:.3e} "
          f"of peak", flush=True)

    # ---- central difference through the solver (smoke) ------------------
    if args.fd_check:
        rec["fd_check"] = {}
        for p in PARAMS:
            which, mname = specs[p]
            h = FD_H[which]
            mask = jnp.asarray(masks[mname])
            t0 = time.time()
            outs = []
            for mult in (1.0 + h, 1.0 - h):
                e, s = overrides(e0, s0, mask, which, jnp.float32(mult))
                ts_m, s11_m = run_concrete(sim, n_steps, freqs, e, s)
                outs.append((_channels(ts_m, names, pm)[0], ts_m, s11_m))
            (mp, tp, sp), (mm, tm, sm) = outs
            fd = (mp - mm) / (2.0 * h)
            fd_raw = (tp - tm) / (2.0 * h)
            fd_s11 = (sp - sm) / (2.0 * h)
            tan_ch = arrays[f"tangent_series__{p}"]
            tan_s11 = arrays[f"rfx_s11_tangent__{p}"]
            per = {nm: float(np.max(np.abs(fd[:, c] - tan_ch[:, c]))
                             / max(np.max(np.abs(tan_ch[:, c])), 1e-300))
                   for c, nm in enumerate(eg.METHOD_CHANNELS)}
            raw_rel = float(np.max(np.abs(fd_raw - arrays[f"tangent_raw__{p}"]))
                            / np.max(np.abs(arrays[f"tangent_raw__{p}"])))
            r = {"h_multiplier": h, "which": which, "wall_s": time.time() - t0,
                 "rel_error_per_channel": per,
                 "rel_error_worst_channel": max(per.values()),
                 "rel_error_raw_columns_global_peak": raw_rel,
                 "rel_error_rfx_s11": float(np.max(np.abs(fd_s11 - tan_s11))
                                            / max(np.max(np.abs(tan_s11)), 1e-300))}
            rec["fd_check"][p] = r
            print(f"  FD check {p} (multiplier 1 +- {h}): max|FD - jvp|/max|jvp| per channel "
                  + ", ".join(f"{k} {v:.2e}" for k, v in per.items())
                  + f"; raw columns {raw_rel:.2e}; rfx S11 {r['rel_error_rfx_s11']:.2e} "
                  f"({r['wall_s']:.0f} s)", flush=True)
            _write(args.out, rec, None)

    # A tangent that is identically zero means the override never reached the
    # solve (the parameter would be a silent zero); a non-finite one is a
    # broken run. Either stops the job before the analysis (exit 6), with the
    # record saved.
    bad = [p for p in PARAMS if not (rec["jvp"][p]["tangent_all_finite"]
                                     and rec["jvp"][p]["tangent_nonzero"])]
    rec["status"] = "ok" if not bad else f"tangent_zero_or_nonfinite: {bad}"
    rec["wall_s"] = time.time() - t_start
    _write(args.out, rec, arrays)
    print(f"wrote {args.out / 'e2_record.npz'} and {args.out / 'e2_run.json'} "
          f"({rec['wall_s']:.0f} s)", flush=True)
    if bad:
        print(f"ERROR: tangent identically zero or non-finite for {bad}", flush=True)
        return 6
    return 0


def _write(out, rec, arrays):
    if arrays is not None:
        np.savez(out / "e2_record.npz", **arrays)
    (out / "e2_run.json").write_text(json.dumps(rec, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
