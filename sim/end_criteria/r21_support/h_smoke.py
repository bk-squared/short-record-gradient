"""H setup only: port-channel poles, loaded boards, bounded E4 path profiling.
No reference comparisons, truncation ladder, W2, rho_g, or gradient errors.
"""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # product root supplied explicitly by Round21 job
import e4_scene  # load the preserved precision-aware scene before legacy helpers reorder paths
import e2_run  # noqa: E402
import e4_method as em  # noqa: E402
import e4_run as er  # noqa: E402
import e4_scene as es  # noqa: E402

VARIANTS = [
    ("e4_1p5", (6., 7.5, 0.), 1.5),
    ("e4_1p0", (6., 7.5, 0.), 1.),
    ("e4_0p5", (6., 7.5, 0.), .5),
    ("x1p5_0p5", (1.5, 7.5, 0.), .5),
    ("x0p5_0p5", (.5, 7.5, 0.), .5),
]
# Report all modes; both experiments select the fundamental TM110.
BAND = (5.e9, 10.5e9)
TARGET_BAND = (5.5e9, 7.e9)
SIM_PRECISION = "float32"
REFERENCE_BUDGET_S = 4*3600
REFERENCE_HOST_BUDGET_BYTES = 64*1024**3


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def environment():
    import jax
    return dict(commit=os.environ.get("RFX_SOURCE_SHA") or er._git_head(es.REPO_ROOT), jax=jax.__version__,
                devices=[str(d) for d in jax.devices()], float_dtype=SIM_PRECISION, overlay_sha256=os.environ.get("RFX_OVERLAY_SHA256"),
                matmul_precision=str(jax.config.jax_default_matmul_precision),
                interpretation='')


def apply_precision_policy(path):
    import jax
    global SIM_PRECISION
    policy = json.loads(Path(path).read_text())
    selected = policy.get("selected")
    if not selected:
        raise RuntimeError("no supported precision reached the requested floor")
    SIM_PRECISION = selected["simulation_precision"]
    if selected["matmul_precision"] != "default":
        jax.config.update("jax_default_matmul_precision", selected["matmul_precision"])
    jax.config.update("jax_enable_x64", selected["enable_x64"])


def build(variant, qd, precision=None):
    """Use E4 builder and channel map unchanged, with scoped scene constants."""
    _, pos, extent = variant
    old = es.Q_D_BOARDS, es.PORT_POSITION_M, es.PORT_EXTENT_M, es.sigma_fill
    lossless = math.isinf(qd)
    build_qd = 300. if lossless else qd
    try:
        es.Q_D_BOARDS = (float(build_qd),)
        es.PORT_POSITION_M = tuple(v * 1e-3 for v in pos)
        es.PORT_EXTENT_M = extent * 1e-3
        if lossless:
            es.sigma_fill = lambda _q: 0.
        sim, info = es.build_e4_scene(build_qd, measure_walls=False, precision=precision or SIM_PRECISION)
        info["smoke_lossless"] = lossless
        if lossless:
            info["q_d"] = None
            info["fill"]["tan_delta"] = 0.
            for key in ("tau_d_s", "record_R_s", "record_R_steps"):
                info.pop(key, None)
    finally:
        es.Q_D_BOARDS, es.PORT_POSITION_M, es.PORT_EXTENT_M, es.sigma_fill = old
    return sim, info


def channels(result, info):
    pm = e2_run.port_meta(result.wire_port_sparams[0][0])
    names = [c["name"] for c in info["channels"]]
    return er._channels(np.asarray(result.time_series), names, pm)[0], pm


def poles(y, dt, start, stop, band=BAND):
    from rfx.ringdown import identify
    t = time.perf_counter()
    m = identify(y, dt, start, stop, freq_max=es.FREQ_MAX_HZ)
    rows = []
    for k, s in enumerate(m.s):
        f, alpha = float(s.imag / (2 * np.pi)), float(-s.real)
        if not BAND[0] <= f <= BAND[1]:
            continue
        rows.append(dict(f_hz=f, decay_per_s=alpha,
                         Q=math.pi*f/alpha if alpha > 0 else None,
                         abs_lambda=float(abs(m.lam[k])),
                         abs_V_residue=float(abs(m.c[k, 0]))))
    largest = max((abs(c) for c in m.c[:, 0]), default=0.)
    candidates = [r for r in rows if TARGET_BAND[0] <= r["f_hz"] <= TARGET_BAND[1]
                  and r["decay_per_s"] > 0 and r["abs_V_residue"] >= .001 * largest]
    chosen = min(candidates, key=lambda r: r["decay_per_s"]) if candidates else None
    return dict(window_steps=[start, stop], window_ns=[start*dt*1e9, stop*dt*1e9],
                wall_s=time.perf_counter()-t, band_hz=band, poles=rows,
                selected=chosen, target_band_hz=TARGET_BAND,
                selection="TM110: slowest positive decay in 5.5-7 GHz; V residue >= 1e-3 largest kept",
                n_growing_discarded=int(m.n_growing_discarded))


def record(sim, info, n, out, *, repeat=False, freqs=None):
    import jax
    freqs = es.sparam_freqs() if freqs is None else freqs
    t = time.perf_counter()
    r = sim.run(n_steps=n, compute_s_params=True, s_param_freqs=freqs)
    jax.block_until_ready(r.time_series)
    cold = time.perf_counter()-t
    y, pm = channels(r, info)
    np.savez(out, raw=np.asarray(r.time_series), channels=y, dt=info["grid"]["dt_s"])
    timing = dict(first_wall_s=cold, first_s_per_step=cold/n,
                  peak_device_bytes=er._device_peak_bytes(), host_peak_bytes=er._maxrss_bytes())
    if repeat:
        t = time.perf_counter()
        r2 = sim.run(n_steps=n, compute_s_params=True, s_param_freqs=freqs)
        jax.block_until_ready(r2.time_series)
        timing["repeat_wall_s"] = time.perf_counter()-t
        timing["repeat_s_per_step"] = timing["repeat_wall_s"]/n
        a, b = np.asarray(r.s_params)[0, 0], np.asarray(r2.s_params)[0, 0]
        timing["within_process_repeat_rel_max_S11"] = float(np.max(abs(a-b))/np.max(abs(a)))
        timing["peak_device_bytes"] = er._device_peak_bytes()
    return y, pm, timing


def pencil_cost(n, dt, c=5):
    with em.decimation_fmax(es.FREQ_MAX_HZ):
        factors, kept = em.ec.decimation_plan(n, dt)
    nd = int(kept)
    L = int(em.ec._H._pencil_columns(nd, em.ec.PENCIL_PARAMETER))
    M = nd-L
    # Y0, Y1, thin U and Vh only; excludes LAPACK workspace and fit arrays.
    r = min(M, c*L)
    return dict(decimated_samples=nd, factors=list(factors), shape=[M,c*L],
                known_complex128_arrays_bytes=16*(2*M*c*L+M*r+r*c*L),
                svd_work_proxy=M*c*L*r)


def profile(sim, info, n, R, out, loaded_poles):
    """E4 run helpers: full-record JVPs; E4 method: [R/2,R] completion.
    Short chunk only. No error or witness is formed.
    """
    import jax
    import jax.numpy as jnp
    grid = sim._build_nonuniform_grid()
    dt = float(grid.dt)
    
    # reference-derived bin list. Spacing <= one third of a half-power width.
    lists = [es.sparam_freqs()]
    for pole in loaded_poles:
        if pole["Q"] and es.BAND_HZ[0] <= pole["f_hz"] <= es.BAND_HZ[1]:
            halfwidth = pole["f_hz"]/(2*pole["Q"])
            lists.append(pole["f_hz"]+np.linspace(-5, 5, 61)*halfwidth)
    freqs = np.unique(np.concatenate(lists))
    freqs = freqs[(freqs >= es.BAND_HZ[0]) & (freqs <= es.BAND_HZ[1])]
    y, pm, fwd = record(sim, info, n, out / "profile_record.npz", repeat=True, freqs=freqs)
    eps, sig, fill, _ = es.fill_realized(sim, grid)
    names = [c["name"] for c in info["channels"]]
    jvps, tangents = {}, []
    for param, which in (("ln_eps_r", "eps"), ("ln_sigma", "sigma")):
        f = e2_run.make_observables(sim, n, freqs, jnp.asarray(eps),
                                  jnp.asarray(sig), jnp.asarray(fill), which, [])
        args = (jnp.float32(0), jnp.float32(1))
        # E4 deliberately calls jvp directly: the runner assembles concrete
        # geometry before its internal compiled scan. An outer jit traces
        # that geometry and fails its concrete-material checks on current main.
        t = time.perf_counter()
        primal, tangent = jax.block_until_ready(jax.jvp(f, (args[0],), (args[1],)))
        first_s = time.perf_counter()-t
        t = time.perf_counter()
        primal, tangent = jax.block_until_ready(jax.jvp(f, (args[0],), (args[1],)))
        wall = time.perf_counter()-t
        dms = er._channels(np.asarray(tangent[0]), names, pm)[0]
        tangents.append(dms)
        jvps[param] = dict(first_including_compile_s=first_s, repeat_execute_s=wall,
                          compile_overhead_estimate_s=max(0., first_s-wall), s_per_step=wall/n,
                          peak_device_bytes=er._device_peak_bytes(),
                          tangent_finite=bool(np.isfinite(dms).all()))
    with em.e1_map_context(es.FREQ_MAX_HZ):
        t = time.perf_counter()
        prefix = em.ec.plain_dft(y, dt, freqs)
        _, _, model = em.e1_completed(y, dt, freqs, n, n//2, n, prefix)
        completion_s = time.perf_counter()-t
    a, b = pencil_cost(n-n//2, dt), pencil_cost(R-R//2, dt)
    factor = b["svd_work_proxy"]/a["svd_work_proxy"]
    # Record differentiation and spectrum completion measured separately.
    from tests._x64_compat import enable_x64
    with enable_x64(), em.decimation_fmax(es.FREQ_MAX_HZ), em.cached_host_identification():
        t = time.perf_counter()
        em.e3prime_s11_jvp(y, tangents, dt, freqs, pm["z0"],
                          n//2, n, model.s.size+em.K_PAD)
        completion_jvp_s = time.perf_counter()-t
    linear = (fwd["repeat_s_per_step"]+sum(v["s_per_step"] for v in jvps.values()))*R
    return dict(measured_chunk_steps=n, forward=fwd, record_jvp=jvps,
                provisional_cost_bins_hz=freqs.tolist(), n_freqs=len(freqs),
                bins_source="loaded smoke poles; final reference-derived bins not fixed here",
                completed_spectrum_wall_s=completion_s, completed_spectrum_two_jvp_wall_s=completion_jvp_s,
                chunk_pencil=a, reference_pencil=b,
                extrapolated=dict(R_steps=R, forward_plus_two_record_jvp_s=linear,
                    spectrum_completion_s=completion_s*factor,
                    spectrum_two_jvp_s=completion_jvp_s*factor,
                    raw_and_tangent_float32_bytes=3*R*len(names)*4,
                    device_peak_lower_bound_bytes=er._device_peak_bytes(),
                    device_peak_linear_record_estimate_bytes=(
                        er._device_peak_bytes()+max(0,R-n)*3*len(names)*4
                        if er._device_peak_bytes() is not None else None)),
                extrapolation_rule="record time linear; completion time scaled by dense SVD work proxy; known host arrays exclude workspace; GPU peak is chunk lower bound, full-R unmeasured")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--precision-policy", type=Path)
    ap.add_argument("--record-ns", type=float, default=48.)
    ap.add_argument("--profile-steps", type=int, default=16384)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import jax
    if a.precision_policy:
        apply_precision_policy(a.precision_policy)
    report = dict(environment=environment(), band_hz=BAND, variants=[], boards=[],
                  scope="setup only; no verdict quantities")
    write(a.out/"h_smoke.json", report)
    if a.dry_run:
        for v in VARIANTS:
            sim, info = build(v, math.inf)
            y, _, timing = record(sim, info, 64, a.out/(v[0]+"_plumbing.npz"))
            report["variants"].append(dict(name=v[0], port=info["port"], dt_s=info["grid"]["dt_s"],
                                          sigma_S_m=info["fill"]["sigma_declared_S_per_m"],
                                          cpu_plumbing_steps=64, channel_shape=y.shape,
                                          finite=bool(np.isfinite(y).all()), timing=timing))
        report["dry_run"] = "CPU 64-step plumbing; no pole identification or Q measurement"
        write(a.out/"h_smoke.json", report)
        return
    if not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError("GPU required for measurements")
    for v in VARIANTS:
        sim, info = build(v, math.inf)
        dt = info["grid"]["dt_s"]
        n = math.ceil(a.record_ns*1e-9/dt)
        y, _, timing = record(sim, info, n, a.out/(v[0]+".npz"))
        windows = [poles(y[:, :2], dt, n//4, n//2), poles(y[:, :2], dt, n//2, n)]
        row = dict(name=v[0], position_mm=v[1], extent_mm=v[2], sigma_S_m=0.,
                   timing=timing, identification=windows, selected=windows[-1]["selected"])
        report["variants"].append(row)
        print("H_VARIANT", row["name"], "identified", flush=True)
        write(a.out/"h_smoke.json", report)
    for target in (2600., 5000.):
        if target == 5000.:
            first = next((b for b in report["boards"] if b.get("reference_cost")), None)
            if first is None:
                report["boards"].append(dict(target_Q=target, status="not run: first reference cost unavailable"))
                break
            R2 = math.ceil(8*target/(math.pi*first["actual_identification"]["selected"]["f_hz"])/dt)
            cost = first["reference_cost"]
            pencil2 = pencil_cost(R2-R2//2, dt)
            ratio = pencil2["svd_work_proxy"]/cost["chunk_pencil"]["svd_work_proxy"]
            wall2 = cost["extrapolated"]["forward_plus_two_record_jvp_s"]*R2/first["R_steps"]
            wall2 += (cost["completed_spectrum_wall_s"]+cost["completed_spectrum_two_jvp_wall_s"])*ratio
            estimate = dict(R_steps=R2, wall_s=wall2, known_host_arrays_bytes=pencil2["known_complex128_arrays_bytes"],
                            wall_budget_s=REFERENCE_BUDGET_S, host_budget_bytes=REFERENCE_HOST_BUDGET_BYTES)
            report["second_board_affordability"] = estimate
            if wall2 > REFERENCE_BUDGET_S or pencil2["known_complex128_arrays_bytes"] > REFERENCE_HOST_BUDGET_BYTES:
                report["boards"].append(dict(target_Q=target, status="not run: reference estimate exceeds preset smoke affordability bounds"))
                break
        candidates = [r for r in report["variants"] if r["selected"] and r["selected"]["Q"] >= 4*target]
        if not candidates:
            report["boards"].append(dict(target_Q=target, status="no measured probe satisfies Qext >= 3 Qd"))
            continue
        # Weakest coupling is not presumed best: choose smallest measured Qext that meets the rule.
        row = min(candidates, key=lambda r:r["selected"]["Q"])
        ext, f = row["selected"]["Q"], row["selected"]["f_hz"]
        qd_mode = 1/(1/target-1/ext)
        qd_9p5 = qd_mode*es.F_LOSS_HZ/f
        v = next(v for v in VARIANTS if v[0] == row["name"])
        sim, info = build(v, qd_9p5)
        folder = a.out/f"board_{int(target)}"
        folder.mkdir(exist_ok=True)
        y, _, timing = record(sim, info, n, folder/"loaded.npz", repeat=True)
        ident = poles(y[:, :2], dt, n//2, n)
        board = dict(target_Q=target, probe=row["name"], Q_ext=ext, Q_d_at_mode=qd_mode,
                     Q_d_at_9p5GHz=qd_9p5, tan_delta_9p5GHz=1/qd_9p5,
                     predicted_Q_loaded=target, Qext_over_Qd=ext/qd_mode,
                     actual_identification=ident, timing=timing)
        report["boards"].append(board)
        print("H_BOARD", target, "loaded record identified", flush=True)
        write(a.out/"h_smoke.json", report)
        if ident["selected"]:
            p = ident["selected"]
            tau = p["Q"]/(math.pi*p["f_hz"])
            R = math.ceil(8*tau/dt)
            board.update(tau_s=tau, R_steps=R, R_ns=R*dt*1e9)
            board["reference_cost"] = profile(sim, info, a.profile_steps, R, folder, ident["poles"])
        write(a.out/"h_smoke.json", report)
        jax.clear_caches()
    write(a.out/"h_smoke.json", report)
    print("H_SMOKE_DONE", flush=True)


if __name__ == "__main__":
    main()
