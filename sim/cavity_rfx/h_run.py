"""Simulation input or post-processing routine."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import h_smoke as hs
import e4_scene as es
import e4_run as er
import e2_run

MAIN_SHA = "fdcbad700baeea99edefbf48a7af62006ca5c38e"
# Lossless 0.5 mm probe identification from the cited smoke, read before H.
QEXT2 = 70543.0
F2 = 6084571660.081446
QD2 = (1 / (1 / 5000.0 - 1 / QEXT2)) * es.F_LOSS_HZ / F2
BOARDS = {"1": (hs.VARIANTS[1], 4758.567), "2": (hs.VARIANTS[2], 8402.165)}
PARAMS = ("ln_eps_r", "ln_sigma")
COMPLETED_ABSOLUTE_NS = (5, 7.5, 10, 12.5, 15, 20, 25)
COMPLETED_RELATIVE_TAU = (.1, .2, .5)


def completed_steps(tau, dt):
    """Simulation input or post-processing routine."""
    return sorted({math.ceil(t / dt) for t in
                   [x * 1e-9 for x in COMPLETED_ABSOLUTE_NS] +
                   [x * tau for x in COMPLETED_RELATIVE_TAU]})


def above_product_cap(n, tau, dt, maximum, *, tiny=False):
    """Include the rounded endpoint; tiny smoke has explicit step overrides."""
    return not tiny and n > math.ceil(maximum * tau / dt)


def clean(x):
    if hasattr(x, "_asdict"):
        return clean(x._asdict())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write(path, data):
    data = dict(data, rfx_main_commit=MAIN_SHA, interpretation='')
    data["declared_completed_ladder"] = dict(
        absolute_ns=list(COMPLETED_ABSOLUTE_NS), relative_tau_s=list(COMPLETED_RELATIVE_TAU),
        combination="union", declaration='')
    data["completed_not_evaluated_above_tau_s"] = .5
    data["implementation_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (HERE / "h_run.py", HERE / "h_analyse.py")}
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")


def build(board, tiny=False):
    # Plumbing only: a shorter pulse permits all three windows in 512 steps.
    # Geometry, probe channels, overrides and completion routes remain E4's.
    old = es.make_pulse
    if tiny:
        from rfx.sources.sources import GaussianPulse
        es.make_pulse = lambda: GaussianPulse(f0=32e9, bandwidth=math.sqrt(2), cutoff=4.5)
    try:
        return hs.build(*BOARDS[board])
    finally:
        es.make_pulse = old


def acquire(board, n, freqs, out, tiny=False):
    """E4 record and exact FDTD tangents, one forward-mode JVP per log parameter."""
    import jax
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", "default")
    import jax.numpy as jnp
    sim, info = build(board, tiny)
    grid = sim._build_nonuniform_grid()
    eps, sig, fill, _ = es.fill_realized(sim, grid)
    names = [c["name"] for c in info["channels"]]
    arrays, timings = {}, {}
    started = time.perf_counter()
    for k, which in enumerate(("eps", "sigma")):
        meta = []
        f = e2_run.make_observables(sim, n, freqs, jnp.asarray(eps),
                                  jnp.asarray(sig), jnp.asarray(fill), which, meta)
        t = time.perf_counter()
        p, v = jax.block_until_ready(jax.jvp(f, (jnp.float32(0),), (jnp.float32(1),)))
        timings[PARAMS[k]] = time.perf_counter() - t
        pm = e2_run.port_meta(meta[-1][0])
        y = er._channels(np.asarray(p[0]), names, pm)[0]
        dy = er._channels(np.asarray(v[0]), names, pm)[0]
        if k == 0:
            arrays["y"] = y
        else:
            arrays["primal_difference"] = np.max(abs(y - arrays["y"]), axis=0)
        arrays[f"dy{k}"] = dy
        arrays[f"accumulator_s{k}"] = np.asarray(p[1])
        arrays[f"accumulator_g{k}"] = np.asarray(v[1])
    wall = time.perf_counter() - started
    np.savez(out.with_suffix(".npz"), **arrays)
    facts = dict(environment=hs.environment(), board=board, steps=n, dt=float(grid.dt),
                 qd=BOARDS[board][1], probe=BOARDS[board][0], tiny=tiny,
                 wall_s=wall, tangent_wall_s=timings, pid=os.getpid(),
                 peak_device_bytes=er._device_peak_bytes(), peak_host_bytes=er._maxrss_bytes())
    write(out.with_suffix(".json"), facts)
    return facts


def freeze_bins(out, identification, tiny):
    """Smoke convention: half-power half-width f/(2Q), 61 points over ±5 widths."""
    lists = [es.sparam_freqs()]
    modes = []
    for p in identification["poles"]:
        if p["Q"] and p["Q"] > 0 and es.BAND_HZ[0] <= p["f_hz"] <= es.BAND_HZ[1]:
            width = p["f_hz"] / (2 * p["Q"])
            lists.append(p["f_hz"] + np.linspace(-5, 5, 61) * width)
            modes.append(dict(f_hz=p["f_hz"], halfwidth_hz=width, spacing_hz=width / 6))
    f = np.unique(np.concatenate(lists))
    f = f[(f >= es.BAND_HZ[0]) & (f <= es.BAND_HZ[1])]
    if tiny:
        f = np.array([5.5e9, 6.08e9, 9.5e9, 10.5e9])
    path = out / "bins_hz.txt"
    if path.exists():
        raise FileExistsError(f"refusing to replace fixed bins: {path}")
    np.savetxt(path, f, fmt="%.17g")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    write(out / "bins.json", dict(sha256=digest, count=len(f), modes=modes,
          identification=identification, tiny=tiny, written_before_ladder_errors=True,
          width_definition="half-power half-width f/(2Q), as h_smoke.profile"))
    return f, digest


def product(board, n, freqs, out, tiny=False):
    """Product value AND both tangents through public forward at the frozen bins."""
    import jax
    import jax.numpy as jnp
    from rfx.ringdown import RingdownSpec
    sim, _ = build(board, tiny)
    eps, sig, fill, _ = es.fill_realized(sim, sim._build_nonuniform_grid())
    e0, s0, mask = jnp.asarray(eps), jnp.asarray(sig), jnp.asarray(fill)
    arrays, timings, report = {}, {}, None
    t0 = time.perf_counter()
    for k, which in enumerate(("eps", "sigma")):
        def f(theta):
            e, s = e2_run.overrides(e0, s0, mask, which, jnp.exp(theta))
            r = sim.forward(n_steps=n, eps_override=e, sigma_override=s,
                            port_s11_freqs=freqs, ringdown=RingdownSpec())
            return r.s_params, r.ringdown
        t = time.perf_counter()
        (plain, rd), (gp, gd) = jax.block_until_ready(
            jax.jvp(f, (jnp.float32(0),), (jnp.float32(1),)))
        timings[PARAMS[k]] = time.perf_counter() - t
        arrays.update({f"g{k}": np.asarray(gd.s_params).reshape(-1),
                       f"ge{k}": np.asarray(gd.s_params_long).reshape(-1),
                       f"plain_g{k}": np.asarray(gp).reshape(-1)})
        if k == 0:
            arrays.update(s=np.asarray(rd.s_params).reshape(-1),
                          se=np.asarray(rd.s_params_long).reshape(-1),
                          plain_s=np.asarray(plain).reshape(-1))
            report = rd
    solve_wall = time.perf_counter() - t0
    # The lazy public report supplies product W2, WE and all retained poles.
    t = time.perf_counter()
    report_data = asdict(report.report)
    report_wall = time.perf_counter() - t
    np.savez(out.with_suffix(".npz"), **arrays)
    write(out.with_suffix(".json"), dict(steps=n, solve_wall_s=solve_wall,
          report_wall_s=report_wall, wall_s=solve_wall + report_wall,
          tangent_wall_s=timings, report=report_data,
          peak_device_bytes=er._device_peak_bytes(), peak_host_bytes=er._maxrss_bytes()))
    print("H_PRODUCT", board, n, solve_wall + report_wall, flush=True)
    jax.clear_caches()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boards", nargs="+", choices=BOARDS, default=["1", "2"])
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--worker", choices=BOARDS)
    p.add_argument("--steps", type=int)
    p.add_argument("--product-max-tau", type=float, default=.5,
                   help="product-only cap; lane completion retains the declared 0.5 tau rung")
    a = p.parse_args()
    a.boards = sorted(set(a.boards))
    if not 0 < a.product_max_tau <= .5:
        p.error("--product-max-tau must lie in (0, 0.5]")
    import jax
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", "default")
    if jax.__version__ != "0.10.2":
        raise RuntimeError(f"H requires JAX 0.10.2, got {jax.__version__}")
    if not a.cpu_smoke and not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError("H full acquisition requires a GPU")
    if a.worker:
        acquire(a.worker, a.steps, es.sparam_freqs(), a.out, a.cpu_smoke)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "h_run.json", dict(environment=hs.environment(), boards=a.boards,
          cpu_smoke=a.cpu_smoke, product_max_tau_s=a.product_max_tau,
          board2_qd=BOARDS["2"][1], board2_formula_qd=QD2,
          board2_formula_f_hz=F2,
          board2_status="included" if "2" in a.boards else
          "not requested"))
    for board in a.boards:
        print("H_BOARD_START", board, flush=True)
        out = a.out / f"board_{board}"
        out.mkdir(exist_ok=True)
        _, info = build(board, a.cpu_smoke)
        dt = info["grid"]["dt_s"]
        nf = 512 if a.cpu_smoke else math.ceil(48e-9 / dt)
        for k in (1, 2):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", board,
                   "--steps", str(nf), "--out", str(out / f"floor_{k}")]
            if a.cpu_smoke:
                cmd.append("--cpu-smoke")
            with (out / f"floor_{k}.log").open("w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        y = np.load(out / "floor_1.npz")["y"]
        ident = hs.poles(y[:, :2], dt, nf // 2, nf)
        if not a.cpu_smoke and ident["selected"] is None:
            raise RuntimeError("no loaded TM110 identified; cannot fix tau_s")
        tau = (1 / ident["selected"]["decay_per_s"] if not a.cpu_smoke else 32 * dt)
        freqs, digest = freeze_bins(out, ident, a.cpu_smoke)
        from h_analyse import measure_floor
        floor = measure_floor(out, dt, freqs)
        print("H_FLOOR", board, floor["value_relative"], floor["gradient_relative"], flush=True)
        plain = [256] if a.cpu_smoke else [math.ceil(k * tau / dt) for k in range(1, 9)]
        completed = [512] if a.cpu_smoke else completed_steps(tau, dt)
        nr, nw = (640, 576) if a.cpu_smoke else (math.ceil(16 * tau / dt), math.ceil(12 * tau / dt))
        write(out / "plan.json", dict(board=board, dt=dt, tau_s=tau, bins_sha256=digest,
              product_max_tau_s=a.product_max_tau,
              identification=ident, pulse=info["pulse"], plain_steps=plain, completed_steps=completed,
              reference_steps=nr, reference_witness_steps=nw, cpu_smoke=a.cpu_smoke,
              timing_policy="independent record acquisition per distinct rung; value plus two JVPs and analysis timed; compile included",
              smoke_overrides="512-step floor, 640-step reference, 576-step witness, short pulse, four bins"
              if a.cpu_smoke else None))
        acquire(board, nr, freqs, out / "reference", a.cpu_smoke)
        for n in sorted(set(plain + completed)):
            acquire(board, n, freqs, out / f"record_{n}", a.cpu_smoke)
        for n in completed:
            # CPU plumbing has explicit tiny record lengths, not physical tau rungs.
            if above_product_cap(n, tau, dt, a.product_max_tau, tiny=a.cpu_smoke):
                write(out / f"product_{n}.json", dict(steps=n,
                      status=f"not run: declared product cap {a.product_max_tau:g} tau_s",
                      product_max_tau_s=a.product_max_tau))
                continue
            product(board, n, freqs, out / f"product_{n}", a.cpu_smoke)
        print("H_ACQUIRED", board, "bins_sha256", digest, flush=True)
        
        # before touching the next; a later failure cannot skip its analysis.
        subprocess.run([sys.executable, str(HERE / "h_analyse.py"), "--out", str(a.out),
                        "--boards", board], check=True)
        if not (a.out / f"board_{board}_collected.json").is_file():
            raise RuntimeError(f"board {board} analysis did not collect its outputs")
        jax.clear_caches()


if __name__ == "__main__":
    main()
