"""D initial design only. The sole gradient comparison is the requested 2T setup witness.
No optimizer, completed/plain comparison, W2 extraction, or rho_g.
"""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import contextlib
import io
import warnings
import math
import time
from pathlib import Path

import numpy as np
import h_smoke as hs
import e1_scene
import e4_scene as es

INSERT_MM = ((8., 8., 2.), (15.5, 15.5, 7.5))
ND = 16
OUTPUT_MM = (18., 15.5, 0.)
QD = 4201.0825  # Round21: half H board-2 Qd; symmetric weak probes
# Graded forward() uses these 50 bins; passing port_s11_freqs is refused.
FREQS = np.linspace(es.FREQ_MAX_HZ/10, es.FREQ_MAX_HZ, 50).astype(np.float32)


def build(dx=es.DX_M):
    from rfx import Simulation
    from rfx.geometry.csg import Box
    sim = Simulation(freq_max=es.FREQ_MAX_HZ, domain=es.BOX_DRAWN_M, boundary="pec",
                     dx=dx, dz_profile=np.full(round(.01/dx), dx), precision=hs.SIM_PRECISION)
    sim.add_material("fill", eps_r=2.2, sigma=es.sigma_fill(QD))
    sim.add(Box((0., 0., 0.), es.BOX_DRAWN_M), material="fill")
    ports = [(es.PORT_POSITION_M, es.PORT_EXTENT_M, True),
             (tuple(x*1e-3 for x in OUTPUT_MM), .5e-3, False)]
    grid = sim._build_nonuniform_grid()
    layouts, probe_names = [], []
    for pi, (pos, extent, excite) in enumerate(ports):
        sim.add_port(pos, "ez", impedance=50., extent=extent,
                     excite=excite, waveform=es.make_pulse() if excite else None)
        cells, mid = e1_scene.predict_wire_port_cells(grid, pos, extent, "ez")
        specs = [(f"port_ez_cell{k}", "ez", c) for k, c in enumerate(cells)]
        i,j,k = mid
        specs += [("port_hy_m", "hy", (i,j,k)), ("port_hy_m_minus_x", "hy", (i-1,j,k)),
                  ("port_hx_m", "hx", (i,j,k)), ("port_hx_m_minus_y", "hx", (i,j-1,k))]
        start = len(probe_names)
        for name, comp, idx in specs:
            sim.add_probe(position=e1_scene.position_of_index(grid, idx), component=comp)
            probe_names.append(f"p{pi}_{name}")
        layouts.append((start, len(probe_names), [s[0] for s in specs]))
    for name, comp, pos in es.FIELD_PROBES:
        sim.add_probe(position=pos, component=comp)
        probe_names.append(name)
    from rfx.nonuniform import position_to_index
    box = tuple(tuple(x*1e-3 for x in c) for c in INSERT_MM)
    lo, hi = (position_to_index(grid, c) for c in box)
    shape = tuple(int(hi[d])-int(lo[d])+1 for d in range(3))
    # 4 x 4 x 1 blocks, direct eps_r parameters; homogeneous initialization
    # makes run() geometry exactly the same material as the design-box initial state.
    ix = np.minimum(np.arange(shape[0])*4//shape[0], 3)
    iy = np.minimum(np.arange(shape[1])*4//shape[1], 3)
    block_map = np.broadcast_to(ix[:, None, None]*4+iy[None, :, None], shape).copy()
    info = dict(ports=[dict(position_mm=[x*1e3 for x in p], extent_mm=e*1e3,
                           excite=a, impedance_ohm=50.) for p,e,a in ports],
                N_d=ND, blocks=[4,4,1], insert_box_mm=INSERT_MM, array_shape=shape,
                resolved_lo=list(map(int,lo)), resolved_hi_inclusive=list(map(int,hi)),
                initial_eps_r=2.2, initialization="insert initialized to background permittivity",
                background_eps_r=2.2, tan_delta_at_9p5GHz=1/QD,
                sigma_S_m=es.sigma_fill(QD), dx_m=dx, dt_s=float(grid.dt), freqs_hz=FREQS.tolist())
    return sim, info, box, block_map, layouts, probe_names


def port_channels(r, layouts):
    import e2_run
    out = []
    for pi, (start, stop, names) in enumerate(layouts):
        pm = e2_run.port_meta(r.wire_port_sparams[pi][0])
        ch, _ = hs.em.method_channels(np.asarray(r.time_series)[:, start:stop], names,
            pm["live"], pm["d_par"], pm["mid"], pm["dz_mid"], pm["dual_x"], pm["dual_y"], ())
        out.append(ch)
    return np.concatenate(out, axis=1)


def proposed_bands(f_init):
    centre, width = 1.04*f_init, .07*f_init
    pb = (centre-width/2, centre+width/2)
    sb = ((.85*centre, .92*centre), (1.08*centre, 1.15*centre))
    p = (FREQS >= pb[0]) & (FREQS <= pb[1])
    s = np.zeros(len(FREQS), dtype=bool)
    for low, high in sb:
        s |= (FREQS >= low) & (FREQS <= high)
    if p.sum() < 2 or s.sum() < 2:
        raise RuntimeError('')
    return dict(status='', f0_hz=centre, B_hz=width,
                centre_shift_fraction=.04, passband_hz=pb, stopbands_hz=sb,
                passband_bins_hz=FREQS[p].tolist(), stopband_bins_hz=FREQS[s].tolist(),
                objective="mean passband 10log10(|S21|^2) minus mean union stopbands 10log10(|S21|^2)",
                quadrature="equal-weight mean on public graded forward's 50-bin grid"), p, s


def gradient(sim, box, block_map, n, p_mask, s_mask, *, completed=False):
    import jax
    import jax.numpy as jnp
    from rfx.ringdown import RingdownSpec
    initial = jnp.full((ND,), 2.2, dtype=jnp.float32)
    chunk = max(1, int(math.sqrt(n)))
    def objective(params):
        r = sim.forward(design_box=box, design_eps_override=params[jnp.asarray(block_map)],
                        n_steps=n, checkpoint=True, checkpoint_every=chunk,
                        ringdown=RingdownSpec() if completed else None)
        S = r.ringdown.s_params if completed else r.s_params
        db = 10*jnp.log10(jnp.maximum(jnp.abs(S[1,0])**2, jnp.finfo(jnp.float32).tiny))
        J = jnp.mean(db[p_mask])-jnp.mean(db[s_mask])
        return J, r.time_series
    fn = jax.jit(jax.value_and_grad(objective, has_aux=True))
    t = time.perf_counter()
    exe = fn.lower(initial).compile()
    compile_s = time.perf_counter()-t
    t = time.perf_counter()
    (_, raw), g = jax.block_until_ready(exe(initial))
    first = time.perf_counter()-t
    t = time.perf_counter()
    (_, raw), g = jax.block_until_ready(exe(initial))
    warm = time.perf_counter()-t
    raw, g = np.asarray(raw), np.asarray(g)
    if not np.isfinite(g).all():
        raise RuntimeError("nonfinite initial-design gradient")
    from rfx.sources.waveguide_port import settling_db_from_named_records
    settling = float(settling_db_from_named_records([(f"probe_{i}", raw[:,i]) for i in range(raw.shape[1])]))
    timing = dict(n_steps=n, completed=completed, compile_s=compile_s, first_execute_s=first,
                  warm_execute_s=warm, warm_s_per_step=warm/n, checkpoint_every=chunk,
                  peak_device_bytes=hs.er._device_peak_bytes(), settling_db=settling)
    return g, raw, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--precision-policy", type=Path)
    ap.add_argument("--allow-product-internal-checks", action="store_true",
                    help="requires explicit exception to no-W2; run early stop computes W2 internally")
    ap.add_argument("--max-TB-ns", type=float, default=800.)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import jax
    if a.precision_policy:
        hs.apply_precision_policy(a.precision_policy)
    sim, info, box, block_map, layouts, names = build()
    report = dict(environment=hs.environment(), initial_design=info, measurements=[],
                  scope="initial design only; no optimization", interpretation='')
    hs.write(a.out/"d_smoke.json", report)
    if a.dry_run:
        _, p, s = proposed_bands(6.08e9)
        g, raw, timing = gradient(sim, box, block_map, 64, p, s)
        report["dry_run"] = dict(steps=64, raw_shape=raw.shape, grad_shape=g.shape,
                                  finite=bool(np.isfinite(g).all()), timing=timing,
                                  note="CPU plumbing only; no reported gradient norm or setup measurement")
        hs.write(a.out/"d_smoke.json", report)
        return
    if not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError("GPU required for measurements")
    dt = info["dt_s"]
    n = math.ceil(32e-9/dt)
    r = sim.run(n_steps=n, compute_s_params=True, s_param_freqs=FREQS)
    y = port_channels(r, layouts)
    np.savez(a.out/"initial_record.npz", raw=np.asarray(r.time_series), ports=y, dt=dt)
    ident = hs.poles(y, dt, n//2, n)
    report["initial_identification"] = ident
    print("D_INITIAL_IDENTIFIED", flush=True)
    hs.write(a.out/"d_smoke.json", report)
    mode = ident["selected"]
    if mode is None or not 200 <= mode["Q"] <= 1000:
        report["status"] = ''
        hs.write(a.out/"d_smoke.json", report)
        return
    bands, pm, sm = proposed_bands(mode["f_hz"])
    report["proposed_bands"] = bands
    if a.allow_product_internal_checks:
        from rfx.ringdown import RingdownSpec
        # Product warnings may contain witness values. Suppress them and all
        # run stdout/stderr; retain only the three explicitly requested fields.
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            stopped = sim.run(n_steps=math.ceil(128e-9/dt), compute_s_params=True,
                             s_param_freqs=FREQS, ringdown=RingdownSpec(), until_identified=True)
        st = stopped.ringdown.stop
        stop_n = int(st.n_stop)
        # Do not serialize report/checks: these contain unrequested witnesses.
        report["early_stop"] = dict(fired=bool(st.fired), steps=stop_n, ns=stop_n*dt*1e9)
        if st.fired:
            ta = stop_n
            report["T_A"] = dict(steps=ta, ns=ta*dt*1e9, rule="un-padded initial-design stop time, per user item D")
            _, _, report["forward_grad_T_A"] = gradient(sim, box, block_map, ta, pm, sm, completed=True)
    else:
        report["early_stop"] = {"status":"not run: literal no-W2 rule; explicit exception required"}
    hs.write(a.out/"d_smoke.json", report)
    # Fixed, bounded geometric setup search, based on measured decay; never an optimizer.
    tau = mode["Q"]/(math.pi*mode["f_hz"])
    n = math.ceil(6*tau/dt)
    while n*dt <= a.max_TB_ns*1e-9:
        g, raw, timing = gradient(sim, box, block_map, n, pm, sm)
        row = dict(T_steps=n, T_ns=n*dt*1e9, T_timing=timing)
        report["measurements"].append(row)
        print("D_SETUP_RECORD", n, flush=True)
        hs.write(a.out/"d_smoke.json", report)
        if timing["settling_db"] <= -40:
            g2, _, t2 = gradient(sim, box, block_map, 2*n, pm, sm)
            denom = float(np.linalg.norm(g2.astype(np.float64)))
            change = float(np.linalg.norm(g2.astype(np.float64)-g.astype(np.float64))/denom) if denom else None
            row.update(twoT_timing=t2, setup_1181_relative_change=change,
                       setup_1181_rule="||g(2T)-g(T)||2 / ||g(2T)||2 <= 0.02; initial J only")
            if change is not None and change <= .02:
                report["T_B"] = dict(steps=n, ns=n*dt*1e9,
                    gradient_norm=float(np.linalg.norm(g.astype(np.float64))),
                    gradient_parameters="16 direct block eps_r values; Euclidean norm",
                    timing=timing, setup_1181_relative_change=change)
                np.savez(a.out/"TB_record.npz", raw=raw, dt=dt)
                break
        hs.write(a.out/"d_smoke.json", report)
        n = math.ceil(1.5*n)
        jax.clear_caches()
    report["status"] = "setup measured" if "T_B" in report else ''
    hs.write(a.out/"d_smoke.json", report)
    print("D_SMOKE_DONE", flush=True)


if __name__ == "__main__":
    main()
