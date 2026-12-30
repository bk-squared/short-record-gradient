"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import contextlib
import io
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from _paths import source_checkout
REPO_ROOT = source_checkout()
for _p in (str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e1_scene  # noqa: E402  (E1's helpers: yee_location, predict_wire_port_cells, ...)

DECLARATION = ('')

MM = 1.0e-3


BOX_DRAWN_M = (24.0 * MM, 23.0 * MM, 10.0 * MM)
DX_M = 0.5 * MM
EPS_R_FILL = 2.2
F_LOSS_HZ = 9.5e9                    # tan(delta) = 1/Q_d is set at this frequency
Q_D_BOARDS = (1000.0, 3000.0)
RECORD_TAU_D = 8.0
PORT_POSITION_M = (6.0 * MM, 7.5 * MM, 0.0)
PORT_EXTENT_M = 1.5 * MM
PORT_IMPEDANCE_OHM = 50.0
F_LO_HZ, F_STEP_HZ, N_FREQS = 5.5e9, 2.0e7, 251
BAND_HZ = (5.5e9, 10.5e9)
TM_MODES = ((1, 1), (2, 1), (1, 2))  # TM110, TM210, TM120

# ---- open choices, fixed here before any E4 number (module docstring) ------------
FREQ_MAX_HZ = 12.0e9
PULSE_F0_HZ = 8.0e9
PULSE_BANDWIDTH = math.sqrt(2.0)
PULSE_CUTOFF = 4.5


FIELD_PROBES = (
    ("ez_far_antinode", "ez", (18.0 * MM, 17.0 * MM, 5.0 * MM)),
    ("ez_mid_centre", "ez", (12.0 * MM, 11.5 * MM, 5.0 * MM)),
    ("hy_corner", "hy", (22.0 * MM, 3.0 * MM, 8.0 * MM)),
)
FIELD_PROBE_NAMES = tuple(n for n, _c, _p in FIELD_PROBES)
METHOD_CHANNELS = ("V_port", "I") + FIELD_PROBE_NAMES


def eps0():
    from rfx.core.yee import EPS_0
    return float(EPS_0)


def c0():
    from rfx.nonuniform import C0
    return float(C0)


def sigma_fill(q_d):
    """``tan(delta) * 2 pi F_LOSS * eps0 * eps_r`` with ``tan(delta) = 1/Q_d`` (S/m)."""
    return (1.0 / float(q_d)) * 2.0 * math.pi * F_LOSS_HZ * eps0() * EPS_R_FILL


def tau_d(q_d):
    """Simulation input or post-processing routine."""
    return float(q_d) / (math.pi * F_LOSS_HZ)


def record_seconds(q_d, record_tau_d=RECORD_TAU_D):
    return record_tau_d * tau_d(q_d)


def record_steps(q_d, dt, record_tau_d=RECORD_TAU_D):
    """``ceil(R / dt)`` samples (steps 0 .. n-1 cover ``[0, R)``)."""
    return int(math.ceil(record_seconds(q_d, record_tau_d) / float(dt) - 1e-9))


def sparam_freqs():
    """5.5-10.5 GHz, 20 MHz, 251 bins (float64, exact multiples of 20 MHz)."""
    return F_LO_HZ + F_STEP_HZ * np.arange(N_FREQS, dtype=np.float64)


def make_pulse():
    from rfx.sources.sources import GaussianPulse
    return GaussianPulse(f0=PULSE_F0_HZ, bandwidth=PULSE_BANDWIDTH, cutoff=PULSE_CUTOFF)


def pulse_facts(waveform, dt):
    """Spectrum over the band relative to its peak, and when the pulse is gone."""
    tau = float(waveform.tau)
    t0 = float(waveform.t0)
    f = sparam_freqs()
    x = 2.0 * np.pi * f * tau
    mag = x * np.exp(-x ** 2 / 4.0)
    peak = math.sqrt(2.0) * math.exp(-0.5)
    t = np.arange(int(math.ceil(3.0e-9 / dt))) * dt
    a = (t - t0) / tau
    s = np.abs(-2.0 * a * np.exp(-a ** 2))
    s_peak = float(s.max())
    above = np.where(s > 1e-6 * s_peak)[0]
    return {
        "type": type(waveform).__name__, "f0_hz": float(waveform.f0),
        "bandwidth": float(waveform.bandwidth), "cutoff": float(waveform.cutoff),
        "tau_s": tau, "t0_s": t0,
        "spectrum_peak_hz": math.sqrt(2.0) / (2.0 * math.pi * tau),
        "spectrum_band_min_db_rel_peak": float(20 * np.log10(mag.min() / peak)),
        "spectrum_band_max_db_rel_peak": float(20 * np.log10(mag.max() / peak)),
        "last_sample_above_1e-6_of_peak_s": float(t[above[-1]]) if above.size else None,
    }


def closed_form_tm(a, b, eps_r=EPS_R_FILL, modes=TM_MODES):
    """TM_mn0 of an a x b PEC box: ``c / (2 sqrt(eps_r)) sqrt((m/a)^2 + (n/b)^2)``."""
    v = c0() / math.sqrt(eps_r)
    return {f"TM{m}{n}0": 0.5 * v * math.sqrt((m / a) ** 2 + (n / b) ** 2) for m, n in modes}


def yee_lattice_tm(a, b, dx, dy, dt, eps_r=EPS_R_FILL, modes=TM_MODES):
    """Simulation input or post-processing routine."""
    v = c0() / math.sqrt(eps_r)
    out = {}
    for m, n in modes:
        rhs = (math.sin(0.5 * m * math.pi / a * dx) / dx) ** 2 \
            + (math.sin(0.5 * n * math.pi / b * dy) / dy) ** 2
        s = v * dt * math.sqrt(rhs)
        out[f"TM{m}{n}0"] = 2.0 * math.asin(s) / (2.0 * math.pi * dt)
    return out


def other_modes_below(a, b, c, f_top_hz=13.0e9, eps_r=EPS_R_FILL):
    """Every TE/TM_mnp of the box below ``f_top_hz`` (context for the pole lists)."""
    v = c0() / math.sqrt(eps_r)
    rows = []
    for m in range(0, 6):
        for n in range(0, 6):
            for p in range(0, 3):
                f = 0.5 * v * math.sqrt((m / a) ** 2 + (n / b) ** 2 + (p / c) ** 2)
                if f <= 0 or f > f_top_hz:
                    continue
                kinds = []
                if m > 0 and n > 0:
                    kinds.append("TM")              # TM_mnp needs m, n >= 1
                if p > 0 and (m > 0 or n > 0):
                    kinds.append("TE")              # TE_mnp needs p >= 1, (m, n) != 0
                for kd in kinds:
                    rows.append({"mode": f"{kd}{m}{n}{p}", "f_hz": f})
    rows.sort(key=lambda r: r["f_hz"])
    return rows


# ---------------------------------------------------------------------------
# Realized walls: the boundary contract's two-step measurement on THIS board
# ---------------------------------------------------------------------------

def measure_realized_walls(sim):
    """Simulation input or post-processing routine."""
    import jax

    from tests.contracts.boundary_compare import classify, departures
    from tests.contracts.boundary_fields import measured_fields, observe_scans

    grid = sim._build_nonuniform_grid()
    records = []
    buf = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(buf), \
            contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        with observe_scans(records):
            r = sim.run(n_steps=2, compute_s_params=False)
            jax.block_until_ready(r.time_series)
            jax.effects_barrier()
    fields, psi, reference = measured_fields(records, grid, "nonuniform")
    faces = classify(fields, grid, psi, reference)
    deps = departures(sim.boundary_model(), grid, faces, "nonuniform")
    whole = {}
    for axis, a in enumerate("xyz"):
        tangent_e = [i for i in range(3) if i != axis]
        for side, (e_idx, in_idx) in (("lo", (0, 1)), ("hi", (-1, -2))):
            sel_face = [slice(None)] * 3
            sel_face[axis] = e_idx
            sel_in = [slice(None)] * 3
            sel_in[axis] = in_idx
            face_max = max(float(np.max(np.abs(fields[v][tangent_e][(slice(None), *sel_face)])))
                           for v in (0, 1))
            in_max = min(float(np.max(np.abs(fields[v][tangent_e][(slice(None), *sel_in)])))
                         for v in (0, 1))
            whole[f"{a}_{side}"] = {"tangential_E_max_on_whole_face": face_max,
                                    "tangential_E_max_on_first_interior_plane": in_max,
                                    "wall_exact_on_whole_face": bool(face_max == 0.0 and in_max > 0.0)}
    planes = {k: float(v["e_plane_m"]) for k, v in faces.items()}
    realized_box = (planes["x_hi"] - planes["x_lo"], planes["y_hi"] - planes["y_lo"],
                    planes["z_hi"] - planes["z_lo"])
    keep = ("e_zero", "h_zero", "e_plane_m", "e_zero_planes_m", "absorbs", "coupled")
    return {
        "how": ("tests/contracts/boundary_fields.observe_scans + boundary_compare.classify / "
                "departures on this board's own sim.run (graded lane), 12 seeded patterns, 2 steps"),
        "faces": {k: {kk: v[kk] for kk in keep} for k, v in faces.items()},
        "departures_from_declared": deps,
        "whole_face": whole,
        "all_walls_exact_on_whole_face": all(v["wall_exact_on_whole_face"] for v in whole.values()),
        "realized_box_m": list(realized_box),
        "realized_box_minus_drawn_m": [r - d for r, d in zip(realized_box, BOX_DRAWN_M)],
        "n_scan_records": len(records),
    }


# ---------------------------------------------------------------------------
# The board
# ---------------------------------------------------------------------------

def fill_realized(sim, grid):
    """The fill as the runner assembles it: eps_r / sigma per cell, and its extent."""
    from rfx.runners.nonuniform import assemble_materials_nu

    materials, debye, lorentz, _pec = assemble_materials_nu(
        sim, grid, sheet_specs=[], pec_sheets=[], pec_wires=[])
    if debye is not None or lorentz is not None:
        raise RuntimeError("the board has a dispersive material; E4 assumes none")
    eps = np.asarray(materials.eps_r)
    sig = np.asarray(materials.sigma)
    fill = eps > 1.0 + 1e-6
    ii, jj, kk = np.where(fill)
    nx, ny, nz = eps.shape
    real_cells = np.zeros_like(fill)
    real_cells[: nx - 1, : ny - 1, : nz - 1] = True
    return eps, sig, fill, {
        "array_shape": [int(nx), int(ny), int(nz)],
        "fill_n_cells": int(fill.sum()),
        "fill_index_span": {"i": [int(ii.min()), int(ii.max())], "j": [int(jj.min()), int(jj.max())],
                            "k": [int(kk.min()), int(kk.max())]},
        "fill_is_every_real_cell": bool(np.array_equal(fill, real_cells)),
        "eps_r_values_on_fill": sorted({float(v) for v in eps[fill]}),
        "sigma_values_on_fill_S_per_m": sorted({float(v) for v in sig[fill]}),
        "sigma_positive_equals_fill": bool(np.array_equal(sig > 0.0, fill)),
        "eps_r_values_off_fill": sorted({float(v) for v in np.unique(eps[~fill])}),
        "note": ("arrays are node-count shaped; the last index on each axis lies beyond the "
                 "last cell (outside the box) and carries eps_r 1"),
    }


def build_e4_scene(q_d, *, quiet=True, measure_walls=True, precision="float32", record_tau_d=RECORD_TAU_D):
    """Build the E4 board for ``Q_d``. Returns ``(sim, info)``.

    ``info`` holds every realized fact the run and the analysis record: the
    channel map of ``Result.time_series`` columns, realized probe and port
    indices, the fill, the walls (if ``measure_walls``), dt, and the closed-form
    mode frequencies of the realized box.
    """
    from rfx import Simulation
    from rfx.geometry.csg import Box
    from rfx.runners.nonuniform import pos_to_nu_index

    q_d = float(q_d)
    if q_d not in Q_D_BOARDS:
        raise ValueError(f"Q_d = {q_d} is not one of the declared boards {Q_D_BOARDS}")
    nz = int(round(BOX_DRAWN_M[2] / DX_M))
    dz_profile = np.full(nz, DX_M)
    sig = sigma_fill(q_d)
    buf = io.StringIO()
    ctx = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
    with ctx:
        sim = Simulation(freq_max=FREQ_MAX_HZ, domain=BOX_DRAWN_M, boundary="pec",
                         dx=DX_M, dz_profile=dz_profile, precision=precision)
        sim.add_material("e4_fill", eps_r=EPS_R_FILL, sigma=sig)
        sim.add(Box((0.0, 0.0, 0.0), BOX_DRAWN_M), material="e4_fill")
        waveform = make_pulse()
        sim.add_port(PORT_POSITION_M, "ez", impedance=PORT_IMPEDANCE_OHM,
                     extent=PORT_EXTENT_M, waveform=waveform)
    grid = sim._build_nonuniform_grid()

    channels = []
    for name, comp, p in FIELD_PROBES:
        sim.add_probe(position=p, component=comp)
        idx = tuple(int(v) for v in pos_to_nu_index(grid, p))
        channels.append({
            "name": name, "kind": "field_probe", "component": comp,
            "declared_position_m": [float(v) for v in p],
            "realized_index": list(idx),
            "realized_location_m": [float(v) for v in e1_scene.yee_location(grid, idx, comp)],
        })

    cells, mid = e1_scene.predict_wire_port_cells(grid, PORT_POSITION_M, PORT_EXTENT_M, "ez")
    specs = [(f"port_ez_cell{n}", "ez", cell) for n, cell in enumerate(cells)]
    mi, mj, mk = mid
    specs += [("port_hy_m", "hy", (mi, mj, mk)), ("port_hy_m_minus_x", "hy", (mi - 1, mj, mk)),
              ("port_hx_m", "hx", (mi, mj, mk)), ("port_hx_m_minus_y", "hx", (mi, mj - 1, mk))]
    for name, comp, idx in specs:
        p = e1_scene.position_of_index(grid, idx)
        realized = tuple(int(v) for v in pos_to_nu_index(grid, p))
        if realized != tuple(idx):
            raise RuntimeError(f"port-channel probe {name}: {p} resolves to {realized}, wanted {idx}")
        sim.add_probe(position=p, component=comp)
        channels.append({
            "name": name, "kind": "port_channel_probe", "component": comp,
            "declared_position_m": [float(v) for v in p], "realized_index": list(realized),
            "realized_location_m": [float(v) for v in e1_scene.yee_location(grid, realized, comp)],
        })

    lines = e1_scene._node_lines(grid)
    nx, ny, nzn = int(grid.nx), int(grid.ny), int(grid.nz)
    pads = {k: int(getattr(grid, k)) for k in
            ("pad_x_lo", "pad_x_hi", "pad_y_lo", "pad_y_hi", "pad_z_lo", "pad_z_hi")}
    dt = float(grid.dt)
    _eps, _sig, _fill, fill_info = fill_realized(sim, grid)
    if not fill_info["fill_is_every_real_cell"]:
        raise RuntimeError(f"the fill is not every real cell of the box: {fill_info}")

    info = {
        "declaration": DECLARATION,
        "q_d": q_d, "tau_d_s": tau_d(q_d), "record_R_s": record_seconds(q_d, record_tau_d),
        "record_R_steps": record_steps(q_d, dt, record_tau_d),
        "fill": {"eps_r": EPS_R_FILL, "tan_delta": 1.0 / q_d, "at_hz": F_LOSS_HZ,
                 "sigma_declared_S_per_m": sig, "eps0": eps0(), "realized": fill_info},
        "freq_max_hz": float(sim._freq_max),
        "band_hz": list(BAND_HZ), "n_freqs": N_FREQS, "f_step_hz": F_STEP_HZ,
        "pulse": pulse_facts(waveform, dt),
        "boundary": "pec (all six faces)",
        "dz_profile": {"n": nz, "value_m": DX_M, "constant": True},
        "port": {"position_m": list(PORT_POSITION_M), "extent_m": PORT_EXTENT_M,
                 "component": "ez", "impedance_ohm": PORT_IMPEDANCE_OHM,
                 "position_index": [int(v) for v in pos_to_nu_index(grid, PORT_POSITION_M)],
                 "predicted_cells": [list(c) for c in cells], "predicted_mid": list(mid)},
        "grid": {
            "type": type(grid).__name__, "shape_nodes": [nx, ny, nzn],
            "cells": [nx - 1, ny - 1, nzn - 1], "n_cells": (nx - 1) * (ny - 1) * (nzn - 1),
            "pads": pads, "dt_s": dt, "dx_m": float(grid.dx), "dy_m": float(grid.dy),
            "dz_min_m": float(np.min(np.asarray(grid.dz, dtype=np.float64))),
            "dz_max_m": float(np.max(np.asarray(grid.dz, dtype=np.float64))),
            "node_span_m": [[float(lines[a][0]), float(lines[a][-1])] for a in range(3)],
        },
        "channels": channels,
        "method_channels": list(METHOD_CHANNELS),
        "build_stdout": buf.getvalue(),
    }
    box = BOX_DRAWN_M
    if measure_walls:
        # measured on an identical, separately built board: the measurement patches
        # jax.lax.scan and steps its sim twice, and the returned sim stays untouched
        twin, _twin_info = build_e4_scene(q_d, quiet=True, measure_walls=False, precision=precision,
                                          record_tau_d=record_tau_d)
        walls = measure_realized_walls(twin)
        walls["measured_on"] = "an identical board built by the same call (not the returned sim)"
        info["walls"] = walls
        box = tuple(walls["realized_box_m"])
    info["closed_form_hz"] = {
        "box_used_m": list(box),
        "box_is": "realized (measured walls)" if measure_walls else "drawn (walls not measured)",
        "tm_mn0": closed_form_tm(box[0], box[1]),
        "tm_mn0_drawn_box": closed_form_tm(BOX_DRAWN_M[0], BOX_DRAWN_M[1]),
        "yee_lattice_tm_mn0_not_declared": yee_lattice_tm(box[0], box[1], float(grid.dx),
                                                          float(grid.dy), dt),
        "all_modes_below_13ghz_not_declared": other_modes_below(box[0], box[1], box[2]),
    }
    return sim, info


def print_realized(info):
    g = info["grid"]
    print(f"E4 board Q_d = {info['q_d']:g}: tau_d = {info['tau_d_s'] * 1e9:.3f} ns, R = "
          f"{info['record_R_s'] * 1e9:.2f} ns = {info['record_R_steps']} steps")
    print(f"grid {g['type']} nodes {g['shape_nodes']} = {g['n_cells']:,} cells, pads {g['pads']}, "
          f"dt = {g['dt_s']:.6e} s, dz in [{g['dz_min_m'] * 1e3:.4f}, {g['dz_max_m'] * 1e3:.4f}] mm, "
          f"node spans {[[round(a * 1e3, 4), round(b * 1e3, 4)] for a, b in g['node_span_m']]} mm")
    f = info["fill"]
    print(f"fill: eps_r {f['realized']['eps_r_values_on_fill']}, sigma "
          f"{f['realized']['sigma_values_on_fill_S_per_m']} S/m (declared {f['sigma_declared_S_per_m']:.6e}), "
          f"{f['realized']['fill_n_cells']} cells, every real cell: {f['realized']['fill_is_every_real_cell']}")
    p = info["pulse"]
    print(f"pulse {p['type']} f0 {p['f0_hz'] / 1e9:g} GHz bw {p['bandwidth']:.4f} cutoff {p['cutoff']}: "
          f"spectrum peak {p['spectrum_peak_hz'] / 1e9:.3f} GHz, band {p['spectrum_band_min_db_rel_peak']:.2f}"
          f"..{p['spectrum_band_max_db_rel_peak']:.2f} dB of peak; below 1e-6 of peak after "
          f"{p['last_sample_above_1e-6_of_peak_s'] * 1e9:.3f} ns")
    if "walls" in info:
        w = info["walls"]
        print("walls (measured, tangential E exactly zero): "
              + ", ".join(f"{k} {v['e_plane_m'] * 1e3:.4f} mm" for k, v in w["faces"].items())
              + f"; whole-face exact: {w['all_walls_exact_on_whole_face']}; departures "
              f"{w['departures_from_declared']}; realized box "
              f"{[round(v * 1e3, 6) for v in w['realized_box_m']]} mm")
    cf = info["closed_form_hz"]
    print(f"closed form ({cf['box_is']}): "
          + ", ".join(f"{k} {v / 1e9:.4f} GHz" for k, v in cf["tm_mn0"].items())
          + " | Yee lattice: " + ", ".join(f"{k} {v / 1e9:.4f}" for k, v in
                                           cf["yee_lattice_tm_mn0_not_declared"].items()))
    pt = info["port"]
    print(f"wire port at {[round(v * 1e3, 4) for v in pt['position_m']]} mm, extent "
          f"{pt['extent_m'] * 1e3:.3f} mm: predicted Ez edges {pt['predicted_cells']}, mid "
          f"{pt['predicted_mid']}")
    for ch in info["channels"]:
        loc = ", ".join(f"{v * 1e3:.3f}" for v in ch["realized_location_m"])
        print(f"  {ch['name']:<20} {ch['component']}  index {ch['realized_index']}  sampled at ({loc}) mm")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build the E4 board and print what it realizes.")
    ap.add_argument("--q-d", type=float, default=Q_D_BOARDS[0], choices=Q_D_BOARDS)
    a = ap.parse_args()
    _sim, _info = build_e4_scene(a.q_d, quiet=True)
    print_realized(_info)
