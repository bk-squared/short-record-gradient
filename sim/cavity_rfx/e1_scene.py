"""Simulation input or post-processing routine."""

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

from _paths import source_checkout
REPO_ROOT = source_checkout()
TUTORIAL = REPO_ROOT / "examples" / "tutorials" / "patch_antenna_demo.py"


PORT_IMPEDANCE_OHM = 50.0
TUTORIAL_NUM_PERIODS_EXPECTED = 125     
FREQ_MAX_EXPECTED_HZ = 4.0e9
DX_EXPECTED_M = 2.0e-3

MM = 1.0e-3

# Order here is the order of the columns of Result.time_series for the five
# field probes. Offsets are in metres, from the symbols in the docstring.
FIELD_PROBES = (
    # name, component, (x-rule, y-rule, z-rule)
    ("ez_sub_edge", "ez"),
    ("ex_above_centre", "ex"),
    ("ez_gnd_edge", "ez"),
    ("ez_near_cpml", "ez"),
    ("hy_sub_centre", "hy"),
)


def _load_tutorial():
    """Import the tutorial as a module (it is not a package member)."""
    import importlib.util

    if not TUTORIAL.is_file():
        raise FileNotFoundError(f"tutorial not found at {TUTORIAL}")
    name = "_acc_e1_patch_antenna_demo"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TUTORIAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tutorial_constants():
    """The tutorial's own numbers this lane depends on, read from the module."""
    mod = _load_tutorial()
    return {
        "DX": float(mod.DX),
        "NUM_PERIODS": float(mod.NUM_PERIODS),
        "PATCH_W": float(mod.PATCH_W),
        "PATCH_L": float(mod.PATCH_L),
        "SUB_THICK": float(mod.SUB_THICK),
        "SUB_EPS_R": float(mod.SUB_EPS_R),
        "TAN_DELTA": float(mod.TAN_DELTA),
        "GP_SIZE": float(mod.GP_SIZE),
        "FEED_OFFSET_X": float(mod.FEED_OFFSET_X),
        "MARGIN_XY": float(mod.MARGIN_XY),
        "AIR_BELOW": float(mod.AIR_BELOW),
        "AIR_ABOVE": float(mod.AIR_ABOVE),
        "N_CPML": int(mod.N_CPML),
        "N_SUB": int(mod.N_SUB),
        "F_DESIGN": float(mod.F_DESIGN),
    }


def declared_probe_positions(c, z_gnd, z_patch):
    """Simulation input or post-processing routine."""
    dom = c["GP_SIZE"] + 2.0 * c["MARGIN_XY"]
    cx = cy = dom / 2.0
    z_mid = z_gnd + c["SUB_THICK"] / 2.0
    pos = {
        "ez_sub_edge": (cx + c["PATCH_W"] / 2.0 - 3.0 * MM, cy + 7.0 * MM, z_mid),
        "ex_above_centre": (cx + 1.0 * MM, cy + 1.0 * MM, z_patch + 5.0 * MM),
        "ez_gnd_edge": (cx + c["GP_SIZE"] / 2.0 + 1.0 * MM, cy + 7.0 * MM, z_gnd),
        "ez_near_cpml": (dom - 10.0 * MM, cy + 7.0 * MM, z_patch + 5.0 * MM),
        "hy_sub_centre": (cx + 1.0 * MM, cy + 7.0 * MM, z_mid),
    }
    return pos


# Yee offsets of each component from its (i, j, k) node, in half cells.
_YEE_HALF = {
    "ex": (1, 0, 0), "ey": (0, 1, 0), "ez": (0, 0, 1),
    "hx": (0, 1, 1), "hy": (1, 0, 1), "hz": (1, 1, 0),
}


def _node_lines(grid):
    """Exact float64 node coordinates of every padded index, domain metres."""
    from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid

    co = coords_from_nonuniform_grid(grid)
    return (np.asarray(co.x, dtype=np.float64),
            np.asarray(co.y, dtype=np.float64),
            np.asarray(co.z, dtype=np.float64))


def _cell_sizes(grid):
    """Float64 size of every padded cell: node-line differences (exact spine),
    and the stored size for the last cell, which has no node beyond it."""
    out = []
    for ln, d in zip(_node_lines(grid), (grid.dx_arr, grid.dy_arr, grid.dz)):
        sizes = np.asarray(d, dtype=np.float64).copy()
        sizes[: ln.size - 1] = np.diff(ln)
        out.append(sizes)
    return out


def yee_location(grid, idx, component):
    """Physical location (domain metres) of ``component`` sampled at ``idx``."""
    lines = _node_lines(grid)
    sizes = _cell_sizes(grid)
    loc = []
    for ax in range(3):
        base = float(lines[ax][idx[ax]])
        half = _YEE_HALF[component][ax]
        loc.append(base + 0.5 * half * float(sizes[ax][idx[ax]]))
    return tuple(loc)


def position_of_index(grid, idx):
    """A position that resolves exactly to padded index ``idx`` (its node)."""
    lines = _node_lines(grid)
    return tuple(float(lines[ax][idx[ax]]) for ax in range(3))


def predict_wire_port_cells(grid, position, extent, component="ez"):
    """The wire port's Ez edges and midpoint, with the runner's own helpers.

    Mirrors ``rfx/runners/nonuniform.py`` (the ``pe.extent is not None``
    branch): endpoint nodes by ``pos_to_nu_index``, the edge span by
    ``wire_port_edge_span``. Live/dead is decided in the run from the PEC edge
    masks; here every edge is assumed live, and ``e1_run.py`` compares the
    prediction with the run's own ``live_cells`` before trusting it.
    """
    from rfx.runners.nonuniform import pos_to_nu_index
    from rfx.sources.sources import wire_port_edge_span

    axis = {"ex": 0, "ey": 1, "ez": 2}[component]
    idx = pos_to_nu_index(grid, position)
    end = list(position)
    end[axis] += extent
    idx_end = pos_to_nu_index(grid, tuple(end))
    lo_k, hi_k = min(idx[axis], idx_end[axis]), max(idx[axis], idx_end[axis])
    first, last = wire_port_edge_span(grid, axis, lo_k, hi_k,
                                      float(position[axis]), float(end[axis]))
    cells = []
    for k in range(first, last + 1):
        c = list(idx)
        c[axis] = k
        cells.append(tuple(int(v) for v in c))
    mid = cells[len(cells) // 2]
    return cells, mid


def build_e1_scene(*, quiet=False):
    """Build the E1 scene. Returns ``(sim, info)``.

    ``info`` holds every realized fact the run records: the channel map of
    ``Result.time_series`` columns, the realized probe and port indices, the
    grid shape and dt.
    """
    mod = _load_tutorial()
    c = tutorial_constants()

    
    if abs(c["DX"] - DX_EXPECTED_M) > 1e-15:
        raise RuntimeError(f"tutorial DX = {c['DX']} m, declaration assumes 2 mm")
    if c["NUM_PERIODS"] != TUTORIAL_NUM_PERIODS_EXPECTED:
        raise RuntimeError(
            f"tutorial NUM_PERIODS = {c['NUM_PERIODS']}, the declaration's "
            f"31.25 ns record assumes {TUTORIAL_NUM_PERIODS_EXPECTED}")

    buf = io.StringIO()
    ctx = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
    with ctx:
        sim = mod.build_simulation()
    build_stdout = buf.getvalue()

    if abs(float(sim._freq_max) - FREQ_MAX_EXPECTED_HZ) > 1.0:
        raise RuntimeError(f"freq_max = {sim._freq_max}, declaration assumes 4 GHz")

    # 1. NTFF box out.
    had_ntff = sim._ntff is not None
    sim._ntff = None

    # 2. Soft source -> wire port. The tutorial adds exactly one soft source
    #    (a _PortEntry with impedance 0.0) and no port.
    soft = [p for p in sim._ports if float(p.impedance) == 0.0]
    others = [p for p in sim._ports if float(p.impedance) != 0.0]
    if len(soft) != 1 or others:
        raise RuntimeError(
            f"expected exactly one soft source and no port from the tutorial, "
            f"found {len(soft)} soft source(s) and {len(others)} other entries")
    src = soft[0]
    waveform = src.waveform
    feed_pos_src = tuple(float(v) for v in src.position)
    sim._ports = []

    # 3. Tutorial probe out.
    if len(sim._probes) != 1:
        raise RuntimeError(f"expected the tutorial's one probe, found {len(sim._probes)}")
    tutorial_probe = (tuple(float(v) for v in sim._probes[0].position),
                      sim._probes[0].component)
    sim._probes = []

    # Realized foil planes, from the tutorial's own realization reader.
    z_nodes, sheets, wall_planes = mod.realized_z_wall_planes(sim)
    if len(wall_planes) != 2:
        raise RuntimeError(f"expected two foil planes, realized {wall_planes}")
    z_gnd = float(z_nodes[wall_planes[0]])
    z_patch = float(z_nodes[wall_planes[1]])
    if abs((z_patch - z_gnd) - c["SUB_THICK"]) > 1e-9:
        raise RuntimeError(
            f"realized board {z_patch - z_gnd} m != declared {c['SUB_THICK']} m")

    dom = c["GP_SIZE"] + 2.0 * c["MARGIN_XY"]
    cx = cy = dom / 2.0
    feed_x, feed_y = cx + c["FEED_OFFSET_X"], cy
    if abs(feed_x - feed_pos_src[0]) > 1e-12 or abs(feed_y - feed_pos_src[1]) > 1e-12:
        raise RuntimeError(
            f"feed (x, y) recomputed as ({feed_x}, {feed_y}) but the tutorial's "
            f"source sat at {feed_pos_src[:2]}")

    port_pos = (feed_x, feed_y, z_gnd)
    port_extent = z_patch - z_gnd
    sim.add_port(position=port_pos, component="ez",
                 impedance=PORT_IMPEDANCE_OHM, extent=port_extent,
                 waveform=waveform)

    
    grid = sim._build_nonuniform_grid()
    from rfx.runners.nonuniform import pos_to_nu_index

    decl = declared_probe_positions(c, z_gnd, z_patch)
    channels = []
    for name, comp in FIELD_PROBES:
        p = decl[name]
        sim.add_probe(position=p, component=comp)
        idx = tuple(int(v) for v in pos_to_nu_index(grid, p))
        channels.append({
            "name": name, "kind": "field_probe", "component": comp,
            "declared_position_m": [float(v) for v in p],
            "realized_index": list(idx),
            "realized_location_m": [float(v) for v in yee_location(grid, idx, comp)],
        })

    # Port-channel probes at the exact node coordinates of their indices.
    cells, mid = predict_wire_port_cells(grid, port_pos, port_extent, "ez")
    port_probe_specs = []
    for n, cell in enumerate(cells):
        port_probe_specs.append((f"port_ez_cell{n}", "ez", cell))
    mi, mj, mk = mid
    port_probe_specs += [
        ("port_hy_m", "hy", (mi, mj, mk)),
        ("port_hy_m_minus_x", "hy", (mi - 1, mj, mk)),
        ("port_hx_m", "hx", (mi, mj, mk)),
        ("port_hx_m_minus_y", "hx", (mi, mj - 1, mk)),
    ]
    for name, comp, idx in port_probe_specs:
        p = position_of_index(grid, idx)
        realized = tuple(int(v) for v in pos_to_nu_index(grid, p))
        if realized != tuple(idx):
            raise RuntimeError(
                f"port-channel probe {name}: position {p} resolves to {realized}, "
                f"wanted {idx}")
        sim.add_probe(position=p, component=comp)
        channels.append({
            "name": name, "kind": "port_channel_probe", "component": comp,
            "declared_position_m": [float(v) for v in p],
            "realized_index": list(realized),
            "realized_location_m": [float(v) for v in yee_location(grid, realized, comp)],
        })

    # Realized facts.
    nx, ny, nz = int(grid.nx), int(grid.ny), int(grid.nz)
    pads = {k: int(getattr(grid, k)) for k in
            ("pad_x_lo", "pad_x_hi", "pad_y_lo", "pad_y_hi", "pad_z_lo", "pad_z_hi")}
    lines = _node_lines(grid)
    port_idx = pos_to_nu_index(grid, port_pos)
    info = {
        "tutorial": str(TUTORIAL.relative_to(REPO_ROOT)),
        "tutorial_constants": c,
        "tutorial_build_stdout": build_stdout,
        "removed": {
            "ntff_box": bool(had_ntff),
            "soft_source_position_m": list(feed_pos_src),
            "soft_source_component": src.component,
            "tutorial_probe": {"position_m": list(tutorial_probe[0]),
                               "component": tutorial_probe[1]},
        },
        "waveform": {"type": type(waveform).__name__,
                     "f0_hz": float(getattr(waveform, "f0", float("nan"))),
                     "bandwidth": float(getattr(waveform, "bandwidth", float("nan"))),
                     "amplitude": float(getattr(waveform, "amplitude", float("nan"))),
                     "cutoff": float(getattr(waveform, "cutoff", float("nan"))),
                     "tau_s": float(getattr(waveform, "tau", float("nan"))),
                     "t0_s": float(getattr(waveform, "t0", float("nan")))},
        "freq_max_hz": float(sim._freq_max),
        "z_gnd_m": z_gnd, "z_patch_m": z_patch,
        "z_wall_node_indices": [int(k) for k in wall_planes],
        "domain_xy_m": dom, "centre_xy_m": cx,
        "port": {
            "position_m": list(port_pos), "extent_m": port_extent,
            "component": "ez", "impedance_ohm": PORT_IMPEDANCE_OHM,
            "position_index": [int(v) for v in port_idx],
            "predicted_cells": [list(cc) for cc in cells],
            "predicted_mid": list(mid),
            "node_x_m_at_mid": float(lines[0][mi]),
            "node_y_m_at_mid": float(lines[1][mj]),
        },
        "grid": {
            "shape_padded": [nx, ny, nz],
            "cells_padded": nx * ny * nz,
            "pads": pads,
            "dt_s": float(grid.dt),
            "dx_boundary_m": float(grid.dx), "dy_boundary_m": float(grid.dy),
            "dz_min_m": float(np.min(np.asarray(grid.dz, dtype=np.float64))),
            "dz_max_m": float(np.max(np.asarray(grid.dz, dtype=np.float64))),
            "x_interior_span_m": [float(lines[0][pads["pad_x_lo"]]),
                                  float(lines[0][nx - pads["pad_x_hi"] - 1])],
            "z_interior_span_m": [float(lines[2][pads["pad_z_lo"]]),
                                  float(lines[2][nz - pads["pad_z_hi"] - 1])],
        },
        "channels": channels,
    }
    return sim, info


def rfx_wire_port_s11(v_port_dft, i_dft, *, z0, freqs, dt, v_dft=None,
                      meta=None):
    """S11 from a wire port's V_port and I DFTs, by rfx's OWN assembly call.

    The graded lane builds ``Result.s_params`` inline in
    ``rfx.nonuniform._assemble_nu_result`` (the driven-diagonal wave pair
    ``(V_port - Z0*I) / (V_port + Z0*I)``); there is no separate public
    function. So that no second copy of the formula exists, this calls that
    function with a minimal stand-in for its scan setup: one excited wire
    port with impedance ``z0``, and the four accumulators ``(v, i, v_inc,
    v_port)``. It reads only ``meta[4]`` (Z0) and ``meta[7]`` (excite) of
    the port metadata; ``meta`` may be the run's own tuple. JAX converts the
    inputs to its default dtype, so on a float32 JAX this is the same
    complex64 arithmetic the run performed.

    ``e1_run.py`` checks that this call on the run's own accumulators returns
    ``Result.s_params[0, 0, :]`` exactly.
    """
    from types import SimpleNamespace

    import jax.numpy as jnp
    from rfx.nonuniform import _assemble_nu_result

    freqs = np.asarray(freqs, dtype=np.float64)
    nf = freqs.size
    if meta is None:
        meta = (0, 0, 0, "ez", float(z0), 0.0, 0.0, True, "-x",
                0.0, 0.0, 0.0, 0.0, (), ())
    zeros = jnp.zeros(nf)
    v_dft = zeros if v_dft is None else jnp.asarray(np.asarray(v_dft))
    accs = (v_dft, jnp.asarray(np.asarray(i_dft)), zeros,
            jnp.asarray(np.asarray(v_port_dft)))
    setup = SimpleNamespace(
        dt=float(dt), dft_planes=None, flux_monitors=None,
        wire_ports=[{"stand_in": True}], waveguide_meta=None, wp_meta=[meta],
        sp_freqs=freqs, use_wire_ports=True, use_dft_planes=False,
        use_flux_monitors=False, use_lumped_rlc=False, use_ntff=False,
        use_waveguide_ports=False)
    r = _assemble_nu_result(setup, {"fdtd": None, "wire_sparams": (accs,)}, None)
    return np.asarray(r["s_params"])[0, 0, :].astype(np.complex128)


def print_realized(info):
    g = info["grid"]
    print(f"grid (padded) {g['shape_padded']} = {g['cells_padded']:,} cells, "
          f"pads {g['pads']}, dt = {g['dt_s']:.6e} s, dz in "
          f"[{g['dz_min_m'] * 1e3:.4f}, {g['dz_max_m'] * 1e3:.4f}] mm")
    print(f"foils: ground z = {info['z_gnd_m'] * 1e3:.4f} mm, patch z = "
          f"{info['z_patch_m'] * 1e3:.4f} mm (nodes {info['z_wall_node_indices']})")
    p = info["port"]
    print(f"wire port at {[round(v * 1e3, 4) for v in p['position_m']]} mm, extent "
          f"{p['extent_m'] * 1e3:.4f} mm, predicted Ez edges {p['predicted_cells']}, "
          f"mid {p['predicted_mid']}")
    for ch in info["channels"]:
        loc = ", ".join(f"{v * 1e3:.3f}" for v in ch["realized_location_m"])
        print(f"  {ch['name']:<20} {ch['component']}  index {ch['realized_index']}  "
              f"sampled at ({loc}) mm")


if __name__ == "__main__":
    _sim, _info = build_e1_scene(quiet=False)
    print_realized(_info)
