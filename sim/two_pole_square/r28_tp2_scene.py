"""Simulation input or post-processing routine."""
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

INSERT_MM = ((8., 8., 2.), (16., 16., 7.5))
BOX_M = (.024, .024, .010)
INPUT_M = (.006, .012, 0.)
ND = 16
OUTPUT_MM = (12., 18., 0.)
QD = 4201.0825  # Round21: half H board-2 Qd; symmetric weak probes
# Graded forward() uses these 50 bins; passing port_s11_freqs is refused.
FREQS = np.linspace(es.FREQ_MAX_HZ/10, es.FREQ_MAX_HZ, 50).astype(np.float32)


def build(dx=es.DX_M):
    from rfx import Simulation
    from rfx.geometry.csg import Box
    sim = Simulation(freq_max=es.FREQ_MAX_HZ, domain=BOX_M, boundary="pec",
                     dx=dx, dz_profile=np.full(round(.01/dx), dx), precision=hs.SIM_PRECISION)
    sim.add_material("fill", eps_r=2.2, sigma=es.sigma_fill(QD))
    sim.add(Box((0., 0., 0.), BOX_M), material="fill")
    ports = [(INPUT_M, .5e-3, True),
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
    lines = e1_scene._node_lines(grid)
    info['box_drawn_m'] = BOX_M
    info['box_grid_node_indices'] = [[0, len(v)-1] for v in lines]
    info['box_grid_node_span_m'] = [[float(v[0]), float(v[-1])] for v in lines]
    info['insert_realized_node_span_m'] = [[float(lines[d][lo[d]]), float(lines[d][hi[d]])] for d in range(3)]
    for row, (pos, extent, _) in zip(info['ports'], ports):
        cells, mid = e1_scene.predict_wire_port_cells(grid, pos, extent, 'ez')
        row.update(position_index=list(map(int, position_to_index(grid, pos))),
                   ez_cells=[list(map(int, c)) for c in cells], midpoint_index=list(map(int, mid)),
                   ez_realized_locations_m=[list(map(float, e1_scene.yee_location(grid,c,'ez'))) for c in cells])
    info['sigma_by_block'] = [1 if (i//4 < 2)==(i%4 < 2) else -1 for i in range(16)]
    
    return sim, info, box, block_map, layouts, probe_names

