"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import numpy as np
import rfx  # noqa: F401  pin the product package before e4_scene edits sys.path
import r32_common as cm
import h_smoke as hs
import e1_scene
import e4_scene as es

MM = 1e-3
FREQS = np.linspace(es.FREQ_MAX_HZ/10, es.FREQ_MAX_HZ, 50).astype(np.float32)


def _sim():
    from rfx import Simulation
    X, Y, Z = (v*MM for v in cm.DOMAIN_MM); dx = cm.DX_MM*MM
    return Simulation(freq_max=cm.FREQ_MAX, domain=(X, Y, Z), boundary='pec', dx=dx, dz_profile=np.full(round(Z/dx), dx), precision=hs.SIM_PRECISION)


def make_pulse():
    from rfx.sources.sources import GaussianPulse
    return GaussianPulse(f0=10e9, bandwidth=es.PULSE_BANDWIDTH, cutoff=es.PULSE_CUTOFF)


def disk_mask():
    """rfx's rasterized disk: a sim holding only the dielectric Cylinder; cells whose assembled eps is the cylinder's."""
    from rfx.geometry.csg import Cylinder
    from rfx.runners.nonuniform import assemble_materials_nu
    sim = _sim(); sim.add_material('cyl', eps_r=2.2, sigma=0.)
    sim.add(Cylinder(center=(cm.CENTRE_MM[0]*MM, cm.CENTRE_MM[1]*MM, cm.H_MM/2*MM), radius=cm.R_MM*MM, height=cm.H_MM*MM, axis='z'), material='cyl')
    grid = sim._build_nonuniform_grid(); mats = assemble_materials_nu(sim, grid, sheet_specs=[], pec_sheets=[], pec_wires=[])[0]
    eps = np.asarray(mats.eps_r); nx, ny, nz = (round(v/cm.DX_MM) for v in cm.DOMAIN_MM)
    cells = eps[:nx, :ny, :nz] > 1.5
    layers_equal = bool(all(np.array_equal(cells[:, :, k], cells[:, :, 0]) for k in range(nz)))
    if not layers_equal: raise RuntimeError('rasterized cylinder differs between z layers')
    disk = cells[:, :, 0]
    xc = (np.arange(nx)+.5)*cm.DX_MM-cm.CENTRE_MM[0]; yc = (np.arange(ny)+.5)*cm.DX_MM-cm.CENTRE_MM[1]
    centre_rule = (xc[:, None]**2+yc[None, :]**2) <= cm.R_MM**2
    info = dict(array_shape_assembled=list(eps.shape), cells_shape=[nx, ny, nz], layers_equal=layers_equal, disk_cells=int(disk.sum()),
                area_equivalent_radius_mm=cm.area_radius(disk), equals_cell_centre_rule=bool(np.array_equal(disk, centre_rule)),
                c4_symmetric=bool(np.array_equal(disk, np.rot90(disk))), mirror_xy_symmetric=bool(np.array_equal(disk, disk.T)))
    return disk, info


def build(u, s, disk):
    from rfx.geometry.csg import Box
    sim = _sim(); X, Y, Z = (v*MM for v in cm.DOMAIN_MM)
    sim.add_material('fill', eps_r=float(cm.EPS_FILL), sigma=cm.KAPPA); sim.add(Box((0., 0., 0.), (X, Y, Z)), material='fill')
    bl = cm.blocks(s, u)
    for b in bl:
        sim.add_material('block%02d' % b['index'], eps_r=b['eps_r'], sigma=cm.KAPPA)
        sim.add(Box(tuple(v*MM for v in b['start']), tuple(v*MM for v in b['stop'])), material='block%02d' % b['index'])
    walls = cm.wall_boxes(disk)
    for a, b in walls:
        sim.add(Box(tuple(v*MM for v in a), tuple(v*MM for v in b)), material='pec')
    ports = [((p['xy'][0]*MM, p['xy'][1]*MM, 0.), (p['z'][1]-p['z'][0])*MM, p['excite']) for p in cm.PORTS]
    grid = sim._build_nonuniform_grid(); layouts, probe_names = [], []
    for pi, (pos, extent, excite) in enumerate(ports):
        sim.add_port(pos, 'ez', impedance=50., extent=extent, excite=excite, waveform=make_pulse() if excite else None)
        cells, mid = e1_scene.predict_wire_port_cells(grid, pos, extent, 'ez'); i, j, k = mid
        specs = [(f'port_ez_cell{n}', 'ez', c) for n, c in enumerate(cells)]
        specs += [('port_hy_m', 'hy', (i, j, k)), ('port_hy_m_minus_x', 'hy', (i-1, j, k)), ('port_hx_m', 'hx', (i, j, k)), ('port_hx_m_minus_y', 'hx', (i, j-1, k))]
        start = len(probe_names)
        for name, comp, idx in specs:
            sim.add_probe(position=e1_scene.position_of_index(grid, idx), component=comp); probe_names.append(f'p{pi}_{name}')
        layouts.append((start, len(probe_names), [x[0] for x in specs]))
    from rfx.nonuniform import position_to_index
    probes = []
    for pr in cm.PROBES:
        pos = tuple(v*MM for v in pr['position']); comp = ('e' if pr['kind'] == 'E' else 'h')+pr['component']
        sim.add_probe(position=pos, component=comp); probe_names.append(pr['name']); idx = list(map(int, position_to_index(grid, pos)))
        probes.append(dict(name=pr['name'], component=comp, drawn_mm=list(pr['position']), node_index=idx, yee_location_m=list(map(float, e1_scene.yee_location(grid, tuple(idx), comp)))))
    info = dict(u=float(u), s=float(s), dt_s=float(grid.dt), dx_m=cm.DX_MM*MM, n_wall_boxes=len(walls), fill=dict(eps_r=cm.EPS_FILL, sigma_S_m=cm.KAPPA, Q_d=cm.QD, loss_frequency_hz=cm.F_TM110),
                blocks=[dict(index=b['index'], sigma_b=b['sigma_b'], eps_r=b['eps_r'], start_mm=b['start'], stop_mm=b['stop']) for b in bl],
                ports=[dict(position_mm=[x/MM for x in p], extent_mm=e/MM, excite=a, impedance_ohm=50.) for p, e, a in ports], field_probes=probes, probe_names=probe_names,
                pulse=dict(f0_hz=10e9, bandwidth=es.PULSE_BANDWIDTH, cutoff=es.PULSE_CUTOFF))
    for row, (pos, extent, _) in zip(info['ports'], ports):
        cells, mid = e1_scene.predict_wire_port_cells(grid, pos, extent, 'ez')
        row.update(position_index=list(map(int, position_to_index(grid, pos))), ez_cells=[list(map(int, c)) for c in cells],
                   ez_realized_locations_m=[list(map(float, e1_scene.yee_location(grid, c, 'ez'))) for c in cells])
    return sim, info, None, None, layouts, probe_names


def realized(scene, disk):
    sim, info = scene[0], scene[1]
    from rfx.runners.nonuniform import assemble_materials_nu
    from rfx import realized_pec_edge_masks
    grid = sim._build_nonuniform_grid(); mats, debye, lorentz, pec = assemble_materials_nu(sim, grid, sheet_specs=[], pec_sheets=[], pec_wires=[])
    nx, ny, nz = disk.shape+(round(cm.DOMAIN_MM[2]/cm.DX_MM),)
    pm = np.asarray(pec).astype(bool); eps = np.asarray(mats.eps_r); sig = np.asarray(mats.sigma)
    pcells = pm[:nx, :ny, :nz]
    eq = bool(all(np.array_equal(pcells[:, :, k], ~disk) for k in range(nz)))
    Mx, My, Mz = (np.asarray(m) for m in realized_pec_edge_masks(pm))
    out = dict(pec_cells_equal_not_disk_every_layer=eq, pec_cells=int(pcells.sum()), disk_cells=int(disk.sum()), outside_cells_per_layer=int((~disk).sum()),
               shorted_edges=dict(ex=int(Mx.sum()), ey=int(My.sum()), ez=int(Mz.sum())), dispersive=bool(debye is not None or lorentz is not None))
    rows = []
    for b in cm.blocks(info['s'], info['u']):
        sl = tuple(slice(round(b['start'][d]/cm.DX_MM), round(b['stop'][d]/cm.DX_MM)) for d in range(3))
        v = eps[sl]; rows.append(dict(index=b['index'], drawn=b['eps_r'], realized_min=float(v.min()), realized_max=float(v.max()), cells=list(v.shape)))
    out['blocks'] = rows; out['max_abs_block_eps_error'] = float(max(max(abs(r['realized_min']-r['drawn']), abs(r['realized_max']-r['drawn'])) for r in rows))
    ins = np.zeros((nx, ny, nz), bool); (x0, y0, z0), (x1, y1, z1) = cm.INSERT_MM
    ins[round(x0/cm.DX_MM):round(x1/cm.DX_MM), round(y0/cm.DX_MM):round(y1/cm.DX_MM), round(z0/cm.DX_MM):round(z1/cm.DX_MM)] = True
    fillc = np.broadcast_to(disk[:, :, None], (nx, ny, nz)) & ~ins
    out['fill_eps_values'] = sorted({float(x) for x in eps[:nx, :ny, :nz][fillc]}); out['fill_sigma_values'] = sorted({float(x) for x in sig[:nx, :ny, :nz][fillc]})
    
    return out
