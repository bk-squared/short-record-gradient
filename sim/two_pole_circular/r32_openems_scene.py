"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from pathlib import Path
import numpy as np
import r32_common as cm

END_CRITERIA = 1e-30
DISK = np.load(Path(__file__).resolve().parents[2]/'data/two_pole_circ_wall_mask.npy')
BOXES = cm.wall_boxes(DISK)


def build(u, s, nrts, end_criteria=END_CRITERIA):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    fdtd = openEMS(NrTS=int(nrts), EndCriteria=end_criteria); fdtd.SetGaussExcite(10e9, 5e9); fdtd.SetBoundaryCond(['PEC']*6)
    csx = ContinuousStructure(); fdtd.SetCSX(csx); mesh = csx.GetGrid(); mesh.SetDeltaUnit(1e-3)
    for axis, L in zip('xyz', cm.DOMAIN_MM): mesh.AddLine(axis, np.linspace(0, L, round(L/cm.DX_MM)+1))
    fill = csx.AddMaterial('fill', epsilon=cm.EPS_FILL, kappa=cm.KAPPA); fill.AddBox([0, 0, 0], list(cm.DOMAIN_MM), priority=0)
    bl = cm.blocks(s, u)
    for b in bl:
        m = csx.AddMaterial('block%02d' % b['index'], epsilon=b['eps_r'], kappa=cm.KAPPA); m.AddBox(list(b['start']), list(b['stop']), priority=1)
    metal = csx.AddMetal('wall')
    for a, b in BOXES: metal.AddBox(list(a), list(b), priority=10)
    ports = [fdtd.AddLumpedPort(p['number'], 50, [p['xy'][0], p['xy'][1], p['z'][0]], [p['xy'][0], p['xy'][1], p['z'][1]], 'z', excite=1 if p['excite'] else 0, priority=5)
             for p in cm.PORTS]
    for pr in cm.PROBES:
        probe = csx.AddProbe(pr['name'], p_type=2 if pr['kind'] == 'E' else 3); probe.AddBox(list(pr['position']), list(pr['position']))
    lines = {a: np.asarray(mesh.GetLines(a), float) for a in 'xyz'}
    def on(axis, v): return bool(np.any(np.isclose(lines[axis], v, rtol=0, atol=1e-9)))
    need = [(a, v) for a, v in zip('xyz', cm.DOMAIN_MM)]
    for a_, b_ in BOXES+[(b['start'], b['stop']) for b in bl]: need += [(a, v) for a, v in zip('xyz', a_)]+[(a, v) for a, v in zip('xyz', b_)]
    for p in cm.PORTS: need += [('x', p['xy'][0]), ('y', p['xy'][1]), ('z', p['z'][0]), ('z', p['z'][1])]
    for pr in cm.PROBES: need += [(a, v) for a, v in zip('xyz', pr['position'])]
    off = [(a, v) for a, v in need if not on(a, v)]
    if off: raise RuntimeError('coordinate off mesh: %r' % off)
    return fdtd, ports, lines, bl


def realized(lines, s, u):
    re = cm.boxes_to_mask(BOXES, DISK.shape)
    return dict(s=s, u=u, mesh_cells=[len(lines[a])-1 for a in 'xyz'], uniform=bool(all(np.allclose(np.diff(lines[a]), cm.DX_MM) for a in 'xyz')),
                n_metal_boxes=len(BOXES), metal_cells_per_layer=int(re.sum()), disk_cells=int(DISK.sum()),
                metal_cells_equal_not_rfx_disk=bool(np.array_equal(re, ~DISK)), area_equivalent_radius_mm=cm.area_radius(DISK),
                fill=dict(eps_r=cm.EPS_FILL, kappa_S_per_m=cm.KAPPA), blocks=[dict(index=b['index'], eps_r=b['eps_r'], start=b['start'], stop=b['stop']) for b in cm.blocks(s, u)],
                ports=cm.PORTS, probes=cm.PROBES, excitation=dict(type='Gauss', f0_hz=10e9, fc_hz=5e9), end_criteria=END_CRITERIA)
