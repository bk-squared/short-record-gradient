'Square two-pole PEC cavity with dielectric blocks, two lumped ports and three field probes.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import numpy as np

C0 = 299792458.
EPS0 = 8.8541878128e-12
EPS_FILL = 2.2
QD = 4201.0825
F_LOSS = 9.5e9
SIGMA = (1.0/QD)*2*np.pi*F_LOSS*EPS0*EPS_FILL  # e4_scene.sigma_fill(QD) with rfx EPS_0 (same CODATA value)
BOX_MM = (24., 24., 10.)
DX_MM = 0.5
INSERT_MM = ((8., 8., 2.), (16., 16., 7.5))
PORTS = [dict(name='port1', number=1, start=(6., 12., 0.), stop=(6., 12., .5), excite=True),
         dict(name='port2', number=2, start=(12., 18., 0.), stop=(12., 18., .5), excite=False)]
PROBES = [dict(name='ez_far_antinode', kind='E', component='z', position=(18., 17., 5.)),
          dict(name='ez_mid_centre', kind='E', component='z', position=(12., 11.5, 5.)),
          dict(name='hy_corner', kind='H', component='y', position=(22., 3., 8.))]
END_CRITERIA = 1e-30


def sigma_block(ix, iy):
    return 1 if (ix < 2) == (iy < 2) else -1


def blocks(s, u):
    (x0, y0, z0), (x1, y1, z1) = INSERT_MM
    wx = (x1-x0)/4; wy = (y1-y0)/4
    out = []
    for ix in range(4):
        for iy in range(4):
            out.append(dict(index=ix*4+iy, ix=ix, iy=iy, sigma_b=sigma_block(ix, iy),
                            start=(x0+ix*wx, y0+iy*wy, z0), stop=(x0+(ix+1)*wx, y0+(iy+1)*wy, z1),
                            eps_r=float(s+u*sigma_block(ix, iy))))
    return out


def tau_bound(s, u):
    """Upper bound of any mode's amplitude decay time from fill loss alone: 2 eps0 eps_max / sigma."""
    eps_max = max(EPS_FILL, s+abs(u))
    return 2*EPS0*eps_max/SIGMA


def build(s, u, nrts, end_criteria=END_CRITERIA):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    fdtd = openEMS(NrTS=int(nrts), EndCriteria=end_criteria)
    fdtd.SetGaussExcite(8e9, 4e9)
    fdtd.SetBoundaryCond(['PEC']*6)
    csx = ContinuousStructure(); fdtd.SetCSX(csx)
    mesh = csx.GetGrid(); mesh.SetDeltaUnit(1e-3)
    for axis, length in zip('xyz', BOX_MM):
        mesh.AddLine(axis, np.linspace(0, length, round(length/DX_MM)+1))
    fill = csx.AddMaterial('fill', epsilon=EPS_FILL, kappa=SIGMA)
    fill.AddBox([0, 0, 0], list(BOX_MM), priority=0)
    bl = blocks(s, u)
    for b in bl:
        m = csx.AddMaterial('block%02d' % b['index'], epsilon=b['eps_r'], kappa=SIGMA)
        m.AddBox(list(b['start']), list(b['stop']), priority=1)
    ports = []
    for p in PORTS:
        ports.append(fdtd.AddLumpedPort(p['number'], 50, list(p['start']), list(p['stop']), 'z',
                                        excite=1 if p['excite'] else 0, priority=5))
    for pr in PROBES:
        probe = csx.AddProbe(pr['name'], p_type=2 if pr['kind'] == 'E' else 3)
        probe.AddBox(list(pr['position']), list(pr['position']))
    lines = {a: np.asarray(mesh.GetLines(a), float) for a in 'xyz'}
    
    def on(axis, v):
        return bool(np.any(np.isclose(lines[axis], v, rtol=0, atol=1e-9)))
    need = [(a, v) for a, v in zip('xyz', BOX_MM)] + [(a, 0.) for a in 'xyz']
    for b in bl:
        need += [(a, v) for a, v in zip('xyz', b['start'])] + [(a, v) for a, v in zip('xyz', b['stop'])]
    for p in PORTS:
        need += [(a, v) for a, v in zip('xyz', p['start'])] + [(a, v) for a, v in zip('xyz', p['stop'])]
    off = [(a, v) for a, v in need if not on(a, v)]
    if off:
        raise RuntimeError('material/port boundary off mesh: %r' % off)
    return fdtd, ports, lines, bl


def realized(lines, s, u):
    """Drawn vs nearest-mesh-line (realized) coordinates; eps per block as assigned to its cells."""
    def snap(axis, v):
        k = int(np.argmin(abs(lines[axis]-v)))
        return dict(drawn_mm=float(v), realized_mm=float(lines[axis][k]), line_index=k)
    def box(start, stop):
        return dict(start=[snap(a, v) for a, v in zip('xyz', start)], stop=[snap(a, v) for a, v in zip('xyz', stop)])
    bl = blocks(s, u)
    rec = dict(s=s, u=u, mesh_lines={a: lines[a].tolist() for a in 'xyz'},
               mesh_cells=[len(lines[a])-1 for a in 'xyz'], cell_mm=DX_MM, uniform=bool(all(np.allclose(np.diff(lines[a]), DX_MM) for a in 'xyz')),
               box=box((0, 0, 0), BOX_MM), insert=box(*INSERT_MM),
               fill=dict(eps_r=EPS_FILL, kappa_S_per_m=SIGMA, Q_d=QD, loss_frequency_hz=F_LOSS),
               blocks=[dict(index=b['index'], ix=b['ix'], iy=b['iy'], sigma_b=b['sigma_b'], eps_r_drawn=b['eps_r'],
                            kappa_S_per_m=SIGMA, cells=[int(round((b['stop'][d]-b['start'][d])/DX_MM)) for d in range(3)],
                            **box(b['start'], b['stop'])) for b in bl],
               ports=[dict(name=p['name'], excite=p['excite'], R_ohm=50., direction='z', **box(p['start'], p['stop'])) for p in PORTS],
               probes=[dict(name=pr['name'], kind=pr['kind'], component=pr['component'],
                            position=[snap(a, v) for a, v in zip('xyz', pr['position'])]) for pr in PROBES],
               excitation=dict(type='Gauss', f0_hz=8e9, fc_hz=4e9), boundary=['PEC']*6, end_criteria=END_CRITERIA)
    return rec
