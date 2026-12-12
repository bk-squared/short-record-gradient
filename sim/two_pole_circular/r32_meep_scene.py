"""Conductance edge-port model; importing this module does not import Meep.

Physical coordinates are mm in [0,24] x [0,24] x [0,8]. Meep uses
geometry_center=(12,12,4), so no translation is needed. mu=1 throughout.
Meep v1.34.0 src/anisotropic_averaging.cpp:218, 281–286 samples each
component's Yee location (and an off-diagonal shifted location);
src/meepgeom.cpp:1076–1082 evaluates the callback at the volume centre
when maxeval=0. H/off-grid queries use the nearest E edge. M2 checks
component inverse permittivities and fields at runtime; no local Meep run.
Source: https://github.com/NanoComp/meep/blob/v1.34.0/src/meepgeom.cpp#L1076
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from pathlib import Path
import itertools
import numpy as np
import r32_common as cm

A_M = 1e-3
TIME_S = A_M/cm.C0
D = cm.DX_MM
SHAPE = (48, 48, 16)
DISK = np.load(Path(__file__).resolve().parents[2]/'data/two_pole_circ_wall_mask.npy')


def port_voltage_form_c(rec, dt):
    """Mean each voltage with its predecessor (V(0)=0), half a step earlier."""
    result = dict(rec)
    for name in ('v1', 'v2'):
        v = rec[name]; t = rec[name+'_t']
        if len(v) < 2:
            raise ValueError(name+' needs at least two samples')
        if len(t) != len(v) or not np.allclose(np.diff(t), dt, rtol=1e-9, atol=0):
            raise ValueError(name+' stamps must be uniform with spacing dt')
        result[name] = (np.r_[0., v[:-1]] + v) / 2
        result[name+'_t'] = t - dt/2
    return result


def edge_material(u, s, *, walls=True, insert=True, ports=True,
                  fill_eps=cm.EPS_FILL, fill_sigma=cm.KAPPA):
    """Return {Ex/Ey/Ez: {metal, eps, sigma, axes}} on all domain edges.

    Shapes: Ex (48,49,17), Ey (49,48,17), Ez (49,49,16).
    Boundary tangential edges are metal; their eps/sigma are placeholders.
    Four cells always exist for every nonmetal edge, including normal edges
    leaving a wall face. The closed wall test covers the ENTIRE segment.
    """
    eps = np.full(SHAPE, fill_eps, dtype=float)
    sigma = np.full(SHAPE, fill_sigma, dtype=float)
    if insert:
        for b in cm.blocks(s, u):
            sl = tuple(slice(round(x/D), round(y/D)) for x, y in zip(b['start'], b['stop']))
            eps[sl] = b['eps_r']
            sigma[sl] = cm.KAPPA
    boxes = cm.wall_boxes(DISK) if walls else []
    out = {}
    for d, name in enumerate(('Ex', 'Ey', 'Ez')):
        axes = tuple((np.arange(n if j == d else n+1)+(0.5 if j == d else 0))*D
                     for j, n in enumerate(SHAPE))
        xyz = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
        lo = xyz.copy(); hi = xyz.copy(); lo[..., d] -= D/2; hi[..., d] += D/2
        metal = np.zeros(xyz.shape[:-1], bool)
        for j in range(3):
            if j != d:
                metal |= (xyz[..., j] == 0) | (xyz[..., j] == cm.DOMAIN_MM[j])
        for a, b in boxes:
            metal |= np.all(lo >= a, axis=-1) & np.all(hi <= b, axis=-1)
        ix = np.indices(metal.shape)
        transverse = [j for j in range(3) if j != d]
        e = np.zeros(metal.shape); sig = e.copy()
        for offsets in itertools.product((-1, 0), repeat=2):
            cell = [ix[j].copy() for j in range(3)]
            for j, offset in zip(transverse, offsets): cell[j] += offset
            cell = tuple(np.clip(cell[j], 0, SHAPE[j]-1) for j in range(3))
            e += eps[cell]/4
            sig += sigma[cell]/4
        if ports and name == 'Ez':
            for port in cm.PORTS:
                i, j = (round(v/D) for v in port['xy'])
                sig[i, j, 0] += 40.0
        out[name] = dict(metal=metal, eps=e, sigma=sig, axes=axes)
    return out


class EdgeScene:
    def __init__(self, u, s, **kwargs):
        self.edges = edge_material(u, s, **kwargs)
        self.query_counts = dict(edge=0, other=0)
        self._media = {}

    def nearest_edge(self, point):
        p = np.array([point.x, point.y, point.z])
        best = None
        for d, (name, data) in enumerate(self.edges.items()):
            shift = np.zeros(3); shift[d] = .5
            idx = np.rint(p/D-shift).astype(int)
            idx = np.clip(idx, 0, np.array(data['metal'].shape)-1)
            distance = float(np.sum((p-(idx+shift)*D)**2))
            if best is None or distance < best[0]: best = (distance, name, tuple(idx))
        return best

    def material_function(self, point):
        import meep as mp
        distance, name, idx = self.nearest_edge(point)
        self.query_counts['edge' if distance < 1e-20 else 'other'] += 1
        data = self.edges[name]
        if data['metal'][idx]: return mp.metal
        eps, sigma = float(data['eps'][idx]), float(data['sigma'][idx])
        key = (eps, sigma)
        if key not in self._media:
            self._media[key] = mp.Medium(epsilon=eps, D_conductivity=sigma/(cm.EPS0*eps)*TIME_S)
        return self._media[key]


def gauss_current(t_s, f0=10e9, fc=5e9):
    """openEMS Gauss(f0, fc) in Hz, unit peak current, finite support.

    https://github.com/thliebig/openEMS/blob/master/FDTD/excitation.cpp#L148-L165
    CalcGaussianPulsExcitation: centre=9/(2*pi*fc), length=ceil(2*centre/dt).
    CustomSource uses the continuous expression at Meep's current times.
    """
    centre = 9/(2*np.pi*fc)
    if t_s <= 0 or t_s >= 2*centre: return 0.0
    return float(np.cos(2*np.pi*f0*(t_s-centre))*np.exp(-(2*np.pi*fc*t_s/3-3)**2))
