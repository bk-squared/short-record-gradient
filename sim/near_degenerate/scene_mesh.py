"""Uniform cavity with millimetre geometry and an explicit mesh size."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit
from dataclasses import asdict, dataclass

import numpy as np
import jax.numpy as jnp


from cavity_scene import Params as CavityParams, conductivity, Design


@dataclass(frozen=True)
class Params(CavityParams):
    block: tuple = (11.0, 13.0, 5.0, 7.0)
    n_bins: int = 21


def node(value, dx_mm):
    n = round(value / dx_mm)
    if abs(n * dx_mm - value) > 1e-9:
        raise ValueError("geometry must be an integer multiple of dx")
    return int(n)


def build(params=None, dx_mm=0.5):
    from rfx import Box, Simulation
    from rfx.sources.sources import ModulatedGaussian, WirePort, _wire_port_cells

    p = Params() if params is None else (Params(**params) if isinstance(params, dict) else params)
    if dx_mm <= 0:
        raise ValueError("dx must be positive")
    for v in (p.a_mm, p.b_mm, p.h_mm):
        node(v, dx_mm)
    edges = [node(v, dx_mm) for v in p.block]
    node(p.wire_mm, dx_mm)
    domain = tuple(v * 1e-3 for v in (p.a_mm, p.b_mm, p.h_mm))
    sim = Simulation(
        freq_max=max(p.band_hz) * 1.1,
        domain=domain,
        dx=dx_mm * 1e-3,
        boundary="pec",
        precision="float64",
    )
    sigma = conductivity(p.eps_r, p.loss_frequency_hz, p.q_d)
    sim.add_material("fill", eps_r=p.eps_r, sigma=sigma)
    sim.add(Box((0.0, 0.0, 0.0), domain), material="fill")
    pos = (p.port_x_mm * 1e-3, p.port_y_mm * 1e-3, 0.0)
    end = (*pos[:2], p.wire_mm * 1e-3)
    sim.add_port(
        position=pos,
        component="ez",
        impedance=50.0,
        extent=p.wire_mm * 1e-3,
        waveform=ModulatedGaussian(p.f0, p.bandwidth, 1.0, p.cutoff),
    )
    grid = sim._build_realized_grid()
    if sim._uses_nonuniform_mesh:
        raise ValueError("cavity must use the uniform lane")
    sim._assemble_materials(grid, pec_sheets=[], pec_wires=[])
    base = jnp.full(grid.shape, p.eps_r, dtype=jnp.float64)
    ranges = ((edges[0], edges[1]), (edges[2], edges[3]), (0, grid.shape[2]))
    mask = np.zeros(grid.shape, bool)
    for (lo, hi), size in zip(ranges, grid.shape):
        if not 0 <= lo < hi <= size:
            raise ValueError("block outside grid")
    mask[tuple(slice(*r) for r in ranges)] = True
    cells = np.asarray(
        _wire_port_cells(grid, WirePort(start=pos, end=end, component="ez", impedance=50.0)), dtype=int
    )
    if np.any(mask[tuple(cells.T)]):
        raise ValueError("design block intersects port")
    indices = tuple(jnp.asarray(i) for i in np.nonzero(mask))
    freqs = np.linspace(*p.band_hz, p.n_bins).astype(np.float32).astype(np.float64)
    d = Design(sim, base, indices, base[indices], jnp.asarray(freqs))
    d.params, d.sigma, d.port_cells = p, sigma, cells
    d.grid_shape, d.block_ranges = tuple(grid.shape), ranges
    d.requested_port_mm = (p.port_x_mm, p.port_y_mm, 0.0)
    d.port_coordinates_mm = cells * (grid.dx * 1e3)
    d.selection = dict(
        builder="scene_mesh",
        params=asdict(p),
        sigma=sigma,
        grid_shape=d.grid_shape,
        port_cells=cells.tolist(),
        block_leaf_count=int(mask.sum()),
    )
    return d
