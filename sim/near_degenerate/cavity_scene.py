"""Uniform PEC cavity geometry and port clocks."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit
from dataclasses import dataclass, asdict
import os
import numpy as np
import jax.numpy as jnp

PIN = os.environ.get("RFX_SOURCE_SHA", "")


def check_revision():
    if not PIN.startswith("442f90"):
        raise ValueError("Set RFX_SOURCE_SHA to the git revision of rfx 442f90 on PYTHONPATH")


@dataclass
class Design:
    sim: object
    base_eps: object
    indices: tuple
    theta0: object
    freqs: object

    def epsilon(self, theta):
        return self.base_eps.at[self.indices].set(theta)


def source_end(design, n):
    from rfx.measurement.record_end import injection_end

    grid = design.sim._build_realized_grid()
    end, reason, details = injection_end(n, grid.dt, sim=design.sim, grid=grid, return_detail=True)
    if end is None:
        raise ValueError(reason)
    return int(end), details


EPS0 = 8.854187817e-12
C0 = 299792458.0
DX = 0.5e-3


@dataclass(frozen=True)
class Params:
    a_mm: float = 24.0
    b_mm: float = 24.5
    h_mm: float = 10.0
    eps_r: float = 2.2
    q_d: float = 300.0
    loss_frequency_hz: float = 9.3e9
    port_x_mm: float = 6.0
    port_y_mm: float = 6.125
    wire_mm: float = 1.0
    block: tuple = ((22, 26), (10, 14), (0, 21))
    f0: float = 9.3e9
    bandwidth: float = 0.3
    cutoff: float = 5.0
    band_hz: tuple = (9.0e9, 9.6e9)


def conductivity(eps_r, frequency, q_d):
    if min(eps_r, frequency, q_d) <= 0:
        raise ValueError("positive epsilon, frequency and Q required")
    return 2 * np.pi * frequency * EPS0 * eps_r / q_d


def tm_frequency(a_mm, b_mm, eps_r, m, n):
    return C0 / (2 * np.sqrt(eps_r)) * np.hypot(m / (a_mm * 1e-3), n / (b_mm * 1e-3))


def build(params=None):
    from rfx import Box, Simulation

    from rfx.sources.sources import ModulatedGaussian, WirePort, _wire_port_cells

    p = Params() if params is None else (Params(**params) if isinstance(params, dict) else params)
    domain = tuple(v * 1e-3 for v in (p.a_mm, p.b_mm, p.h_mm))
    sim = Simulation(
        freq_max=max(p.band_hz) * 1.1, domain=domain, dx=DX, boundary="pec", precision="float64"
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
    sim._assemble_materials(grid, pec_sheets=[], pec_wires=[])[0]

    base = jnp.full(grid.shape, p.eps_r, dtype=jnp.float64)
    mask = np.zeros(grid.shape, bool)
    for (lo, hi), size in zip(p.block, grid.shape):
        if not 0 <= lo < hi <= size:
            raise ValueError("block outside grid")
    mask[tuple(slice(*r) for r in p.block)] = True
    cells = np.asarray(
        _wire_port_cells(grid, WirePort(start=pos, end=end, component="ez", impedance=50.0)), dtype=int
    )
    if np.any(mask[tuple(cells.T)]):
        raise ValueError("design block intersects port")
    indices = tuple(jnp.asarray(i) for i in np.nonzero(mask))

    freqs = np.linspace(*p.band_hz, 21).astype(np.float32).astype(np.float64)
    d = Design(sim, base, indices, base[indices], jnp.asarray(freqs))
    d.params, d.sigma, d.port_cells = p, sigma, cells
    d.grid_shape = tuple(grid.shape)
    d.selection = dict(
        builder="cavity_scene",
        params=asdict(p),
        sigma=sigma,
        grid_shape=d.grid_shape,
        port_cells=cells.tolist(),
        block_leaf_count=int(mask.sum()),
    )
    return d
