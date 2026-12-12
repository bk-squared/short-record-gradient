'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import time

import numpy as np


class Solves:
    'Simulation input or numerical reduction.'

    def __init__(self, scene, frequencies, out, hold_ell=False):
        from e4_scene import BOX_DRAWN_M, fill_realized
        self.scene, self.f, self.out = scene, np.asarray(frequencies, np.float32), out
        self.hold_ell = hold_ell
        self.cache, self.compiles = {}, []
        sim, info, _, _, _, _ = scene
        grid = sim._build_nonuniform_grid()
        self.box = ((0., 0., 0.), BOX_DRAWN_M)
        bounds = sim._design_box_bounds_from_corners(grid, self.box)
        self.slices = tuple(slice(bounds[2 * a], bounds[2 * a + 1]) for a in range(3))
        eps, sigma, fill, receipt = fill_realized(sim, grid)
        if not receipt['fill_is_every_real_cell'] or not receipt['sigma_positive_equals_fill']:
            raise RuntimeError('drawn round23 fill differs from the declared PEC interior')
        self.eps, self.sigma = eps[self.slices], sigma[self.slices]
        self.inside = fill[self.slices]
        lo, hi = info['resolved_lo'], info['resolved_hi_inclusive']
        self.insert = tuple(slice(lo[a] - bounds[2 * a], hi[a] + 1 - bounds[2 * a]) for a in range(3))
        self.material_receipt = receipt
        self.held_edges = None

    def forward(self, theta, n, gradient=True):
        """Trace the fixed whole-box contract; preserve both drawn arrays off the fill."""
        import jax
        import jax.numpy as jnp
        sim, info, _, mapping, _, _ = self.scene
        ell = jax.lax.stop_gradient(theta[-1]) if self.hold_ell else theta[-1]
        eps = jnp.where(self.inside, jnp.float32(2.2), jnp.asarray(self.eps))
        eps = eps.at[self.insert].set(theta[:16][jnp.asarray(mapping)])
        sigma = jnp.where(self.inside,
                          jnp.float32(info['sigma_S_m']) * jnp.exp(ell), jnp.asarray(self.sigma))
        result = sim.forward(design_box=self.box, design_eps_override=eps,
            design_sigma_override=sigma, design_box_holds_ports=True, n_steps=n,
            port_s11_freqs=self.f, checkpoint=gradient,
            checkpoint_every=1024 if gradient else None, ringdown=None)
        self.held_edges = tuple(tuple(int(i) for i in edge) for edge in result.design_box_held_edges)
        return result

    def run(self, params, n, gradient=True):
        'Simulation input or numerical reduction.'
        import jax
        import jax.numpy as jnp
        from r23_dl1_segmented import segmented_exact_tail
        from r23_dl1_common import write
        params = jnp.asarray(params, jnp.float32)
        key = (n, gradient)
        if key not in self.cache:
            def objective(theta):
                """Use the native S21 and the frozen three-bin power weights."""
                with segmented_exact_tail():
                    result = self.forward(theta, n, gradient)
                z = result.s_params[1, 0]
                power = jnp.abs(z) ** 2
                terms = power * jnp.asarray([.5, 1., .5], jnp.float32)
                value = power[1] + .5 * (power[0] + power[2])
                return value, (z, result.time_series, terms)
            started = time.monotonic()
            fun = jax.value_and_grad(objective, has_aux=True) if gradient else objective
            executable = jax.jit(fun).lower(params).compile()
            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = executable
            self.compiles.append(dict(n=n, gradient=gradient, compile_s=time.monotonic() - started))
            write(self.out / 'compiles.json', self.compiles)
        started = time.monotonic()
        result = jax.block_until_ready(self.cache[key](params))
        wall = time.monotonic() - started
        if gradient:
            (value, (z, raw, terms)), g = result
        else:
            (value, (z, raw, terms)), g = result, None
        return dict(J=float(value), S21=np.asarray(z), raw=np.asarray(raw), terms=np.asarray(terms),
                    g=None if g is None else np.asarray(g, float), solve_s=wall,
                    held_edges=self.held_edges)
