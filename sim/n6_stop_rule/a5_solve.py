'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import time
import numpy as np


class Solves:
    """Cache gradient executables without changing the scene outside its design box."""

    def __init__(self, scene, frequencies, out, hold_ell=False):
        self.scene, self.f, self.out = scene, np.asarray(frequencies, np.float32), out
        self.hold_ell = hold_ell
        self.cache, self.compiles = {}, []

    def run(self, params, n, gradient=True):
        """Differentiate J=sum(-log(abs(S21)**2)) over t0,t1,ell in float32."""
        import jax
        import jax.numpy as jnp
        from r28_tp2_segmented import segmented_exact_tail
        from r28_tp2_common import write
        params = jnp.asarray(params, jnp.float32)
        key = (n, gradient)
        if key not in self.cache:
            sim, info, box, mapping, _, _ = self.scene
            signs = jnp.asarray(info['sigma_by_block'], jnp.float32)
            mapping = jnp.asarray(mapping)

            def objective(theta):
                """Apply both block fields through exactly the scene's existing map."""
                eps = (theta[0] + theta[1] * signs)[mapping]
                ell = jax.lax.stop_gradient(theta[2]) if self.hold_ell else theta[2]
                sigma = jnp.full(signs.shape, info['sigma_S_m'], jnp.float32) * jnp.exp(ell)
                with segmented_exact_tail():
                    result = sim.forward(design_box=box, design_eps_override=eps,
                        design_sigma_override=sigma[mapping], n_steps=n, port_s11_freqs=self.f,
                        checkpoint=True, checkpoint_every=1024 if gradient else None, ringdown=None)
                z = result.s_params[1, 0]
                terms = -jnp.log(jnp.abs(z) ** 2)
                return jnp.sum(terms), (z, result.time_series, terms)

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
            (J, (z, raw, terms)), g = result
        else:
            (J, (z, raw, terms)), g = result, None
        return dict(J=float(J), S21=np.asarray(z), raw=np.asarray(raw), terms=np.asarray(terms),
                    g=None if g is None else np.asarray(g, float), solve_s=wall)
