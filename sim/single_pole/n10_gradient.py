"""The submitted three-bin objective and exact-length checkpointed gradient."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import time


_CACHE = {}


def objective(s):
    """Weight the middle S21 power by one and each neighbouring power by one half."""
    import jax.numpy as jnp
    power = jnp.abs(s[1, 0]) ** 2
    return power[1] + .5 * (power[0] + power[2])


def compiled_gradient(scene, theta16, n, bins, checkpoint_every):
    """Cache one executable per scene, bins, step count and checkpoint schedule."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from r23_dl1_segmented import segmented_exact_tail
    if n <= 0 or checkpoint_every <= 0 or len(bins) != 3:
        raise ValueError('positive steps, positive block and three bins required')
    theta = jnp.asarray(theta16, jnp.float32)
    if theta.shape != (16,):
        raise ValueError('sixteen design parameters required')
    key = (id(scene), int(n), int(checkpoint_every), tuple(map(float, bins)))
    if key in _CACHE:
        return _CACHE[key][1], 0.
    sim, _, box, mapping, _, _ = scene

    def fun(t):
        """Use the pinned forward and its native S parameters and port probes."""
        with segmented_exact_tail():
            result = sim.forward(design_box=box, design_eps_override=t[jnp.asarray(mapping)],
                n_steps=n, port_s11_freqs=np.asarray(bins, np.float32),
                checkpoint=True, checkpoint_every=checkpoint_every)
        return objective(result.s_params), (result.s_params, result.time_series)

    start = time.monotonic()
    executable = jax.jit(jax.value_and_grad(fun, has_aux=True)).lower(theta).compile()
    elapsed = time.monotonic() - start
    _CACHE[key] = (scene, executable)
    return executable, elapsed


def gradient(scene, theta16, n, bins, checkpoint_every):
    """Return device arrays J, sixteen derivatives, S and the exact n-step record."""
    import jax.numpy as jnp
    executable, _ = compiled_gradient(scene, theta16, n, bins, checkpoint_every)
    (value, (s, raw)), g = executable(jnp.asarray(theta16, jnp.float32))
    return value, g, s, raw
