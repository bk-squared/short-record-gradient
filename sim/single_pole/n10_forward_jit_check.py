"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import math
from pathlib import Path
import resource
import time


def main():
    """Build the unchanged 0p5 scene and emit finite measurement receipts."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from n10_prelim import forward
    from n10_scene import build, environment, realized, START_HZ, initial_duration
    started = time.monotonic()
    env = environment(False)
    scene = build('0p5')
    sim, info, box, mapping, _, _ = scene
    theta = np.full(16, info['initial_eps_r'], np.float32)
    duration = args.steps * info['dt_s']
    if math.ceil(duration / info['dt_s']) != args.steps:
        raise RuntimeError('duration does not round back to requested count')
    result = forward(scene, theta, duration, [START_HZ])
    receipt = dict(environment=env, N=args.steps, dt_s=info['dt_s'],
                   record_shape=list(result['raw'].shape), solve_s=result['solve_s'],
                   realized_grid=realized(scene),
                   full_steps=math.ceil(initial_duration(START_HZ) / info['dt_s']))
    if args.compare:
        eager = sim.forward(design_box=box, design_eps_override=jnp.asarray(theta)[jnp.asarray(mapping)],
                            n_steps=args.steps, port_s11_freqs=np.asarray([START_HZ], np.float32),
                            checkpoint=False)
        receipt['comparison'] = {}
        for name, value in [('raw', eager.time_series), ('S', eager.s_params)]:
            reference = np.asarray(jax.block_until_ready(value))
            delta = float(np.max(np.abs(result[name] - reference)))
            scale = float(np.max(np.abs(reference)))
            relative = delta / scale if scale else (0. if delta == 0 else math.inf)
            receipt['comparison'][name] = dict(bit_equal=bool(np.array_equal(result[name], reference)),
                                              maximum_absolute_difference=delta, relative_difference=relative)
            if relative > 1e-6:
                raise RuntimeError(f'{name} relative difference {relative} above 1e-6')
    receipt.update(peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                   wall_s=time.monotonic() - started)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'measurement.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print('N10_JIT_CHECK', json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
