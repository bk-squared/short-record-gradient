"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import math
from pathlib import Path
import time

from n10_scene import (MESHES, START_HZ, build, environment, extension_duration,
                       initial_duration, pulse_times, realized, scales, window_bounds)


def forward(scene, theta, duration_s, bins):
    """Run the pinned native forward path without checkpoint padding or gradients."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    sim, info, box, mapping, layouts, names = scene
    steps = math.ceil(duration_s / info['dt_s'])
    start = time.monotonic()
    def solve(t):
        """Return the record, S and numeric live-port metadata from one trace."""
        result = sim.forward(design_box=box, design_eps_override=t[jnp.asarray(mapping)],
                             n_steps=steps, port_s11_freqs=np.asarray(bins, np.float32), checkpoint=False)
        ports = tuple((jnp.asarray(meta[:3]), jnp.asarray(meta[13]), jnp.asarray(meta[14]),
                       jnp.asarray([meta[9], meta[10]]))
                      for meta, _ in result.wire_port_sparams)
        return result.time_series, result.s_params, ports

    record, s_params, ports = jax.block_until_ready(jax.jit(solve)(jnp.asarray(theta, jnp.float32)))
    raw = np.asarray(record)
    if len(raw) != steps or not np.isfinite(raw).all():
        raise RuntimeError('wrong record length or nonfinite forward record')
    import e1_scene
    grid = sim._build_nonuniform_grid()
    for index, port in enumerate(info['ports']):
        expected, mid = e1_scene.predict_wire_port_cells(
            grid, tuple(v * 1e-3 for v in port['position_mm']), port['extent_mm'] * 1e-3, 'ez')
        midpoint, edges, edge_widths, dual_metrics = ports[index]
        live = [tuple(map(int, c)) for c in edges]
        widths = [float(v) for v in edge_widths]
        if live != expected or tuple(map(int, midpoint)) != mid:
            raise RuntimeError(f'wire live edges differ from channel map: {live} != {expected}')
        if not np.allclose(widths, [float(grid.dz[0])] * len(live), rtol=1e-6, atol=0.):
            raise RuntimeError('frozen uniform port voltage map has different realized edge lengths')
        if not np.allclose(np.asarray(dual_metrics),
                           [float(grid.dx_arr[0]), float(grid.dy_arr[0])], rtol=1e-6, atol=0.):
            raise RuntimeError('frozen uniform port current map has different realized dual metrics')
    return dict(raw=raw, S=np.asarray(s_params), steps=steps,
                solve_s=time.monotonic() - start, device_memory=jax.devices()[0].memory_stats())


def port_signals(raw, scene):
    """Use the frozen native wire voltage/current convention for identification."""
    import numpy as np
    grid = scene[0]._build_nonuniform_grid()
    channels = []
    for lo, hi, names in scene[4]:
        x = np.asarray(raw[:, lo:hi], float)
        nc = len(names) - 4
        channels.extend([-x[:, :nc].sum(axis=1) * float(grid.dz[0]),
                         (x[:, nc] - x[:, nc + 1]) * float(grid.dy_arr[0])
                         - (x[:, nc + 2] - x[:, nc + 3]) * float(grid.dx_arr[0])])
    return np.stack(channels, axis=1)


def identify_windows(raw, scene, alpha_seed, anchor):
    """Simulation input or post-processing routine."""
    import numpy as np
    from rfx.ringdown import identify
    from comparator import track_poles
    from r23_dl1_common import clean
    dt = scene[1]['dt_s']
    _, source_end = pulse_times()
    y = port_signals(raw, scene)
    modes = []
    for low, high in window_bounds(source_end, alpha_seed):
        lo, hi = math.ceil(low / dt), math.ceil(high / dt)
        if hi > len(y):
            raise RuntimeError('declared pole window exceeds record')
        model = identify(y, dt, lo, hi, freq_max=12e9)
        indices, tracking = track_poles(np.array([-alpha_seed + 2j * np.pi * anchor]), model.s)
        pole = complex(model.s[indices[0]])
        f, alpha = pole.imag / (2 * np.pi), -pole.real
        if not 5e9 < f < 7.5e9 or alpha <= 0:
            raise RuntimeError('no passive TM110 near anchor')
        q = np.pi * f / alpha
        modes.append(dict(f_hz=f, alpha_per_s=alpha, Q=q, **scales(f, q),
                          bounds_s=[low, high], window_steps=[lo, hi],
                          realized_bounds_s=[lo * dt, hi * dt], tracking=tracking,
                          poles=clean(np.asarray(model.s))))
    relative = abs(modes[1]['alpha_per_s'] / modes[0]['alpha_per_s'] - 1)
    return dict(primary=modes[0], check=modes[1], alpha_relative=relative,
                passed=bool(relative <= .0025), alpha_seed_per_s=alpha_seed)


def preliminary(scene, out, *, forward_only=False, duration_s=None):
    """Use a frozen 24–48 ns pilot to set windows; apply bounded extensions."""
    import numpy as np
    from r23_dl1_common import identify_mode, write
    from n10_records import save_record
    duration = initial_duration(START_HZ) if duration_s is None else duration_s
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('positive finite duration required')
    q_extended = window_extended = False
    history = []
    theta = np.full(16, scene[1]['initial_eps_r'], np.float32)
    for attempt in range(3):
        result = forward(scene, theta, duration, [START_HZ])
        receipt = save_record(out / f'attempt_{attempt}.npz', result, theta, scene[1]['dt_s'],
                              source_peak_s=pulse_times()[0], source_end_s=pulse_times()[1],
                              channels=port_signals(result['raw'], scene),
                              requested_duration_s=duration, rfx_commit=environment_sha())
        history.append(dict(attempt=attempt, requested_duration_s=duration, steps=result['steps'],
                            receipt=receipt, solve_s=result['solve_s'],
                            device_memory=result['device_memory']))
        write(out / 'attempts.json', history)
        pilot = identify_mode(result['raw'][:, -3:], scene[1]['dt_s'], START_HZ)
        history[-1]['pilot'] = pilot
        write(out / 'attempts.json', history)
        write(out / f'attempt_{attempt}.pilot.json', pilot)
        if forward_only:
            return dict(history=history, steps=result['steps'], pilot=pilot,
                        duration_s=result['steps'] * scene[1]['dt_s'], forward_only=True)
        windows = identify_windows(result['raw'], scene, pilot['alpha_per_s'], pilot['f_hz'])
        mode = windows['primary']
        history[-1]['windows'] = windows
        write(out / 'attempts.json', history)
        try:
            next_duration, q_extended, window_extended = extension_duration(
                duration, mode['alpha_per_s'], mode['Q'], q_extended=q_extended,
                window_extended=window_extended, window_ok=windows['passed'])
        except RuntimeError:
            write(out / 'stopped.json', dict(reason='second preliminary window failure', history=history))
            raise
        if next_duration <= duration and windows['passed']:
            return dict(**mode, windows=windows, history=history, steps=result['steps'],
                        duration_s=result['steps'] * scene[1]['dt_s'], passed=True)
        duration = next_duration
    raise RuntimeError('preliminary extensions exhausted')


def environment_sha():
    """Forward acquisition remains pinned to the existing N-1 source."""
    from n10_scene import RFX_SHA
    return RFX_SHA


def main():
    """Save grid receipt before preliminary acquisition; stop before stage 1."""
    p = argparse.ArgumentParser()
    p.add_argument('--mesh', choices=MESHES, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--forward-only', action='store_true')
    p.add_argument('--duration-s', type=float)
    a = p.parse_args()
    env = environment(True)
    a.out.mkdir(parents=True, exist_ok=True)
    scene = build(a.mesh)
    from r23_dl1_common import write
    write(a.out / 'grid.json', dict(mesh=a.mesh, environment=env, scene=scene[1], realized_grid=realized(scene)))
    result = preliminary(scene, a.out, forward_only=a.forward_only, duration_s=a.duration_s)
    result.update(mesh=a.mesh, environment=env)
    write(a.out / 'preliminary.json', result)
    print('N10_PRELIMINARY', result, flush=True)


if __name__ == '__main__':
    main()
