"""Measure the two initial arm gradients in separately reaped GPU processes."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


TARGET_HZ = 6091415157.384745


def arm_steps(tau_s, dt_s):
    """Count both records from time zero, using ceil(2 tau/dt) and ceil(6.64 tau/dt)."""
    if not all(math.isfinite(x) and x > 0 for x in (tau_s, dt_s)):
        raise ValueError('positive finite lifetime and timestep required')
    return dict(A=math.ceil(2 * tau_s / dt_s), B=math.ceil(6.64 * tau_s / dt_s))


def write_json(path, value):
    """Replace a JSON receipt atomically, retaining previous completed measurements."""
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def relative_difference(first, second):
    """Use the absolute first value as denominator; zero versus zero is zero."""
    if first == 0:
        return 0. if second == 0 else None
    return abs(second - first) / abs(first)



def compare_records(gradient_record, plain_record, n, block):
    """Describe sample differences with zero-based rows and per-channel maxima."""
    import numpy as np
    a, b = np.asarray(gradient_record), np.asarray(plain_record)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != n:
        raise ValueError('both records must have n rows and matching channels')
    prefix = (n // block) * block
    different = a != b
    absolute = np.abs(a.astype(np.float64) - b.astype(np.float64))
    relative = np.zeros_like(absolute)
    np.divide(absolute, np.abs(b), out=relative, where=b != 0)
    relative[(b == 0) & (absolute != 0)] = np.inf

    def maxima(values):
        """Retain first maximum locations and represent infinity as a JSON string."""
        rows = np.argmax(values, axis=0)
        return [dict(channel=int(c), row=int(r),
                     value=float(values[r, c]) if np.isfinite(values[r, c]) else str(values[r, c]))
                for c, r in enumerate(rows)]

    return dict(index_convention='zero-based row=step, column=channel',
        gradient_shape=list(a.shape), plain_shape=list(b.shape),
        gradient_dtype=str(a.dtype), plain_dtype=str(b.dtype),
        differing_rows=np.flatnonzero(np.any(different, axis=1)).tolist(),
        differing_samples=int(different.sum()),
        tail_rows_half_open=[prefix, n],
        checkpointed_differing_samples=int(different[:prefix].sum()),
        maximum_absolute_per_channel=maxima(absolute),
        maximum_relative_per_channel=maxima(relative),
        relative_definition='abs(gradient-plain)/abs(plain); 0/0=0; nonzero/0=inf')


def child(args):
    """Build the 0.25 mm scene and time compilation separately from one solve."""
    import jax
    import numpy as np
    from n10_gradient import compiled_gradient, gradient
    from n10_scene import build, environment, realized
    from n10_stage1 import load_prelim, objective_bins
    env = environment(True)
    preliminary = load_prelim(args.prelim, '0p25')
    scene = build('0p25')
    theta = json.loads((args.inputs / 'frozen.json').read_text())['initial_theta']
    counts = arm_steps(preliminary['tau_s'], scene[1]['dt_s'])
    bins = objective_bins(TARGET_HZ, preliminary['half_width_hz'])
    n = counts[args.arm]
    row = dict(arm=args.arm, steps=n, checkpoint_every=args.block, environment=env,
        tau_s=preliminary['tau_s'], dt_s=scene[1]['dt_s'], bins_hz=bins,
        theta=theta, realized_grid=realized(scene), status='started')
    write_json(args.result, row)
    try:
        _, compile_s = compiled_gradient(scene, theta, n, bins, args.block)
        row.update(compile_s=compile_s, status='compiled')
        write_json(args.result, row)
        start = time.monotonic()
        value, g, s, raw = jax.block_until_ready(gradient(scene, theta, n, bins, args.block))
        solve_s = time.monotonic() - start
        stats = jax.devices()[0].memory_stats()
        host_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        g = np.asarray(g)
        finite_j, finite_g = bool(np.isfinite(value)), bool(np.isfinite(g).all())
        row.update(status='gradient_complete', solve_s=solve_s, device_memory_stats=stats,
            device_peak_bytes_in_use=None if stats is None else stats.get('peak_bytes_in_use'),
            host_peak_rss_bytes=host_peak, J=float(value) if finite_j else None,
            gradient=[float(x) if np.isfinite(x) else None for x in g],
            gradient_norm=float(np.linalg.norm(g.astype(float))) if finite_g else None,
            J_finite=finite_j, gradient_finite=finite_g, record_steps=int(raw.shape[0]),
            S_shape=list(s.shape), gpu_h=(compile_s + solve_s) / 3600)
        write_json(args.result, row)
        if raw.shape[0] != n or not finite_j or not finite_g:
            raise RuntimeError('wrong record length or nonfinite objective/gradient')

        import jax.numpy as jnp
        sim, _, box, mapping, _, _ = scene

        def plain(t):
            """Return the plain forward's port record on the identical design and bins."""
            result = sim.forward(design_box=box, design_eps_override=t[jnp.asarray(mapping)],
                n_steps=n, port_s11_freqs=np.asarray(bins, np.float32), checkpoint=False)
            return result.s_params, result.time_series

        start = time.monotonic()
        plain_executable = jax.jit(plain).lower(jnp.asarray(theta, jnp.float32)).compile()
        row['plain_compile_s'] = time.monotonic() - start
        start = time.monotonic()
        _, plain_raw = jax.block_until_ready(plain_executable(jnp.asarray(theta, jnp.float32)))
        row['plain_solve_s'] = time.monotonic() - start
        gradient_record, plain_record = np.asarray(raw), np.asarray(plain_raw)
        if gradient_record.dtype != np.float32 or plain_record.dtype != np.float32:
            raise TypeError('port records must be float32')
        record_path = args.out / f'records_{args.arm}_{args.block}.npz'
        np.savez(record_path, gradient_record=gradient_record, plain_record=plain_record,
            n=np.asarray(n), block=np.asarray(args.block), dt=np.asarray(scene[1]['dt_s']))
        row.update(record_comparison=compare_records(gradient_record, plain_record, n, args.block),
            records=str(record_path), status='complete',
            gpu_h=(compile_s + solve_s + row['plain_compile_s'] + row['plain_solve_s']) / 3600)
        write_json(args.result, row)
    except Exception as failure:
        row.update(status='failed', error=f'{type(failure).__name__}: {failure}',
            failure_host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        write_json(args.result, row)
        raise


def run(args):
    """Simulation input or post-processing routine."""
    args.out.mkdir(parents=True, exist_ok=False)
    summary = dict(mesh='0p25', measurements=[], comparison=None, complete=False,
                   conclusion='')
    destination = args.out / 'arm_measure.json'
    write_json(destination, summary)

    def attempt(arm, block):
        """Wait once for a fresh child and persist its receipt before any next child."""
        label = f'{arm}_{block}'
        result = args.out / f'{label}.json'
        logpath = args.out / f'{label}.log'
        start = time.monotonic()
        with logpath.open('w') as log:
            process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                '--inputs', str(args.inputs), '--prelim', str(args.prelim), '--out', str(args.out),
                '--arm', arm, '--block', str(block), '--result', str(result)],
                stdout=log, stderr=subprocess.STDOUT)
            try:
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
            finally:
                if process.returncode is None:
                    process.terminate()
                    process.wait()
        row = json.loads(result.read_text()) if result.exists() else dict(arm=arm, checkpoint_every=block)
        row.update(exit_code=process.returncode, process_wall_s=time.monotonic() - start,
            process_host_peak_rss_bytes=usage.ru_maxrss * 1024,
            cpu_h=(usage.ru_utime + usage.ru_stime) / 3600, log=str(logpath))
        text = logpath.read_text().lower()
        row['device_memory_exhausted'] = process.returncode != 0 and any(token in text for token in
            ('resource_exhausted', 'cuda_error_out_of_memory', 'gpu memory allocation failed', 'out of memory while trying to allocate'))
        summary['measurements'].append(row)
        write_json(destination, summary)
        return row

    a = attempt('A', 1024)
    if a['exit_code']:
        raise RuntimeError('A failed; see arm_measure.json')
    b = attempt('B', 1024)
    if b['exit_code']:
        if not b['device_memory_exhausted']:
            raise RuntimeError('B failed without device exhaustion; see arm_measure.json')
        retry_b = attempt('B', 4096)
        if retry_b['exit_code']:
            raise RuntimeError('B at 4096 failed; see arm_measure.json')
        retry_a = attempt('A', 4096)
        if retry_a['exit_code']:
            raise RuntimeError('A at 4096 failed; see arm_measure.json')
        summary['comparison'] = dict(n=a['steps'], denominator='absolute value at block 1024; zero/nonzero gives null',
            J_relative=relative_difference(a['J'], retry_a['J']),
            gradient_relative=[relative_difference(x, y) for x, y in zip(a['gradient'], retry_a['gradient'])])
    summary['complete'] = True
    write_json(destination, summary)


def main():
    """Dispatch either the coordinator or one isolated measurement process."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--prelim', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('A', 'B'))
    parser.add_argument('--block', type=int, default=1024)
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    child(args) if args.arm else run(args)


if __name__ == '__main__':
    main()
