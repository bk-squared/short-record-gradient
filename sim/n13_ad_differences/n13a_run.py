'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n13a-run-revision-1', 'n13a-run-input-2'])

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from n13a_analyse import ROUTES

RFX_SHA = 'fdcbad700baeea99edefbf48a7af62006ca5c38e'
SCENE_SHA = _public_input('n13a-run-revision-1')


def dtype_inventory(value, prefix):
    """Return every floating/complex array dtype without copying device arrays."""
    import jax
    answer = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(value)[0]:
        if hasattr(leaf, 'dtype') and np.dtype(leaf.dtype).kind in 'fc':
            answer[prefix + jax.tree_util.keystr(path)] = str(leaf.dtype)
    return answer


def require_float64(inventory):
    """Refuse any floating array below float64 or complex128 precision."""
    bad = {k: v for k, v in inventory.items() if v not in ('float64', 'complex128')}
    if not inventory or bad:
        raise RuntimeError(f'float64 requirement refused: {bad or "empty dtype inventory"}')


@contextmanager
def precision_guard(out, write_json):
    """Inspect the actual scan setup before any step; restore the native builder."""
    import rfx.nonuniform as nu
    from rfx.core.yee import e_component_coeffs
    original = nu._build_nu_scan
    reports = []

    def checked(grid, materials, *args, **kwargs):
        setup = original(grid, materials, *args, **kwargs)
        inventory = {}
        for label, value in (('materials', materials), ('carry', setup.carry_init),
                             ('invariants', setup.invariants), ('source', setup.src_waveforms),
                             ('frequencies', setup.sp_freqs),
                             ('electric_update_coefficients', e_component_coeffs(materials, grid.dt))):
            inventory.update(dtype_inventory(value, label))
        report = dict(dtypes=inventory, passed=False, stage='before_time_step')
        try:
            require_float64(inventory)
        except RuntimeError as exc:
            report['refusal'] = str(exc)
            write_json(out / 'precision_refusal.json', report)
            raise
        report['passed'] = True
        reports.append(report)
        return setup

    nu._build_nu_scan = checked
    try:
        yield reports
    finally:
        nu._build_nu_scan = original


def digest(path):
    """Hash a small provenance input verbatim."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    'Numerical simulation or post-processing.'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route', choices=tuple(ROUTES), required=True)
    p.add_argument('--n8-record', type=Path, default=Path(_public_input('n13a-run-input-2')))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    os.environ['JAX_PLATFORMS'] = 'cpu'
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_default_matmul_precision', 'highest')
    import jax.numpy as jnp
    import e2_run
    import e4_run as er
    import e4_scene as es
    import h_smoke as hs
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'native_stops'))
    from n8_run import atomic, write_json
    if os.environ.get('RFX_SOURCE_SHA') != RFX_SHA or os.environ.get('ACC_SOURCE_SHA') != SCENE_SHA:
        raise RuntimeError('pinned source provenance mismatch')
    if jax.__version__ != '0.10.2' or any(d.platform != 'cpu' for d in jax.local_devices()):
        raise RuntimeError('requires JAX 0.10.2 on CPU')
    started = time.perf_counter()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    source_hashes = {name: digest(a.n8_record / name) for name in
                     ('ident.json', 'build.json', 'bins.json', 'bins_hz.txt', 'reference.json')}
    ident = json.loads((a.n8_record / 'ident.json').read_text())
    build = json.loads((a.n8_record / 'build.json').read_text())
    reference = json.loads((a.n8_record / 'reference.json').read_text())
    bins = json.loads((a.n8_record / 'bins.json').read_text())
    if source_hashes['bins_hz.txt'] != bins['sha256']:
        raise RuntimeError('N-8 frozen bins digest mismatch')
    selected = ident['identification']['selected']
    alpha, frequency = selected['decay_per_s'], selected['f_hz']
    es.DX_M = .5e-3
    sim, info = hs.build(('n8', (6., 7.5, 0.), .5), 8402.165, precision='float64')
    grid = sim._build_nonuniform_grid()
    dt = float(grid.dt)
    if info['grid']['cells'] != [48, 46, 20] or info['port']['predicted_cells'] != build['port']['predicted_cells']:
        raise RuntimeError('realized grid or port differs from N-8')
    if dt != reference['dt_s'] or info['pulse'] != build['pulse']:
        raise RuntimeError('time step or pulse differs from N-8')
    steps = math.ceil(16 / alpha / dt)
    if steps != reference['steps']:
        raise RuntimeError('reference length differs from N-8')
    plan = dict(dt_s=dt, alpha_per_s=alpha, frequency_hz=frequency, steps=steps,
                T_origin='run_start', record_rule='ceil(16/alpha/dt)',
                bins_sha256=source_hashes['bins_hz.txt'])
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(route=a.route, theta=ROUTES[a.route], plan=plan, scene=info,
                rfx_commit=RFX_SHA, scene_commit=SCENE_SHA, jax_version=jax.__version__,
                source_hashes=source_hashes, runner_sha256=digest(Path(__file__)),
                numpy_version=np.__version__, device=str(jax.local_devices()[0]),
                allocated_cpu=int(os.environ.get('N13_CPU', '8')))
    write_json(a.out / 'build.json', meta)
    eps, sig, fill, _ = es.fill_realized(sim, grid)
    freqs = np.loadtxt(a.n8_record / 'bins_hz.txt', ndmin=1)
    observed_meta = []
    f = e2_run.make_observables(sim, steps, freqs, jnp.asarray(eps), jnp.asarray(sig),
                               jnp.asarray(fill), 'eps', observed_meta)
    try:
        with precision_guard(a.out, write_json) as audits:
            if a.route == 'ad':
                primal, tangent = jax.block_until_ready(jax.jvp(f, (jnp.float64(0),), (jnp.float64(1),)))
            else:
                primal = jax.block_until_ready(f(jnp.float64(ROUTES[a.route])))
                tangent = None
    except Exception as exc:
        write_json(a.out / 'failure.json', dict(route=a.route, error_type=type(exc).__name__,
                   error=str(exc), wall_s=time.perf_counter()-started,
                   assembled_dtypes=dtype_inventory((eps, sig), 'base_materials')))
        raise
    if not audits:
        raise RuntimeError('native scan precision guard was not reached')
    output_dtypes = dtype_inventory(primal, 'primal')
    if tangent is not None:
        output_dtypes.update(dtype_inventory(tangent, 'tangent'))
    require_float64(output_dtypes)
    names = [c['name'] for c in info['channels']]
    pm = e2_run.port_meta(observed_meta[-1][0])
    if pm['live'] != [tuple(c) for c in info['port']['predicted_cells']]:
        raise RuntimeError('acquired port edges differ from build')
    y = er._channels(np.asarray(primal[0]), names, pm)[0]
    arrays = dict(y=y, raw_y=np.asarray(primal[0]), accumulator_s0=np.asarray(primal[1]),
                  accumulator_v=np.asarray(primal[2]), accumulator_i=np.asarray(primal[3]))
    if tangent is not None:
        arrays.update(dy0=er._channels(np.asarray(tangent[0]), names, pm)[0],
                      raw_dy0=np.asarray(tangent[0]), accumulator_g0=np.asarray(tangent[1]))
    require_float64(dtype_inventory(arrays, 'saved'))
    elapsed = time.perf_counter()-started
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    meta.update(precision_audit=dict(passed=True, setup=audits, outputs=output_dtypes),
                port_metadata=pm, wall_s=elapsed, peak_host_bytes=er._maxrss_bytes(),
                allocated_cpu_h=elapsed*meta['allocated_cpu']/3600, gpu_h=0.,
                process_cpu_h=(usage_after.ru_utime+usage_after.ru_stime-usage_before.ru_utime-usage_before.ru_stime)/3600)
    arrays['metadata_json'] = np.asarray(json.dumps(meta, allow_nan=False))
    atomic(a.out / 'reference.npz', lambda f: np.savez(f, **arrays))
    write_json(a.out / 'reference.json', meta)
    print('N13A_RECORD_COMPLETE', a.route, json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
