"""Acquire board 2 and its ln eps_r tangent with the H scene path."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n9-run-revision-1'])

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
import h_run as hr
import h_smoke as hs
import e4_scene as es
import e4_run as er
import e2_run

RFX_SHA = 'fdcbad700baeea99edefbf48a7af62006ca5c38e'
SCENE_SHA = _public_input('n9-run-revision-1')


def utc():
    """Return an aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def atomic(path, writer, replace=False):
    """Flush and fsync a temporary file before publishing; preserve stage files."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name, delete=False) as f:
        temporary = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            if replace:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
                temporary.unlink()
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data, replace=False):
    """Publish strict JSON, preserving existing files unless explicitly replacing progress."""
    payload = json.dumps(hr.clean(data), indent=2, allow_nan=False).encode() + b'\n'
    atomic(path, lambda f: f.write(payload), replace)


def add_extra_probe(sim, grid, info, specification):
    'Numerical simulation or post-processing.'
    from rfx.runners.nonuniform import pos_to_nu_index
    component, coordinates = specification.split(':')
    position = tuple(float(v)*1e-3 for v in coordinates.split(','))
    sim.add_probe(position=position, component=component)
    index = tuple(int(v) for v in pos_to_nu_index(grid, position))
    channel = dict(name='probe4', kind='field_probe', component=component,
                   declared_position_m=list(position), realized_index=list(index),
                   realized_location_m=[float(v) for v in es.e1_scene.yee_location(grid, index, component)])
    info['channels'].append(channel)
    info['method_channels'].append('probe4')
    info['extra_probe'] = channel


def main():
    """Build the chosen mesh and acquire independent ident, R1 and R2 records."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dx-mm', type=float, choices=(0.5, 0.25, 0.125), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--build-only', action='store_true')
    p.add_argument('--extra-probe', choices=('ez:6.0,6.0,5.0',))
    a = p.parse_args()
    if a.smoke and a.dx_mm != 0.5:
        p.error('--smoke requires --dx-mm 0.5')
    if os.environ['RFX_SOURCE_SHA'] != RFX_SHA or os.environ['ACC_SOURCE_SHA'] != SCENE_SHA:
        raise RuntimeError('source provenance mismatch')
    if jax.__version__ != '0.10.2':
        raise RuntimeError(f'JAX version {jax.__version__}, expected 0.10.2')
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'default')
    device = jax.local_devices()[0]
    if not a.build_only and device.platform != 'gpu':
        raise RuntimeError(f'acquisition requires a GPU; got {device}')
    if not a.build_only and not a.smoke and not a.extra_probe and 'A6000' not in device.device_kind:
        raise RuntimeError(f'acquisition requires A6000; got {device}')
    es.DX_M = a.dx_mm * 1e-3
    a.out.mkdir(parents=True, exist_ok=True)
    build_started = time.perf_counter()
    sim, info = hr.build('2')
    grid = sim._build_nonuniform_grid()
    if a.extra_probe:
        add_extra_probe(sim, grid, info, a.extra_probe)
    n_cells = info['grid']['n_cells']
    dt = float(grid.dt)
    expected = [int(v * 0.5 / a.dx_mm) for v in (48, 46, 20)]
    if info['grid']['cells'] != expected:
        raise RuntimeError(f'realized cells {info["grid"]["cells"]}, expected {expected}')
    if len(info['port']['predicted_cells']) != int(0.5 / a.dx_mm):
        raise RuntimeError('realized port cell count differs from declaration')
    common = dict(dx_mm=a.dx_mm, smoke=a.smoke, n_cells=n_cells, dt_s=dt,
                  rfx_commit=RFX_SHA, scene_commit=SCENE_SHA, jax_version=jax.__version__,
                  numpy_version=np.__version__, device_name=device.device_kind,
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.extra_probe:
        common['extra_probe'] = info['extra_probe']

    def facts(steps, wall):
        """Attach provenance and process high-water memory to one stage."""
        return dict(common, steps=steps, wall_s=wall,
                    cell_steps_per_second=n_cells * steps / wall if wall > 0 else None,
                    peak_device_bytes=er._device_peak_bytes(), peak_host_bytes=er._maxrss_bytes(),
                    written_utc=utc())

    build = dict(facts(0, time.perf_counter() - build_started), **info)
    build_path = a.out / 'build.json'
    if build_path.exists():
        old = json.loads(build_path.read_text())
        if any(old[k] != common[k] for k in common):
            raise RuntimeError('existing build provenance differs')
        print('SKIP build', flush=True)
    else:
        write_json(build_path, build)
    print('BUILD', json.dumps(hr.clean(build)), flush=True)
    if a.build_only:
        return
    eps, sig, fill, _ = es.fill_realized(sim, grid)
    names = [c['name'] for c in info['channels']]

    def progress(stage):
        """Record the last durable stage."""
        write_json(a.out / 'progress.json', dict(facts(0, 0), completed_stage=stage), replace=True)

    def acquire(stage, steps, freqs, identify=False):
        """Run the H acquisition's eps-only JVP and persist arrays before returning."""
        npz_path, json_path = a.out / (stage + '.npz'), a.out / (stage + '.json')
        if npz_path.exists():
            with np.load(npz_path) as saved:
                record = json.loads(str(saved['metadata_json']))
            if record['steps'] != steps or any(record[k] != common[k] for k in common):
                raise RuntimeError(f'{stage}: existing acquisition differs')
            if not json_path.exists():
                write_json(json_path, record)
            elif json.loads(json_path.read_text()) != record:
                raise RuntimeError(f'{stage}: metadata mismatch')
            print('SKIP', stage, flush=True)
            progress(stage)
            return record
        if json_path.exists():
            raise RuntimeError(f'{stage}: JSON exists without arrays')
        meta = []
        f = e2_run.make_observables(sim, steps, freqs, jnp.asarray(eps), jnp.asarray(sig),
                                   jnp.asarray(fill), 'eps', meta)
        started = time.perf_counter()
        primal, tangent = jax.block_until_ready(jax.jvp(f, (jnp.float32(0),), (jnp.float32(1),)))
        wall = time.perf_counter() - started
        record = facts(steps, wall)
        pm = e2_run.port_meta(meta[-1][0])
        if pm['live'] != [tuple(c) for c in info['port']['predicted_cells']]:
            raise RuntimeError('acquisition live port edges differ from build')
        y = er._channels(np.asarray(primal[0]), names, pm)[0]
        dy = er._channels(np.asarray(tangent[0]), names, pm)[0]
        if a.extra_probe:
            y = np.column_stack((y, np.asarray(primal[0])[:, -1]))
            dy = np.column_stack((dy, np.asarray(tangent[0])[:, -1]))
        record.update(port_metadata=pm, method_channels=info['method_channels'], raw_channels=names)
        if identify:
            identification = hs.poles(y[:, :2], dt, steps // 2, steps)
            selected = identification['selected']
            if not a.smoke and selected is None:
                raise RuntimeError('no TM110 identified; cannot fix tau')
            record.update(identification=identification,
                          tau_s=1 / selected['decay_per_s'] if selected else None)
        record = hr.clean(record)
        arrays = dict(y=y, dy0=dy, raw_y=np.asarray(primal[0]), raw_dy0=np.asarray(tangent[0]),
                      accumulator_s0=np.asarray(primal[1]), accumulator_g0=np.asarray(tangent[1]),
                      metadata_json=np.asarray(json.dumps(record, allow_nan=False)))
        atomic(npz_path, lambda f: np.savez(f, **arrays))
        write_json(json_path, record)
        progress(stage)
        print('STAGE', stage, json.dumps(record), flush=True)
        jax.clear_caches()
        return record

    ident = acquire('ident', 2000 if a.smoke else math.ceil(48e-9 / dt), es.sparam_freqs(), True)
    bins_path = a.out / 'bins_hz.txt'
    bins_json = a.out / 'bins.json'
    if not bins_path.exists() or not bins_json.exists():
        with tempfile.TemporaryDirectory(dir=a.out) as temporary:
            hr.freeze_bins(Path(temporary), ident['identification'], a.smoke)
            for name in ('bins_hz.txt', 'bins.json'):
                target = a.out / name
                data = (Path(temporary) / name).read_bytes()
                if name.endswith('.json'):
                    data = json.dumps(dict(json.loads(data), **facts(0, 0))).encode() + b'\n'
                if not target.exists():
                    atomic(target, lambda f, data=data: f.write(data))
    else:
        print('SKIP bins', flush=True)
    if hashlib.sha256(bins_path.read_bytes()).hexdigest() != json.loads(bins_json.read_text())['sha256']:
        raise RuntimeError('frozen bins digest mismatch')
    freqs = np.loadtxt(bins_path, ndmin=1)
    progress('bins')
    n1 = 3000 if a.smoke else math.ceil(6 * ident['tau_s'] / dt)
    n2 = 4000 if a.smoke else math.ceil(16 * ident['tau_s'] / dt)
    acquire('R1', n1, freqs)
    acquire('R2', n2, freqs)
    comparison = a.out / 'R2_vs_R1.json'
    if not comparison.exists():
        differences = {}
        with np.load(a.out / 'R1.npz') as r1, np.load(a.out / 'R2.npz') as r2:
            for key in ('y', 'dy0'):
                peak = np.max(abs(r1[key]), axis=0)
                delta = np.max(abs(r2[key][:n1] - r1[key]), axis=0)
                relative = np.divide(delta, peak, out=np.full_like(delta, np.nan), where=peak > 0)
                differences[key] = dict(zip(info['method_channels'],
                                           [dict(max_abs=float(d), r1_peak=float(p), relative=float(r))
                                            for d, p, r in zip(delta, peak, relative)]))
        write_json(comparison, dict(facts(n1, 0), differences=differences,
                                   formula='max(abs(R2[:n1]-R1),axis=0)/max(abs(R1),axis=0)'))
    else:
        print('SKIP R2_vs_R1', flush=True)
    progress('complete')


if __name__ == '__main__':
    main()
