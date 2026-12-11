"""Frozen N-10 scene, physical clocks, and build-only realized-grid receipt."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import importlib
import json
import math
import os
from pathlib import Path


RFX_SHA = '4c7bbf2fb07ca139ed470b1353164e48cfa6386d'
MESHES = {'0p5': .0005, '0p25': .00025, '0p167': .001 / 6}
START_HZ = 6084091396.610092
ROUND23_HWHM_HZ = 1220626.795775488



def scales(f_hz, q):
    """Return HWHM in Hz and amplitude lifetime in seconds from positive f,Q."""
    if not math.isfinite(f_hz) or not math.isfinite(q) or min(f_hz, q) <= 0:
        raise ValueError('positive finite frequency and Q required')
    return dict(half_width_hz=f_hz / (2 * q), tau_s=q / (math.pi * f_hz))


def initial_duration(f_hz):
    """Simulation input or post-processing routine."""
    return 16 * scales(f_hz, 3000)['tau_s']


def extension_duration(duration, alpha, q, *, q_extended, window_extended, window_ok):
    """Simulation input or post-processing routine."""
    if not window_ok and window_extended:
        raise RuntimeError('second preliminary window failure; mesh stopped')
    next_duration = duration
    if q > 3000 and not q_extended:
        next_duration = max(next_duration, 16 / alpha)
        q_extended = True
    if not window_ok:
        next_duration = max(next_duration, 20 / alpha)
        window_extended = True
    return next_duration, q_extended, window_extended


def window_bounds(source_end_s, alpha):
    """Return both source-off windows in seconds using the pilot alpha."""
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError('positive finite alpha required')
    return [(source_end_s + a / alpha, source_end_s + b / alpha)
            for a, b in ((2, 8), (3, 10))]


def build(mesh):
    """Build round 23 unchanged, including its physical 0.5 mm port extent."""
    from r23_dl1 import build as frozen_build
    if mesh not in MESHES:
        raise ValueError(f'unknown mesh {mesh}')
    return frozen_build(dx=MESHES[mesh])


def pulse_times():
    """Return excitation peak and source end from the frozen pulse object."""
    from e4_scene import make_pulse
    pulse = make_pulse()
    return float(pulse.t0), float(pulse.t0 + pulse.cutoff * pulse.tau)


def environment(gpu):
    """Refuse a different JAX, solver archive, or requested execution backend."""
    import jax
    import rfx
    if jax.__version__ != '0.10.2' or jax.default_backend() != ('gpu' if gpu else 'cpu'):
        raise RuntimeError(f'unexpected JAX/backend: {jax.__version__}/{jax.default_backend()}')
    if os.environ['N10_RFX_SHA'] != RFX_SHA:
        raise RuntimeError('solver commit differs from N-1')
    jax.config.update('jax_enable_x64', False)
    return dict(jax=jax.__version__, rfx_path=rfx.__file__, rfx_commit=RFX_SHA,
                job=os.environ['JOB_ID'], device=jax.devices()[0].device_kind)


def realized(scene):
    """Quote grid arrays, wire edges and insert/block volumes without stepping."""
    import numpy as np
    import e1_scene
    sim, info, box, mapping, layouts, names = scene
    grid = sim._build_nonuniform_grid()
    lines = e1_scene._node_lines(grid)
    sizes = e1_scene._cell_sizes(grid)
    node_shape = [len(x) for x in lines]
    cell_shape = [len(x) for x in sizes]
    ports = []
    for port in info['ports']:
        pos = tuple(v * 1e-3 for v in port['position_mm'])
        cells, mid = e1_scene.predict_wire_port_cells(grid, pos, port['extent_mm'] * 1e-3, 'ez')
        ports.append(dict(edge_indices=cells, midpoint_index=mid,
                          position_node_m=e1_scene.position_of_index(grid, cells[0]),
                          midpoint_ez_m=e1_scene.yee_location(grid, mid, 'ez'),
                          edge_ez_positions_m=[e1_scene.yee_location(grid, c, 'ez') for c in cells],
                          wire_length_m=sum(float(sizes[2][c[2]]) for c in cells),
                          endpoint_nodes_m=[e1_scene.position_of_index(grid, cells[0]),
                                            e1_scene.position_of_index(grid, (*cells[-1][:2], cells[-1][2] + 1))]))
    lo, hi = info['resolved_lo'], info['resolved_hi_inclusive']
    widths = [sizes[d][lo[d]:hi[d] + 1] for d in range(3)]
    volumes = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None, :]
    if volumes.shape != mapping.shape:
        raise RuntimeError('built insert and override map shapes differ')
    n = math.prod(cell_shape)
    per_field = n * 4
    return dict(node_shape=node_shape, cell_shape=cell_shape, n_cells=math.prod(cell_shape),
                node_interval_shape=[n - 1 for n in node_shape],
                cell_count_convention='stored padded cells, including each final cell without a following node',
                node_span_m=[[float(x[0]), float(x[-1])] for x in lines],
                cell_sizes_m=[np.unique(x).tolist() for x in sizes], dt_s=float(grid.dt),
                ports=ports, insert_volume_m3=float(volumes.sum()),
                block_volumes_m3=[float(volumes[mapping == k].sum()) for k in range(16)],
                insert_shape=list(mapping.shape), scalar_field_bytes=per_field,
                six_fields_bytes=6 * per_field, estimated_working_bytes=96 * per_field,
                memory_formula='stored padded cell count * 4 bytes per float32 field; 96 scalar arrays is a provisional working estimate',
                wire_status='grid-resolved edges; live edge metadata must also agree after forward')


def import_closure():
    """Import every staged repository module and external import before build."""
    source = Path(os.environ['N10_SOURCE'])
    manifest = json.loads((source / 'n10_closure.json').read_text())
    for name in sorted(set(manifest['modules']) | set(manifest['external_imports']) | {'rfx'}):
        mod = importlib.import_module(name)
        if name in manifest['modules']:
            expected = source / manifest['modules'][name]
            if Path(mod.__file__).resolve() != expected.resolve():
                raise RuntimeError(f'import origin mismatch: {name}: {mod.__file__} != {expected}')
        print('N10_IMPORT_OK', name, getattr(mod, '__file__', 'built-in'), flush=True)
    from e1_scene import _load_tutorial
    from e1_completion import _load_harminv
    for loader in (_load_tutorial, _load_harminv):
        print('N10_FILE_IMPORT_OK', loader().__file__, flush=True)


def main():
    """CPU import and grid smoke only; never call forward or run."""
    p = argparse.ArgumentParser()
    p.add_argument('--mesh', choices=MESHES, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    env = environment(False)
    import_closure()
    scene = build(a.mesh)
    from r23_dl1_common import write
    receipt = dict(mesh=a.mesh, environment=env, scene=scene[1], realized_grid=realized(scene))
    write(a.out / 'grid.json', receipt)
    print('N10_BUILT', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
