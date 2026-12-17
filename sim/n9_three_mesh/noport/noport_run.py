'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['noport-run-revision-1', 'noport-run-revision-2'])

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
import resource
import sys
import time

import numpy as np

ALPHA = {0.5: 3.532695e6, 0.25: 3.501426e6}
RFX_SHA = 'fdcbad700baeea99edefbf48a7af62006ca5c38e'
ACC_SHA = _public_input('noport-run-revision-1')
IDENT_SHA = _public_input('noport-run-revision-2')
EMPTY_NOTE = ''


def write_json(path, data):
    """Publish JSON using the parent analysis's strict scalar conversion."""
    from n9_analyse import write_json as write
    write(path, data)


def edge_masks(fill, component):
    """Partition node-shaped E edges into four-fill, wall-plane and beyond-hi sets."""
    fill = np.asarray(fill, dtype=bool)
    interior = fill.copy()
    for axis in range(3):
        if axis == component:
            continue
        previous = np.zeros_like(fill)
        dst, src = [slice(None)] * 3, [slice(None)] * 3
        dst[axis], src[axis] = slice(1, None), slice(None, -1)
        previous[tuple(dst)] = interior[tuple(src)]
        interior &= previous
    indices = np.indices(fill.shape)
    beyond = indices[component] == fill.shape[component] - 1
    wall = ~(interior | beyond)
    return dict(interior=interior, wall_plane=wall, beyond_hi=beyond)


def ca_steps(ca):
    """Express the recorded float32 coefficient deficit in units of 2**-24."""
    return (1.0 - np.asarray(ca, dtype=np.float64)) * 2**24


def record_steps(alpha, dt, te):
    'Numerical simulation or post-processing.'
    return math.ceil((te + 2.6 / alpha) / dt)


def summary_rows(selected, check, alpha):
    'Numerical simulation or post-processing.'
    rows = []
    for r, pole in zip((1.5, 2.0, 2.5), selected):
        row = dict(R_alpha_pred=r, selection=pole, alpha_per_s=None,
                   alpha_ratio_minus_one=None, within_5e_4=False)
        if pole['status'] == 'selected':
            value = pole['alpha_per_s']
            error = value / alpha - 1
            row.update(alpha_per_s=value, alpha_ratio_minus_one=error,
                       within_5e_4=abs(error) <= 5e-4)
        rows.append(row)
    difference = None
    if selected[-1]['status'] == check['status'] == 'selected':
        difference = abs(selected[-1]['alpha_per_s'] / check['alpha_per_s'] - 1)
    return dict(records=rows, identification_check_selection=check,
                identification_relative_difference=difference,
                identification_within_1e_4=difference is not None and difference <= 1e-4,
                selection_status='selected' if all(p['status'] == 'selected' for p in [*selected, check])
                else 'cannot judge', verdict=EMPTY_NOTE)


def build(dx):
    """Reuse E4 constants and helpers to build board 2 with a soft source and three probes."""
    import e4_scene as es
    import h_run as hr
    from rfx import Simulation
    from rfx.geometry.csg import Box
    from rfx.runners.nonuniform import pos_to_nu_index
    es.DX_M = dx * 1e-3
    qd = hr.BOARDS['2'][1]
    nz = round(es.BOX_DRAWN_M[2] / es.DX_M)
    sim = Simulation(freq_max=es.FREQ_MAX_HZ, domain=es.BOX_DRAWN_M, boundary='pec',
                     dx=es.DX_M, dz_profile=np.full(nz, es.DX_M), precision='float32')
    sig = es.sigma_fill(qd)
    sim.add_material('e4_fill', eps_r=es.EPS_R_FILL, sigma=sig)
    sim.add(Box((0., 0., 0.), es.BOX_DRAWN_M), material='e4_fill')
    pulse = es.make_pulse()
    position = tuple(v * 1e-3 for v in hr.BOARDS['2'][0][1])
    sim.add_source(position, 'ez', waveform=pulse, amplitude_kind='current')
    grid = sim._build_nonuniform_grid()
    channels = []
    for name, comp, pos in es.FIELD_PROBES:
        sim.add_probe(position=pos, component=comp)
        idx = tuple(int(v) for v in pos_to_nu_index(grid, pos))
        channels.append(dict(name=name, kind='field_probe', component=comp,
                             declared_position_m=list(pos), realized_index=list(idx),
                             realized_location_m=list(es.e1_scene.yee_location(grid, idx, comp))))
    _, _, _, fill_info = es.fill_realized(sim, grid)
    if not fill_info['fill_is_every_real_cell'] or any(p.impedance != 0.0 for p in sim._ports):
        raise RuntimeError('noport scene realization differs')
    lines = es.e1_scene._node_lines(grid)
    shape = [int(grid.nx), int(grid.ny), int(grid.nz)]
    cells = [v - 1 for v in shape]
    box = [float(line[-1] - line[0]) for line in lines]
    info = dict(q_d=qd, tau_d_s=es.tau_d(qd), boundary='pec (all six faces)', precision='float32',
                fill=dict(eps_r=es.EPS_R_FILL, tan_delta=1/qd, at_hz=es.F_LOSS_HZ,
                          sigma_declared_S_per_m=sig, eps0=es.eps0(), realized=fill_info),
                freq_max_hz=es.FREQ_MAX_HZ, band_hz=list(es.BAND_HZ), n_freqs=es.N_FREQS,
                f_step_hz=es.F_STEP_HZ, pulse=es.pulse_facts(pulse, float(grid.dt)),
                dz_profile=dict(n=nz, value_m=es.DX_M, constant=True),
                grid=dict(type=type(grid).__name__, shape_nodes=shape, cells=cells,
                          n_cells=math.prod(cells), dt_s=float(grid.dt), dx_m=float(grid.dx),
                          dy_m=float(grid.dy), dz_min_m=float(np.min(grid.dz)),
                          dz_max_m=float(np.max(grid.dz)),
                          pads={k: int(getattr(grid, k)) for k in
                                ('pad_x_lo', 'pad_x_hi', 'pad_y_lo', 'pad_y_hi', 'pad_z_lo', 'pad_z_hi')},
                          node_span_m=[[float(line[0]), float(line[-1])] for line in lines]),
                channels=channels, method_channels=list(es.FIELD_PROBE_NAMES),
                ports=[dict(impedance_ohm=p.impedance) for p in sim._ports if p.impedance != 0.0],
                source=dict(position_m=list(position), component='ez', amplitude_kind='current',
                            realized_index=list(pos_to_nu_index(grid, position))),
                closed_form_hz=dict(box_used_m=box, box_is='built grid PEC planes',
                    tm_mn0=es.closed_form_tm(box[0], box[1]),
                    yee_lattice_tm_mn0_not_declared=es.yee_lattice_tm(
                        box[0], box[1], float(grid.dx), float(grid.dy), float(grid.dt))))
    return sim, info


class CoeffOnlyComplete(Exception):
    """End a coefficient-only dispatch before the original time loop starts."""


@contextmanager
def coefficient_capture(out, dx, only=False):
    """Observe the exact materials and dt passed by the graded runner, without editing rfx."""
    import jax
    import rfx.runners.nonuniform as runner
    from rfx.core.yee import e_component_coeffs
    original = runner.run_nonuniform

    def observed(grid, materials, *args, **kwargs):
        """Evaluate coefficient bits on-device before forwarding the identical arguments."""
        ca, _ = jax.block_until_ready(jax.jit(
            lambda m: e_component_coeffs(m, grid.dt, (False, False, False)))(materials))
        fill = np.asarray(materials.eps_r) > 1.0 + 1e-6
        result = dict(dx_mm=dx, dt_s=float(grid.dt), device=str(jax.local_devices()[0]),
                      route='rfx/runners/nonuniform.py:1760-1762 -> run_nonuniform(grid, materials, n_steps)',
                      components={})
        for c, name in enumerate(('ex', 'ey', 'ez')):
            values = ca_steps(ca[c])
            groups = {}
            for label, mask in edge_masks(fill, c).items():
                v = values[mask]
                groups[label] = dict(count=int(mask.sum()), min_steps=float(v.min()) if v.size else None,
                                     max_steps=float(v.max()) if v.size else None,
                                     unique_steps=np.unique(v).tolist())
            result['components'][name] = groups
        write_json(out / 'coeff.json', result)
        print('COEFFICIENTS', json.dumps(result), flush=True)
        if dx == 0.5 and any(g['interior']['min_steps'] != 113 or g['interior']['max_steps'] != 113
                             for g in result['components'].values()):
            raise RuntimeError('STOP: smoke coefficient steps differ from 113')
        if only:
            raise CoeffOnlyComplete()
        return original(grid, materials, *args, **kwargs)

    runner.run_nonuniform = observed
    try:
        yield
    finally:
        runner.run_nonuniform = original


def acquire(a):
    """Build, read coefficients and store the unmodified float32 field-probe record."""
    import jax
    sim, info = build(a.dx_mm)
    dt = info['grid']['dt_s']
    te = info['pulse']['t0_s'] + info['pulse']['cutoff'] * info['pulse']['tau_s']
    info.update(dx_mm=a.dx_mm, dt_s=dt, t_e=te, rfx_commit=RFX_SHA, scene_commit=ACC_SHA,
                jax_version=jax.__version__, numpy_version=np.__version__,
                device_name=jax.local_devices()[0].device_kind,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.mode == 'acquire':
        steps = 3000 if a.smoke else record_steps(ALPHA[a.dx_mm], dt, te)
        info.update(steps=steps, record_R_s=steps*dt, record_R_steps=steps,
                    alpha_pred_per_s=ALPHA[a.dx_mm])
    else:
        steps = 1
    write_json(a.out / 'build.json', info)
    print('BUILD', json.dumps(info), flush=True)
    started = time.perf_counter()
    try:
        with coefficient_capture(a.out, a.dx_mm, a.mode == 'coeff'):
            result = sim.run(n_steps=steps, compute_s_params=False)
            y = np.asarray(jax.block_until_ready(result.time_series))
    except CoeffOnlyComplete:
        return
    wall = time.perf_counter() - started
    if y.shape != (steps, 3) or y.dtype != np.float32 or not np.isfinite(y).all():
        raise RuntimeError(f'invalid recorded data: {y.shape}, {y.dtype}')
    np.savez(a.out / 'record.npz', y=y, dt=dt, t_e=te)
    timing = dict(steps=steps, wall_s=wall, cell_steps_per_second=info['grid']['n_cells']*steps/wall,
                  peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  shape=list(y.shape), dtype=str(y.dtype), smoke=a.smoke,
                  formula='n_cells * steps / wall_s; wall includes coefficient JIT and forward compilation')
    write_json(a.out / 'timing.json', timing)
    print('ACQUIRED', json.dumps(timing), flush=True)


def identify(a):
    'Numerical simulation or post-processing.'
    from n9_analyse import identify_window, select_pole
    build_info = json.loads((a.record_dir / 'build.json').read_text())
    coeff = json.loads((a.record_dir / 'coeff.json').read_text())
    with np.load(a.record_dir / 'record.npz') as record:
        y, dt, te = record['y'], float(record['dt']), float(record['t_e'])
    alpha = ALPHA[build_info['dx_mm']]
    centre = build_info['closed_form_hz']['yee_lattice_tm_mn0_not_declared']['TM110']

    def window(bounds, label, full=False):
        'Numerical simulation or post-processing.'
        result = identify_window(y, dt, te, alpha, bounds, 0. if full else centre, a.out, label, full)
        if full:
            return result
        filtered = dict(result, poles=[p for p in result['poles'] if abs(p['frequency_hz']) <= 1e6])
        selected = select_pole(filtered, 0., alpha, centre)
        write_json(a.out / (label + '_selection.json'), selected)
        return selected

    selected = [window((r/4, r), f'R{r:g}') for r in (1.5, 2., 2.5)]
    check = window((1.25, 2.5), 'R2.5_nested')
    try:
        full = window((.625, 2.5), 'R2.5_fullband', True)
    except subprocess.CalledProcessError:
        full = json.loads((a.out / 'R2.5_fullband.json').read_text())
        if full.get('status') != 'planned':
            raise
        full['poles'] = []
    others = [dict(p, alpha_ratio=p['alpha_per_s']/alpha) for p in full['poles']
              if p['alpha_per_s'] > 0 and 5e9 <= p['frequency_hz'] <= 11e9]
    summary = summary_rows(selected, check, alpha)
    summary.update(alpha_pred_per_s=alpha, P0=coeff, other_passive_poles=others,
                   full_band_status=full['status'], identification_commit=IDENT_SHA)
    write_json(a.out / 'summary.json', summary)


def main():
    """Dispatch acquisition, standalone coefficient reads, or isolated identification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('acquire', 'coeff', 'identify'))
    parser.add_argument('--dx-mm', nargs='+', type=float, choices=(.5, .25, .125))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--record-dir', type=Path)
    parser.add_argument('--smoke', action='store_true')
    if 'identify' in sys.argv[1:]:
        import n9_analyse
    a = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'identify':
        if not a.record_dir:
            parser.error('identify requires --record-dir')
        identify(a)
        return
    import jax
    if jax.__version__ != '0.10.2':
        raise RuntimeError(f'JAX {jax.__version__}; expected 0.10.2')
    if os.environ.get('RFX_SOURCE_SHA') != RFX_SHA or os.environ.get('ACC_SOURCE_SHA') != ACC_SHA:
        raise RuntimeError('source provenance mismatch')
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'default')
    meshes = a.dx_mm or [.5]
    if a.mode == 'acquire' and (len(meshes) != 1 or meshes[0] not in ALPHA):
        parser.error('acquire requires one of 0.5 or 0.25 mm')
    if a.smoke and (a.mode != 'acquire' or meshes != [.5]):
        parser.error('smoke requires acquire at 0.5 mm')
    root = a.out
    for dx in meshes:
        a.dx_mm = dx
        a.out = root / f'dx{dx:g}' if a.mode == 'coeff' else root
        a.out.mkdir(parents=True, exist_ok=True)
        acquire(a)


if __name__ == '__main__':
    main()
