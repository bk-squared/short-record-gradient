'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import math
import numpy as np


def route_comparison(whole, insert, device):
    'Simulation input or numerical reduction.'
    peak = float(np.max(np.abs(insert['g'])))
    difference = abs(whole['J'] - insert['J'])
    scale = abs(insert['J'])
    grad_delta = np.abs(whole['g'][:16] - insert['g'])
    checks = dict(J=dict(actual=whole['J'], reference=insert['J'], absolute=difference,
                         relative=difference / scale if scale else None, bar_relative=1e-4,
                         passed=bool(math.isfinite(difference) and difference <= 1e-4 * scale)),
        gradient=[dict(component=i, actual=float(a), reference=float(b), absolute=float(d),
                       relative_to_peak=float(d / peak) if peak else None,
                       bar_absolute=1e-3 * peak,
                       passed=bool(math.isfinite(d) and d <= 1e-3 * peak))
                  for i, (a, b, d) in enumerate(zip(whole['g'][:16], insert['g'], grad_delta, strict=True))])
    return dict(passed=checks['J']['passed'] and all(g['passed'] for g in checks['gradient']),
        steps=273555, ell=0., ell_stop_gradient=True, dJ_dell=float(whole['g'][-1]),
        device_kind=device, reference_device_kind=device, held_edges=whole['held_edges'], checks=checks,
        whole_solve_s=whole['solve_s'], insert_solve_s=insert['solve_s'])


def coefficient_read(solver, params):
    'Simulation input or numerical reduction.'
    from n10_qext import coefficient_read as read
    class WholeBox:
        'Simulation input or numerical reduction.'
        def forward(self, **kwargs):
            return solver.forward(kwargs['design_eps_override'], kwargs['n_steps'], gradient=False)
    scene = (WholeBox(), solver.scene[1], solver.box, np.arange(17), solver.scene[4], solver.scene[5])
    return read(scene, params, 2, solver.f)


def coefficient_comparison(solver, initial, device):
    'Simulation input or numerical reduction.'
    import jax
    import jax.numpy as jnp
    from rfx.core.yee import e_update_coeffs
    from n10_qext import ca_steps, distribution, edge_classes, scan_check
    from n10_scene import realized
    info = solver.scene[1]
    grid = solver.scene[0]._build_nonuniform_grid()
    dt = float(grid.dt)
    geometry = realized(solver.scene)
    held = solver.held_edges
    if held is None:
        raise RuntimeError('plumbing (i) must provide native held edges before the coefficient read')
    expected_edges = sorted((2, *cell) for port in geometry['ports'] for cell in port['edge_indices'])
    readings, scans, receipts = [], [], []
    for ell in (np.float32(0), np.float32(math.log(.5))):
        params = np.asarray(initial, np.float32).copy()
        params[-1] = ell
        ca, stepped, receipt = coefficient_read(solver, params)
        readings.append(ca)
        receipts.append(receipt)
        masks = edge_classes(ca[2].shape, 2, info['resolved_lo'], info['resolved_hi_inclusive'], geometry['ports'])
        indices = np.indices(ca[2].shape)
        safe = np.ones(ca[2].shape, bool)
        for axis, size in enumerate(ca[2].shape):
            safe &= (indices[axis] >= 3) & (indices[axis] <= size - 4)
        for port in geometry['ports']:
            for cell in port['edge_indices']:
                safe &= np.maximum.reduce([abs(indices[a] - cell[a]) for a in range(3)]) >= 3
        try:
            scan = dict(passed=True, classes=scan_check(ca[2], stepped[2], masks, geometry['ports']))
        except RuntimeError as exc:
            scan = dict(passed=False, error=str(exc))
        scan.update(mask_contract='n10 scan_check: >=3 indices from walls and wire edges, split by insert bounds',
                    mask_indices_by_class={name: np.argwhere(masks[name] & safe).tolist()
                                           for name in ('insert_interior', 'fill_interior')})
        scans.append(scan)
    zero, half = readings[0][2], readings[1][2]
    indices = np.indices(half.shape)
    mask = np.ones(half.shape, bool)
    for axis, size in enumerate(half.shape):
        mask &= (indices[axis] >= 3) & (indices[axis] <= size - 4)
    for axis, i, j, k in held:
        if axis == 2:
            mask[i, j, k] = False
    expected_fun = jax.jit(lambda ell: e_update_coeffs(
        jnp.float32(2.2), jnp.float32(info['sigma_S_m']) * jnp.exp(ell), dt)[0])
    expected = [np.asarray(expected_fun(jnp.float32(ell)), np.float32) for ell in (0., math.log(.5))]
    unique = distribution(half[mask])
    interior_ok = bool(mask.any() and len(unique) == 1 and
                       np.all(half[mask].view(np.uint32) == expected[1].view(np.uint32)))
    held_rows = []
    for axis, i, j, k in held:
        first, second = readings[0][axis][i, j, k], readings[1][axis][i, j, k]
        held_rows.append(dict(edge=[axis, i, j, k], zero=distribution(np.asarray([first])),
                              half=distribution(np.asarray([second])),
                              passed=bool(first.view(np.uint32) == second.view(np.uint32))))
    membership = sorted(held) == expected_edges and len(held) == len(expected_edges) == 2
    checks = dict(one_interior_ca=dict(passed=interior_ok, read=unique,
                                      expected=distribution(np.asarray([expected[1]]))),
                  held_values=dict(passed=all(r['passed'] for r in held_rows), edges=held_rows),
                  exactly_two_wire_edges=dict(passed=membership, actual=held, expected=expected_edges),
                  native_scan_read_consistency=dict(passed=all(scan['passed'] for scan in scans)))
    steps = [float(ca_steps(read[2][mask])[0]) for read in readings]
    alpha_d = [-math.log(float(read[2][mask][0])) / (2 * dt) for read in readings]
    alpha_l = solver.alpha_l
    realized_ratio = (alpha_l - alpha_d[0] + alpha_d[1]) / alpha_l
    return dict(passed=all(c['passed'] for c in checks.values()), checks=checks,
        device_kind=device, n_steps=2, dt_s=dt, ell_float32=[0., float(np.float32(math.log(.5)))],
        sigma_float32=[float(jax.jit(lambda ell: jnp.float32(info['sigma_S_m']) * jnp.exp(ell))(
            jnp.float32(ell))) for ell in (0., math.log(.5))],
        coefficient_receipts=receipts, held_edges=held, realized_grid=geometry,
        one_ca_mask_contract='Ez >=3 indices from all PEC walls, excluding held edges only',
        one_ca_mask_indices=np.argwhere(mask).tolist(), interior_zero=distribution(zero[mask]),
        deficit_steps_2m24=dict(zero=steps[0], half=steps[1]),
        alpha_d_realized=alpha_d, predicted_step0_alpha_ratio_from_ca=realized_ratio,
        original_prediction=dict(ratio=.535, band=.003, superseded_by_ca_read=True),
        scan_check_beside=scans)


def plumbing(out, scene, frozen, device, checkpoint, hold_solver, deadline, record_host_oom=None):
    'Simulation input or numerical reduction.'
    import time
    from a5_common import n6
    from r23_dl1 import Solves as InsertSolves
    from a5_run import checkpoint_during_run
    from r23_dl1_common import clean
    initial = np.asarray([*frozen['initial_theta'], 0.], np.float32)
    save = n6.n5().save_state
    path = out / 'checkpoint.json'
    state = n6.n5().load_state(path) if path.exists() else dict(
        config=checkpoint, completed=[], pending=None, stopped=None)
    if state['config'] != checkpoint:
        raise RuntimeError('plumbing checkpoint configuration differs')
    if record_host_oom:
        if not state['pending']:
            raise RuntimeError('host OOM requires the interrupted pending plumbing run')
        state['pending']['failures'].append(dict(kind='host OOM', message=record_host_oom))
        save(path, state)
    hold_solver.alpha_l = frozen['alpha_q_per_s']
    for phase in ('i', 'ii'):
        receipt_path = out / ('plumbing_' + phase + '.json')
        if phase in state['completed']:
            import json
            receipt = json.loads(receipt_path.read_text())
            if not receipt['passed']:
                raise RuntimeError('plumbing miss: no automatic continuation')
            hold_solver.held_edges = tuple(tuple(e) for e in receipt['held_edges'])
            continue
        if time.time() + 1200 > deadline:
            save(path, state)
            return
        pending = state['pending'] or dict(phase=phase, failures=[], attempts=0)
        if any(pending['failures'].count(f) >= 2 for f in pending['failures']):
            state['stopped'] = 'same plumbing failure twice at one run'
            save(path, state)
            raise RuntimeError('same plumbing failure twice at one run')
        pending['attempts'] += 1
        state['pending'] = pending
        save(path, state)
        try:
            with checkpoint_during_run(path, state):
                if phase == 'i':
                    whole = hold_solver.run(initial, frozen['steps_A'])
                    native = InsertSolves(scene, frozen['bins_hz'], out / 'insert')
                    insert = native.run(initial[:16], frozen['steps_A'])
                    receipt = route_comparison(whole, insert, device)
                else:
                    receipt = coefficient_comparison(hold_solver, initial, device)
            receipt.update(attempts=pending['attempts'], operational_failures=pending['failures'])
            receipt = clean(receipt)
            n6.n5().atomic_json(receipt_path, receipt)
            state['completed'].append(phase)
            state['pending'] = None
            save(path, state)
        except Exception as exc:
            pending['failures'].append(n6.failure_detail(exc))
            if any(pending['failures'].count(f) >= 2 for f in pending['failures']):
                state['stopped'] = 'same plumbing failure twice at one run'
            save(path, state)
            raise
        print('A5B_PLUMBING', phase, receipt['passed'], flush=True)
        if not receipt['passed']:
            raise RuntimeError('plumbing miss: no automatic continuation')
    n6.n5().atomic_json(out / 'comparison.json', dict(passed=True, device_kind=device,
                                                    plumbing_i='plumbing_i.json', plumbing_ii='plumbing_ii.json'))
