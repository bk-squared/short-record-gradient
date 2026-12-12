"""Continue a finished N5 arm once, with forty constant-rate Adam steps."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import n5_arm
from n5_arm import _public_input, ROUND28, atomic_json, load_state, mean_end, resume_state, save_state


def continuation_step(params, m, v, gradient, iteration, maxlr):
    """Keep the final rate and block bounds, retaining Adam's absolute step count."""
    lr = .1 * maxlr
    m = .9 * m + .1 * gradient
    v = .999 * v + .001 * gradient ** 2
    trial = params.astype(float) - lr * (m / (1 - .9 ** (iteration + 1))) / (
        np.sqrt(v / (1 - .999 ** (iteration + 1))) + 1e-8)
    blocks = np.clip([trial[0] + trial[1], trial[0] - trial[1]], 1., 10.)
    new = np.array([(blocks[0] + blocks[1]) / 2, (blocks[0] - blocks[1]) / 2], np.float32)
    return new, m, v, lr


def initial_state(arm, config, maxlr):
    """Copy design 80 and take its omitted step using its round-trippable logged gradient."""
    state = json.loads((arm / 'checkpoint.json').read_text())
    if state.get('stopped'):
        raise RuntimeError('checkpoint records a stopped arm')
    if state['next_iteration'] != 81:
        raise RuntimeError('continuation requires next_iteration 81')
    if {k: v for k, v in state['config'].items() if k != 'device_kind'} != config:
        raise RuntimeError('checkpoint configuration differs')
    if [r['iteration'] for r in state['rows']] != list(range(81)):
        raise RuntimeError('continuation requires rows 0 through 80')
    row = state['rows'][-1]
    if state['params'] != [row['s'], row['u']]:
        raise RuntimeError('checkpoint parameters differ from design 80')
    gradient = np.array([row['dJ_ds'], row['dJ_du']], dtype=float)
    if not np.all(np.isfinite(gradient)):
        raise RuntimeError('nonfinite iteration 80 gradient')
    params, m, v, lr = continuation_step(np.array(state['params'], np.float32),
        np.array(state['m']), np.array(state['v']), gradient, 80, maxlr)
    state.update(params=params.tolist(), m=m.tolist(), v=v.tolist())
    return state


def write_rows(out, record, rows):
    """Preserve original CSV bytes and append only continuation rows in the same column order."""
    original = (out / 'original.csv').read_bytes()
    header = next(csv.reader(io.StringIO(original.decode())))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=header, lineterminator='\n')
    writer.writerows(rows[81:])
    temporary = out / 'arm.tmp'
    temporary.write_bytes(original + stream.getvalue().encode())
    os.replace(temporary, out / f'arm_{record}.csv')


def run(args):
    """Evaluate designs 81..120, saving each completed iteration before publishing its CSV."""
    import jax
    jax.config.update('jax_enable_x64', False)
    from r28_tp2_common import write
    from r28_tp2_scene import build
    from r28_tp2_solve import Solves
    from r28_tp2_measure import poles
    assert jax.__version__ == '0.10.2' and jax.default_backend() == 'gpu'
    frozen = json.loads((ROUND28 / 'frozen_r27.json').read_text())
    assert frozen['status'] == 'qualified'
    assert not json.loads((Path(_public_input('square-root')) / 'start/start_gate.json').read_text())['stop_required']
    scene = build()
    dt = scene[1]['dt_s']
    assert dt == frozen['dt_s']
    n = math.ceil(frozen['tau_q_s'] / dt) if args.record == 'A1' else frozen['steps']['B']
    config = dict(record=args.record, start=args.start, factor=args.factor, steps=n,
                  source=os.environ['RFX_SOURCE_SHA'], jax=jax.__version__,
                  script_sha256=hashlib.sha256(Path(n5_arm.__file__).read_bytes()).hexdigest())
    maxlr = args.factor * np.array([frozen['s_max'], frozen['u_max']])
    out = args.out
    device_kind = jax.devices()[0].device_kind
    metadata = dict(original_arm=str(args.arm.resolve()), job=os.environ.get('JOB_ID'),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    gradient_checkpoints='disabled for iterations 81 through 120',
                    first_step_gradient='iteration 80 row dJ_ds,dJ_du as float64; '
                    'Solves.run widens the float32 JAX gradient with np.asarray(g,float), '
                    'then n5_arm logs float(r[g][j]); JSON preserves those exact values',
                    last_iteration=120)
    state_path = out / 'checkpoint.json'
    if args.resume:
        if not metadata['job'] or json.loads((out / 'continuation.json').read_text()) != metadata:
            raise RuntimeError('continuation ownership or settings differ')
        state = resume_state(state_path, config, device_kind)
        if not 81 <= state['next_iteration'] <= 121:
            raise RuntimeError('continuation iteration out of range')
        if [r['iteration'] for r in state['rows']] != list(range(state['next_iteration'])):
            raise RuntimeError('continuation history differs')
    else:
        state = initial_state(args.arm, config, maxlr)
        original = (args.arm / f'arm_{args.record}.csv').read_bytes()
        csvrows = list(csv.DictReader(io.StringIO(original.decode())))
        if csvrows != [{k: str(v) for k, v in r.items()} for r in state['rows']]:
            raise RuntimeError('source CSV differs from checkpoint rows')
        out.mkdir(parents=True, exist_ok=False)
        (out / 'original.csv').write_bytes(original)
        atomic_json(out / 'continuation.json', metadata)
        state = copy.deepcopy(state)
        state.setdefault('devices', []).append(dict(iteration=81, device_kind=device_kind))
        save_state(state_path, state)
    if state.get('stopped'):
        raise RuntimeError('checkpoint records a stopped arm')
    write(out / 'scene.json', scene[1])
    write_rows(out, args.record, state['rows'])
    solver = Solves(scene, frozen['bins_float32_hz'], out)
    linewidth = 2 * frozen['alpha_q_per_s']
    completed = 0
    for iteration in range(state['next_iteration'], 121):
        params = np.array(state['params'], np.float32)
        m, v = np.array(state['m']), np.array(state['v'])
        r = solver.run(params, n)
        invalid = bool(np.any(np.abs(r['S21']) ** 2 <= 0) or not np.isfinite(r['J']))
        p, ident, md = poles(r['raw'], dt)
        previous = state['previous']
        dc = 0. if previous is None else abs(md['omega_c_per_s'] - previous['omega_c_per_s']) / linewidth
        dd = 0. if previous is None else abs(md['delta_per_s'] - previous['delta_per_s']) / linewidth
        lr, step, new = np.zeros(2), np.zeros(2), params
        if iteration < 120 and not invalid:
            new, m, v, lr = continuation_step(params, m, v, r['g'], iteration, maxlr)
            step = new.astype(float) - params
        row = dict(arm=args.record, iteration=iteration, s=float(params[0]), u=float(params[1]), **md,
                   delta_over_frozen_alpha=md['delta_per_s'] / frozen['alpha_q_per_s'], steps=n, T_s=n*dt,
                   centre_minus_fc_linewidths=(md['centre_hz']-frozen['fc_hz'])/(2*frozen['HWHM_q_hz']),
                   J=r['J'], J_term_c=float(r['terms'][0]), J_term_plus=float(r['terms'][1]),
                   J_term_minus=float(r['terms'][2]), power_c=float(abs(r['S21'][0])**2),
                   power_plus=float(abs(r['S21'][1])**2), power_minus=float(abs(r['S21'][2])**2),
                   dJ_ds=float(r['g'][0]), dJ_du=float(r['g'][1]), lr_s=float(lr[0]), lr_u=float(lr[1]),
                   step_s=float(step[0]), step_u=float(step[1]), incoming_centre_step_linewidths=dc,
                   incoming_delta_step_linewidths=dd, step_bound_exceeded=bool(dc>.15 or dd>.15),
                   invalid_objective=invalid, solve_s=r['solve_s'], device_kind=device_kind)
        state['rows'].append(row)
        write(out / f'identification_{iteration}.json', ident)
        stopped = invalid or (args.start != 'submitted' and row['step_bound_exceeded'])
        state.update(params=new.tolist(), m=m.tolist(), v=v.tolist(), previous=md,
                     next_iteration=iteration+1, schedule_position=iteration+1, stopped=stopped)
        save_state(state_path, state)
        write_rows(out, args.record, state['rows'])
        write(out / 'iterations.json', state['rows'])
        write(out / 'gradient_errors.json', state['gradients'])
        stats = jax.devices()[0].memory_stats()
        write(out / 'memory.json', dict(device_kind=jax.devices()[0].device_kind, stats=stats))
        print('N5_ITER', iteration, json.dumps(row), 'MEMORY', stats, flush=True)
        completed += 1
        if stopped or (args.evaluations and completed >= args.evaluations):
            break
    rows = state['rows']
    write(out / 'final_design.json', dict(s=rows[-1]['s'], u=rows[-1]['u'],
          mean_last_ten=mean_end(rows).tolist() if len(rows)>=10 else None,
          iterations=rows[-1]['iteration'], stop_flag=state['stopped'],
          flagged_steps=sum(x['step_bound_exceeded'] for x in rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', choices=['A1', 'B'], required=True)
    parser.add_argument('--start', choices=['submitted', 'over', 'under'], required=True)
    parser.add_argument('--factor', type=float, choices=[.2, .4, .8], required=True)
    parser.add_argument('--arm', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--evaluations', type=int)
    run(parser.parse_args())
