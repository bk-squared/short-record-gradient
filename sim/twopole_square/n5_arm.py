"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROUND28 = HERE.parent / 'two_pole_square'
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['square-root'])


def atomic_json(path, value):
    """Replace a complete JSON checkpoint atomically on the destination filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def mark(name, timestamp):
    """Publish scheduler's checkpoint or resume timestamp when the job supplies a mark."""
    if name in os.environ:
        path = Path(os.environ[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(str(path) + '.tmp')
        temporary.write_text(str(timestamp))
        os.replace(temporary, path)


def save_state(path, state):
    """Persist parameters, moments, next iteration, previous poles and full history."""
    state['saved_at'] = int(time.time())
    atomic_json(path, state)
    mark('CHECKPOINT_MARK', state['saved_at'])


def load_state(path):
    """Restore the exact serialized floating-point values without recomputing a step."""
    state = json.loads(Path(path).read_text())
    mark('RESUME_MARK', state['saved_at'])
    return state


def mean_end(rows):
    """Mean the final ten logged designs, including the terminal evaluation."""
    if len(rows) < 10:
        raise ValueError('ten designs are required')
    return np.mean([[float(r['s']), float(r['u'])] for r in rows[-10:]], axis=0)


def resume_state(path, config, device_kind):
    """Require identical computation settings and append the device at this resume."""
    state = load_state(path)
    old_config = {k: v for k, v in state['config'].items() if k != 'device_kind'}
    if old_config != config:
        raise RuntimeError('checkpoint configuration differs')
    devices = state.setdefault('devices', [])
    if not devices and 'device_kind' in state['config']:
        devices.append(dict(iteration=0, device_kind=state['config']['device_kind']))
    state['config'] = config
    devices.append(dict(iteration=state['next_iteration'], device_kind=device_kind))
    return state


def compare_checkpoints(resumed, uninterrupted):
    """Assert the resume smoke criterion and return vector-relative maxima."""
    def exact(a, b, label):
        """Compare canonical JSON including the exact serialized float values."""
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), label

    def relative(a, b, label):
        """Bound every component by one millionth of the reference vector peak."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        assert a.shape == b.shape and a.size > 0, label
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), label
        difference = float(np.max(np.abs(a - b)))
        scale = float(np.max(np.abs(b)))
        assert difference <= 1e-6 * scale, label
        return difference / scale if scale else 0.

    exact({k: v for k, v in resumed['config'].items() if k != 'device_kind'},
          {k: v for k, v in uninterrupted['config'].items() if k != 'device_kind'}, 'config')
    for key in ['params', 'next_iteration', 'schedule_position', 'previous', 'rng_state']:
        exact(resumed[key], uninterrupted[key], key)
    maxima = {key: relative(resumed[key], uninterrupted[key], key) for key in ['m', 'v']}
    assert len(resumed['rows']) == len(uninterrupted['rows']) == 3, 'rows'
    maxima['gradient'] = 0.
    excluded = {'solve_s', 'dJ_ds', 'dJ_du', 'device_kind'}
    for x, y in zip(resumed['rows'], uninterrupted['rows']):
        exact({k: v for k, v in x.items() if k not in excluded},
              {k: v for k, v in y.items() if k not in excluded}, 'row')
        maxima['gradient'] = max(maxima['gradient'], relative(
            [x['dJ_ds'], x['dJ_du']], [y['dJ_ds'], y['dJ_du']], 'gradient'))
    return maxima


def adam_step(params, m, v, gradient, iteration, maxlr):
    """Apply the unchanged round-28 cosine Adam update and block-value bounds."""
    lr = maxlr * (.1 + .9 * .5 * (1 + math.cos(math.pi * iteration / 79)))
    m = .9 * m + .1 * gradient
    v = .999 * v + .001 * gradient ** 2
    trial = params.astype(float) - lr * (m / (1 - .9 ** (iteration + 1))) / (
        np.sqrt(v / (1 - .999 ** (iteration + 1))) + 1e-8)
    blocks = np.clip([trial[0] + trial[1], trial[0] - trial[1]], 1., 10.)
    new = np.array([(blocks[0] + blocks[1]) / 2, (blocks[0] - blocks[1]) / 2], np.float32)
    return new, m, v, lr


def start_params(frozen, start):
    """Use the frozen linear maps relative to the submitted start and calibration."""
    split, centre_change = {'submitted': (1., 0.), 'over': (2.5, 0.), 'under': (.5, 4.)}[start]
    return np.array([
        frozen['s0'] + centre_change * frozen['alpha_q_per_s'] / frozen['domega_c_ds_per_s'],
        frozen['u0'] + (split * frozen['alpha_q_per_s'] - frozen['delta0_measured_per_s']) /
        frozen['ddelta_du_per_s']], np.float32)


def gradient_checkpoint(solver, params, n, md, frozen, dt, out, iteration, arm, short_gradient):
    """Keep round-28's five A-arm reverse and spectral gradient diagnostics unchanged."""
    from r28_tp2_common import clean, write
    from r28_tp2_measure import poles
    shortspec = solver.spectral(params, n)
    nl = math.ceil(16.5 * max(md['max_tau_s'], frozen['tau_q_s']) / dt)
    for attempt in range(2):
        long = solver.run(params, nl)
        lp, li, lmd = poles(long['raw'], dt)
        if nl * dt >= 16 * lmd['max_tau_s']:
            break
        nl = math.ceil(16.5 * lmd['max_tau_s'] / dt)
    else:
        raise RuntimeError('same failure twice: checkpoint gradient reference below16tau')
    longspec = solver.spectral(params, nl)
    def relative(diff, ref):
        return float(abs(diff) / abs(ref)) if abs(ref) > 0 else None
    record = dict(arm=arm, iteration=iteration, s=float(params[0]), u=float(params[1]),
                  short_steps=n, long_steps=nl, reference_over_max_tau=nl * dt / lmd['max_tau_s'],
                  short_g=short_gradient, long_g=long['g'], short_dS=shortspec['dS'],
                  long_dS=longspec['dS'], short_spectral_s=shortspec['solve_s'],
                  long_reverse_s=long['solve_s'], long_spectral_s=longspec['solve_s'])
    record.update(dJ_ds_relative_error=relative(record['short_g'][0] - long['g'][0], long['g'][0]),
                  dJ_du_relative_error=relative(record['short_g'][1] - long['g'][1], long['g'][1]),
                  per_bin_parameter_relative_error=[[relative(shortspec['dS'][i,j] - longspec['dS'][i,j],
                  longspec['dS'][i,j]) for j in range(2)] for i in range(3)])
    np.savez(out / f'gradient_checkpoint_{iteration}.npz', raw=long['raw'], params=params, dt=dt,
             short_dS=shortspec['dS'], long_dS=longspec['dS'], short_g=record['short_g'], long_g=long['g'])
    write(out / f'gradient_record_{iteration}.json', record)
    return clean(record)


def run(args):
    """Evaluate iterations 0..80, saving the next exact optimizer state after each."""
    import jax
    jax.config.update('jax_enable_x64', False)
    from r28_tp2_common import csvwrite, write
    from r28_tp2_scene import build
    from r28_tp2_solve import Solves
    from r28_tp2_measure import poles
    assert jax.__version__ == '0.10.2' and jax.default_backend() == 'gpu'
    frozen = json.loads((ROUND28 / 'frozen_r27.json').read_text())
    assert frozen['status'] == 'qualified'
    assert not json.loads((Path(_public_input('square-root')) / 'start/start_gate.json').read_text())['stop_required']
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    scene = build()
    dt = scene[1]['dt_s']
    assert dt == frozen['dt_s']
    write(out / 'scene.json', scene[1])
    n = math.ceil(frozen['tau_q_s'] / dt) if args.record == 'A1' else frozen['steps']['B']
    solver = Solves(scene, frozen['bins_float32_hz'], out)
    config = dict(record=args.record, start=args.start, factor=args.factor, steps=n,
                  source=os.environ['RFX_SOURCE_SHA'], jax=jax.__version__,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    device_kind = jax.devices()[0].device_kind
    state_path = out / 'checkpoint.json'
    if state_path.exists():
        state = resume_state(state_path, config, device_kind)
    else:
        state = dict(config=config, params=start_params(frozen, args.start).tolist(), m=[0., 0.],
                     v=[0., 0.], next_iteration=0, previous=None, rows=[], gradients=[],
                     rng_state=None, rng_policy='deterministic, no random draws', schedule_position=0,
                     devices=[dict(iteration=0, device_kind=device_kind)])
    if state.get('stopped'):
        raise RuntimeError('checkpoint records a stopped arm')
    maxlr = args.factor * np.array([frozen['s_max'], frozen['u_max']])
    linewidth = 2 * frozen['alpha_q_per_s']
    completed = 0
    for iteration in range(state['next_iteration'], 81):
        params = np.array(state['params'], np.float32)
        m, v = np.array(state['m']), np.array(state['v'])
        r = solver.run(params, n)
        invalid = bool(np.any(np.abs(r['S21']) ** 2 <= 0) or not np.isfinite(r['J']))
        p, ident, md = poles(r['raw'], dt)
        previous = state['previous']
        dc = 0. if previous is None else abs(md['omega_c_per_s'] - previous['omega_c_per_s']) / linewidth
        dd = 0. if previous is None else abs(md['delta_per_s'] - previous['delta_per_s']) / linewidth
        lr, step, new = np.zeros(2), np.zeros(2), params
        if iteration < 80 and not invalid:
            new, m, v, lr = adam_step(params, m, v, r['g'], iteration, maxlr)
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
        if not stopped and args.record == 'A1' and iteration in [0, 20, 40, 60, 80]:
            state['gradients'].append(gradient_checkpoint(solver, params, n, md, frozen, dt, out, iteration, args.record, r['g']))
        state.update(params=new.tolist(), m=m.tolist(), v=v.tolist(), previous=md,
                     next_iteration=iteration+1, schedule_position=iteration+1, stopped=stopped)
        save_state(state_path, state)
        csvwrite(out / ('arm_' + args.record + '.csv'), state['rows'])
        write(out / 'iterations.json', state['rows'])
        write(out / 'gradient_errors.json', state['gradients'])
        stats = jax.devices()[0].memory_stats()
        write(out / 'memory.json', dict(device_kind=jax.devices()[0].device_kind, stats=stats))
        print('N5_ITER', iteration, json.dumps(row), 'MEMORY', stats, flush=True)
        completed += 1
        if args.kill_after and completed == args.kill_after:
            os.kill(os.getpid(), signal.SIGKILL)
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
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--evaluations', type=int)
    parser.add_argument('--kill-after', type=int)
    run(parser.parse_args())
