'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['a5-run-input-1'])

import argparse
import copy
import csv
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

import numpy as np
from a5_common import COMMON, HERE, adam_step, candidates, long_decision, match_pole, maxlr, n6, r_failure_kinds


@contextmanager
def checkpoint_during_run(path, state):
    """Save the pending-run snapshot every 900 s, then join before any mutation.

    A resumed job repeats the pending run. No unfinished run contributes steps.
    """
    snapshot = copy.deepcopy(state)
    done, errors = threading.Event(), []

    def heartbeat():
        """Renew a complete resumable snapshot, including during a long solve."""
        while not done.wait(900):
            try:
                n6.n5().save_state(path, snapshot)
            except Exception as exc:
                errors.append(exc)
                return

    thread = threading.Thread(target=heartbeat)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
    if errors:
        raise errors[0]


def initial_state(frozen, arm, config):
    """Start the same submitted t0,t1, with zero ell and three Adam moments."""
    if frozen.get('scene') == 'round23':
        return dict(config=config, arm=arm, params=[*frozen['initial_theta'], 0.],
            m=[0.] * 17, v=[0.] * 17, evaluation=0, evaluations=[], runs=[], total_steps=0,
            pending=None, task=None, step4_count=0, stopped=None, devices=[],
            timing=dict(seconds_per_step=None, compile_s=None,
                        identification_n=908200, identification_s=600.),
            operational_retries=[], tracked_pole=None, terminal=None)
    state = n6.initial_state(frozen, n6.PLUMB_STEPS, config)
    state.update(arm=arm, params=[*state['params'], 0.], m=[0.] * 3, v=[0.] * 3,
                 task=None, operational_retries=[], tracked_pole=None, terminal=None)
    return state


def save(out, state):
    """Publish one atomic count/state checkpoint and regenerate both log views."""
    n6.n5().save_state(out / 'checkpoint.json', state)
    n6.write_logs(out, state)


def request_task(state, frozen, worker, context):
    """Delegate every R schedule and fallback calculation to the N-6 worker."""
    arm, k, dt = state['arm'], state['evaluation'], frozen['dt_s']
    if arm == 'R':
        response = worker.call(dict(context(state), operation='plan'))
        return (n6.task(response['next_n'], 3, 'geometric check') if k == 0 else
                n6.task(math.ceil(response['length_s'] / dt), 4, 'previous run alpha'))
    if arm in ('F', 'plumb'):
        return n6.task(frozen.get('fixed_steps', n6.PLUMB_STEPS), arm, 'fixed length')
    alpha = frozen['alpha_q_per_s'] if arm == 'step0' or k == 0 else state['evaluations'][-1]['alpha_id']
    return n6.task(math.ceil(16 / alpha / dt), arm, 'long initial length')


def record_run(state, result, response, frozen, params, run_wall, device, bound):
    """Retain every gradient, full candidate set, final-pole f,Q and realized n dt."""
    check = response.get('check')
    poles = [] if check is None else check['candidate_poles']
    slowest = min(poles, key=lambda p: p['decay_per_s']) if poles else None
    alpha = None if check is None else check['alpha_id']

    def finite(value):
        """Represent unavailable scalars as strict JSON null."""
        return float(value) if math.isfinite(value) else None

    gradient = [finite(g) for g in result['g']]
    invalid = invalid_result(result, frozen)
    row = dict(evaluation=state['evaluation'], run=len(state['runs']), arm=state['arm'],
        **state['task'], T_s=state['task']['n'] * frozen['dt_s'], params=params.tolist(),
        ell=float(params[-1]), J=finite(result['J']), gradient=gradient, dJ_dell=gradient[-1],
        alpha_id=alpha, f_id=None if slowest is None else slowest['f_hz'],
        Q=None if slowest is None else math.pi * slowest['f_hz'] / slowest['decay_per_s'],
        candidate_poles=poles, check=check, witness_value=None if check is None else check['witness_value'],
        witness_pass=False if check is None else check['witness_pass'],
        memory_refusals=response.get('memory_refusals') or [], memory_bound_bytes=bound,
        invalid_objective=invalid, nonfinite_gradient=any(g is None for g in gradient),
        run_wall_s=run_wall, solve_s=result['solve_s'], identification_s=response['identification_s'],
        worker_wall_s=response.get('worker_wall_s', 0.), peak_rss_bytes=response['peak_rss_bytes'],
        device_kind=device, attempts=state['pending']['attempts'],
        terms=[finite(t) for t in result['terms']], powers=[finite(p) for p in np.abs(result['S21']) ** 2])
    if frozen.get('scene') == 'round23':
        row.update(eps_r=params[:16].tolist(), dJ_deps=gradient[:16],
                   held_edges=result['held_edges'],
                   identification_windows=response.get('identification_windows', []),
                   identification_device=response.get('device_kind'),
                   candidate_window=response.get('candidate_window'))
    else:
        row.update(s=float(params[0]), u=float(params[1]), dJ_ds=gradient[0], dJ_du=gradient[1])
    return row


def invalid_result(result, frozen):
    'Simulation input or numerical reduction.'
    if frozen.get('scene') == 'round23':
        from a5b_common import invalid_objective
        return invalid_objective(result)
    return not math.isfinite(result['J']) or bool(np.any(np.abs(result['S21']) ** 2 <= 0))


def finish_decision(state, row, response, frozen):
    """Reuse R's decisions, carrying the cap-triggering check's kind into fallback.

    L and step 0 retain their single corrective rerun.
    """
    arm = state['arm']
    if row['invalid_objective']:
        return None, 'invalid objective'
    if arm == 'R':
        next_task, outcome = n6.decide(state, response, frozen)
        if next_task is not None and next_task['phase'] == 'fallback':
            next_task['checking_failure_kinds'] = r_failure_kinds(dict(row,
                outcome='rule failure: geometric schedule reached cap'))
        return next_task, outcome
    if arm in ('F', 'plumb'):
        return None, 'fixed' if arm == 'F' else 'plumbing'
    rerun = any(r['evaluation'] == state['evaluation'] for r in state['runs'])
    duration, outcome = long_decision(row, rerun)
    return (n6.task(math.ceil(duration / frozen['dt_s']), arm, 'long alpha corrective rerun'), None) if duration else (None, outcome)


def execute(state, frozen, solver, worker, context, scene, out, deadline, limit, device):
    """Resume completed runs and repeat recorded failures once on restart.

    R compares consecutive evaluations' slowest candidates even after a mismatch;
    identity failures still stop L and step 0.
    """
    pending = state['pending']
    if pending:
        if any(pending['failures'].count(f) >= 2 for f in pending['failures']):
            state['stopped'] = 'same failure twice at one run: ' + pending['error']
            state['terminal'] = dict(evaluation=state['evaluation'], cause=state['stopped'])
    state['devices'].append(dict(evaluation=state['evaluation'], device_kind=device))
    save(out, state)
    estimates = dict(seconds_per_step=83 / 781511, compile_s=120., identification_n=786247, identification_s=600.)
    while state['evaluation'] <= limit and not state['stopped']:
        if state['task'] is None:
            state['task'] = request_task(state, frozen, worker, context)
        n = state['task']['n']
        projected = n6.projected_wall(state, n, (n, True) in solver.cache, estimates)
        if time.time() + 1.15 * projected + 600 > deadline:
            state['guard'] = dict(message='wall-time guard: requested run does not fit',
                evaluation=state['evaluation'], n=n, projected_s=projected,
                alpha_id=state['runs'][-1]['alpha_id'] if state['runs'] else None,
                remaining_s=deadline - time.time())
            save(out, state)
            return state
        state.pop('guard', None)
        previous = state['pending']
        if previous:
            state['operational_retries'].append(dict(evaluation=state['evaluation'],
                task=state['task'], cause='interruption' if previous['status'] == 'running' else previous['error']))
        state['pending'] = dict(status='running', attempts=previous['attempts'] + 1 if previous else 1,
                                failures=previous['failures'] if previous else [], task=state['task'])
        save(out, state)
        snapshot = copy.deepcopy(state)
        try:
            params = np.asarray(state['params'], np.float32)
            with checkpoint_during_run(out / 'checkpoint.json', state):
                started = time.monotonic()
                result = solver.run(params, n, gradient=True)
                run_wall = time.monotonic() - started
                invalid = invalid_result(result, frozen)
                response = (dict(check=None, identification_s=0., peak_rss_bytes=0) if invalid else
                    worker.call(dict(context(state), operation='evaluate', n=n, phase=state['task']['phase']),
                                n6.channels_from_raw(result['raw'], scene)))
            row = record_run(state, result, response, frozen, params, run_wall, device, worker.bound)
            if state['arm'] == 'plumb':
                _, _, s21_record = n6.scene_modules()
                actual = s21_record(result['raw'], scene, frozen['bins_float32_hz'])
                row['s21_relative_difference'] = (np.abs(actual - result['S21']) / np.abs(result['S21'])).tolist()
            next_task, outcome = finish_decision(state, row, response, frozen)
            row['accepted'] = outcome in ('accepted', 'stopped at step 3', 'stopped at step 4', 'fixed', 'plumbing')
            row['outcome'] = outcome
            row['run_kind'] = ('check' if state['arm'] == 'R' and state['task']['phase'] == 3 else
                               'corrective rerun' if state['arm'] == 'R' and
                               state['task']['cause'] not in ('previous run alpha', 'step 3 target', 'geometric cap fallback') else
                               'corrective rerun' if state['task']['cause'] == 'long alpha corrective rerun' else 'initial')
            state['runs'].append(row)
            if state['arm'] != 'plumb':
                state['total_steps'] += n
            state['timing'].update(seconds_per_step=result['solve_s'] / n,
                identification_n=n, identification_s=response.get('worker_wall_s', response['identification_s']))
            if solver.compiles:
                state['timing']['compile_s'] = max(c['compile_s'] for c in solver.compiles)
            if state['evaluation'] == 0 and state['task']['phase'] == 4:
                state['step4_count'] += 1
            state['task'] = next_task
            if outcome is not None:
                final = dict(row, total_steps=state['total_steps'])
                state['evaluations'].append(final)
                if state['arm'] in ('L', 'step0') and outcome != 'accepted':
                    state['stopped'] = outcome
                if row['invalid_objective'] or row['nonfinite_gradient']:
                    state['stopped'] = 'invalid objective' if row['invalid_objective'] else 'non-finite gradient'
                if state['arm'] in ('R', 'L', 'step0'):
                    pole, error = match_pole(state['tracked_pole'], candidates(row))
                    final['pole_identity'] = error or 'matched'
                    if error and state['arm'] != 'R':
                        state['stopped'] = 'pole identity: ' + error
                    if state['arm'] == 'R':
                        state['tracked_pole'] = min(candidates(row),
                            key=lambda p: p['decay_per_s'], default=None)
                    elif pole is not None:
                        state['tracked_pole'] = pole
                if not state['stopped']:
                    if state['arm'] == 'step0' and state['evaluation'] == 0:
                        state['params'][-1] = float(np.float32(math.log(.5))) if frozen.get('scene') == 'round23' else math.log(.5)
                    elif state['arm'] != 'step0' and state['evaluation'] < 80:
                        gradient = np.asarray(result['g'], float)
                        if state['arm'] == 'plumb':
                            gradient[2] = 0.
                        if frozen.get('scene') == 'round23':
                            from a5b_common import adam_step as ascent
                            new, m, v, lr = ascent(params, state['m'], state['v'], gradient, state['evaluation'])
                        else:
                            new, m, v, lr = adam_step(params, state['m'], state['v'], gradient,
                                                         state['evaluation'], maxlr(frozen))
                        state.update(params=new.tolist(), m=m.tolist(), v=v.tolist())
                        final.update(next_params=new.tolist(), lr=lr.tolist())
                if state['stopped']:
                    state['terminal'] = dict(evaluation=state['evaluation'], cause=state['stopped'])
                state['evaluation'] += 1
            state['pending'] = None
        except Exception as exc:
            state.clear()
            state.update(snapshot)
            failure = n6.failure_detail(exc)
            state['pending']['failures'].append(failure)
            state['pending'].update(status='failed', error=f"{failure['kind']}: {failure['message']}")
            if state['pending']['failures'].count(failure) >= 2:
                state['stopped'] = 'same failure twice at one run: ' + state['pending']['error']
                state['terminal'] = dict(evaluation=state['evaluation'], cause=state['stopped'])
            save(out, state)
            raise
        save(out, state)
        print('A5_RUN', json.dumps(row, allow_nan=False), flush=True)
    return state


def main():
    """Require plumbing and step 0 before arms; retain N-6's split evaluation 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=['round28', 'round23'], default='round28')
    parser.add_argument('--mode', choices=['plumb', 'step0', 'R0', 'R', 'L', 'F', 'smoke'], required=True)
    parser.add_argument('--root', type=Path, default=Path(_public_input('a5-run-input-1')))
    parser.add_argument('--worker-python', required=True)
    parser.add_argument('--worker-pythonpath', required=True)
    parser.add_argument('--memory-gib', type=int, required=True)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--record-host-oom', metavar='EXACT_MESSAGE')
    args = parser.parse_args()
    if args.scene == 'round23':
        from a5b_run import main as run_single_pole
        run_single_pole(args)
        return
    if args.mode == 'smoke':
        parser.error('smoke is the round23 GPU whole-box receipt')
    import jax
    from a5_solve import Solves
    from a5_read import step0_read
    jax.config.update('jax_enable_x64', False)
    if jax.__version__ != '0.10.2' or jax.default_backend() != 'gpu' or os.environ.get('RFX_SOURCE_SHA') != n6.DRIVER_RFX:
        raise RuntimeError('N-5 GPU revision and JAX 0.10.2 required')
    arm = 'R' if args.mode == 'R0' else args.mode
    if arm != 'plumb':
        comparison = json.loads((args.root / 'plumb/comparison.json').read_text())
        if not comparison['passed']:
            raise RuntimeError('plumbing miss: no automatic continuation')
    if arm not in ('plumb', 'step0'):
        step = step0_read(json.loads((args.root / 'step0/checkpoint.json').read_text()))
        if not step['passed']:
            raise RuntimeError('step 0 precondition failed: ' + json.dumps(step))
    out = args.root / arm
    out.mkdir(parents=True, exist_ok=True)
    frozen_path = COMMON / 'two_pole_square/frozen_r27.json'
    frozen = json.loads(frozen_path.read_text())
    if frozen['status'] != 'qualified':
        raise RuntimeError('frozen start is not qualified')
    build, _, _ = n6.scene_modules()
    scene = build()
    if scene[1]['dt_s'] != frozen['dt_s']:
        raise RuntimeError('scene clock differs from frozen start')
    end = n6.source_end(scene)
    n6.n5().atomic_json(out / 'scene.json', scene[1])
    sources = [*HERE.glob('a5_*.py'), Path(n6.__file__), Path(n6.n5().__file__),
               COMMON / 'n6_stop_rule/n6_partb_worker.py', COMMON / 'n6_stop_rule/n6_rule.py',
               *sorted((COMMON / 'two_pole_square').glob('r28_tp2_*.py')), frozen_path]
    config = dict(arm=arm, driver_rfx=n6.DRIVER_RFX, worker_rfx='b56d5abaa74c4f97631d8c51a87033ee6aa3ad94',
                  scripts={str(p.relative_to(COMMON)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  source_end_s=end)
    path = out / 'checkpoint.json'
    state = n6.n5().load_state(path) if path.exists() else initial_state(frozen, arm, config)
    if state['config'] != config:
        raise RuntimeError('checkpoint configuration differs')
    if args.record_host_oom:
        if not state['pending']:
            raise RuntimeError('host OOM requires the interrupted pending run')
        failure = dict(kind='host OOM', message=args.record_host_oom)
        state['pending']['failures'].append(failure)
        state['pending'].update(status='failed', error='host OOM: ' + args.record_host_oom)
        save(out, state)
    if args.mode == 'R' and state['evaluation'] == 0:
        raise RuntimeError('finish R0 and read its measured memory/time before continuing R')
    worker = n6.Worker(args.worker_python, args.worker_pythonpath, out / 'worker', args.memory_gib)

    def context(state):
        """Disable native evaluation-0 scheduling for every non-R identification."""
        request = n6.request_context(frozen, end, state)
        if arm != 'R':
            request.update(evaluation=1, prior_checks=[])
        return request

    solver = Solves(scene, frozen['bins_float32_hz'], out, hold_ell=arm == 'plumb')
    limit = 1 if arm in ('plumb', 'step0') else 0 if args.mode == 'R0' else 80
    execute(state, frozen, solver, worker, context, scene, out,
            n6.deadline_from_env(args.deadline, float(os.environ.get('A5_JOB_STARTED', time.time()))),
            limit, jax.devices()[0].device_kind)
    if arm == 'plumb' and len(state['evaluations']) == 2:
        with (COMMON / 'two_pole_square/iterations_B.csv').open() as stream:
            references = list(csv.DictReader(stream))[:2]
        n6.n5().atomic_json(out / 'comparison.json', n6.plumbing_comparison(
            state['evaluations'], references, jax.devices()[0].device_kind))
    if arm == 'step0':
        n6.n5().atomic_json(out / 'step0.json', step0_read(state))
    if state['stopped']:
        raise RuntimeError(state['stopped'])


if __name__ == '__main__':
    main()
