'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n6-partb-input-1'])

import argparse
import csv
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np


HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
FLOOR = 6.64
DRIVER_RFX = '4c7bbf2fb07ca139ed470b1353164e48cfa6386d'
H_CONVENTION = 'exp(+j*pi*f_original*dt)'
PLUMB_STEPS = 781511


def n5():
    """Load only optimizer/checkpoint helpers, without importing ringdown on GPU."""
    import sys
    sys.path.insert(0, str(COMMON / 'twopole_square'))
    import n5_arm
    return n5_arm


def scene_modules():
    'Numerical simulation or post-processing.'
    import sys
    sys.path.insert(0, str(_public_sim / 'cavity_rfx'))
    sys.path.insert(0, str(COMMON / 'two_pole_square'))
    import r28_tp2_common
    import r28_tp2_scene
    import r28_tp2_solve
    return r28_tp2_scene.build, r28_tp2_solve.Solves, r28_tp2_solve.s21_record


def channels_from_raw(raw, scene):
    """Build float64 V,I using s21_record's grid and port-block definitions."""
    grid = scene[0]._build_nonuniform_grid()
    vi = []
    for start, stop, names in scene[4]:
        x = np.asarray(raw[:, start:stop], dtype=np.float64)
        nc = len(names) - 4
        v = -np.sum(x[:, :nc], axis=1) * float(grid.dz[0])
        i = ((x[:, nc] - x[:, nc + 1]) * float(grid.dy_arr[0])
             - (x[:, nc + 2] - x[:, nc + 3]) * float(grid.dx_arr[0]))
        vi.extend((v, i))
    return np.column_stack((*vi, np.asarray(raw[:, -3:], dtype=np.float64)))


def source_end(scene):
    """Read the excited port's built waveform rather than making another pulse."""
    pulses = [p.waveform for p in scene[0]._ports if p.excite]
    if not pulses:
        raise ValueError('no excited port waveform')
    return max(float(p.t0 + p.cutoff * p.tau) for p in pulses)


def plumbing_comparison(rows, references, device):
    """Record the stated scalar/vector tolerances."""
    details = []
    for k, (row, reference) in enumerate(zip(rows, references, strict=True)):
        for keys in (('J',), ('dJ_ds', 'dJ_du'), ('s',), ('u',)):
            actual = np.asarray([float(row[key]) for key in keys])
            expected = np.asarray([float(reference[key]) for key in keys])
            scale = float(np.max(np.abs(expected)))
            delta = float(np.max(np.abs(actual - expected)))
            exact = k == 0 and keys in (('s',), ('u',))
            ok = (bool(np.array_equal(actual.astype(np.float32), expected.astype(np.float32)))
                  if exact else bool(np.all(np.isfinite(actual)) and delta <= 1e-6 * scale))
            details.append(dict(evaluation=k, fields=list(keys), equal_as_float32=exact,
                                relative=delta / scale if scale else (0. if delta == 0 else None), passed=ok))
    return dict(passed=len(rows) == len(references) == 2 and all(x['passed'] for x in details),
                device_kind=device, reference_device='NVIDIA RTX A6000, reference GPU', details=details)


def task(n, phase, cause):
    """Describe a requested run independently of any job or attempt number."""
    return dict(n=int(n), phase=phase, cause=cause)


def initial_state(frozen, first_n, config):
    'Numerical simulation or post-processing.'
    return dict(config=config, params=n5().start_params(frozen, 'submitted').tolist(),
                m=[0., 0.], v=[0., 0.], evaluation=0, evaluations=[], runs=[], total_steps=0,
                pending=None, task=task(first_n, 3, 'geometric check'), step4_count=0,
                stopped=None, devices=[], timing=dict(seconds_per_step=None, compile_s=None,
                                                     identification_n=786247, identification_s=600.))


def request_context(frozen, end, state):
    """Pass native scheduling checks and chronological per-run alpha history."""
    history = state['runs']
    frequencies = frozen['bins_float32_hz']
    return dict(dt=frozen['dt_s'], start_alpha=frozen['alpha_q_per_s'], source_end=end,
                evaluation=state['evaluation'],
                frequencies=frequencies, mixer_hz=(min(frequencies) + max(frequencies)) / 2 - .2e9,
                h_convention=H_CONVENTION,
                prior_checks=[r['check'] for r in history if r['evaluation'] == 0 and r['check'] is not None],
                previous_alpha_id=history[-1]['alpha_id'] if history else None,
                recent_alpha_ids=[r['alpha_id'] for r in history[:-1]])


class Worker:
    """Call the pinned CPU environment with a private PYTHONPATH and platform."""

    def __init__(self, python, pythonpath, out, memory_gib):
        self.python, self.pythonpath, self.out = python, pythonpath, out
        self.bound = (memory_gib - 8) * 2**30
        if self.bound <= 0:
            raise ValueError('host request must exceed 8 GiB')

    def call(self, request, series=None):
        """Wait for one CPU process; non-rule failures propagate to run retry state."""
        self.out.mkdir(parents=True, exist_ok=True)
        request = dict(request, memory_bound_bytes=self.bound)
        if series is not None:
            path = self.out / 'channels.npy'
            np.save(path, series, allow_pickle=False)
            request['channels_file'] = str(path.resolve())
        inp, output = self.out / 'request.json', self.out / 'response.json'
        n5().atomic_json(inp, request)
        output.unlink(missing_ok=True)
        env = dict(os.environ, PYTHONPATH=self.pythonpath, JAX_PLATFORMS='cpu',
                   JAX_ENABLE_X64='true', XLA_PYTHON_CLIENT_PREALLOCATE='false')
        started = time.monotonic()
        with (self.out / 'worker.stderr').open('w') as errors:
            result = subprocess.run([self.python, str(HERE / 'n6_partb_worker.py'),
                '--request', str(inp), '--response', str(output)], env=env, stderr=errors)
        if result.returncode:
            error = (self.out / 'worker.stderr').read_text()[-4000:]
            if 'out of memory' in error.lower() or 'MemoryError' in error:
                raise MemoryError('host OOM: ' + error)
            raise RuntimeError(f'CPU worker exit {result.returncode}: ' + error)
        response = json.loads(output.read_text())
        response['worker_wall_s'] = time.monotonic() - started
        response['memory_bound_bytes'] = self.bound
        return response


def decide(state, response, frozen):
    """Return the next run or evaluation outcome with each rerun cause named."""
    current = state['task']
    check = response['check']
    alpha, n, dt = check['alpha_id'], current['n'], frozen['dt_s']
    stages = {refusal['stage'] for refusal in response.get('memory_refusals') or []}
    if 'main' in stages:
        return None, 'identification memory'
    if state['evaluation'] > 0:
        accepted = check['witness_pass'] and alpha is not None and alpha * n * dt >= FLOOR
        if accepted:
            return None, 'accepted'
        if len([r for r in state['runs'] if r['evaluation'] == state['evaluation']]) >= 3:
            return None, 'rule failure: fourth run not accepted'
        if check['witness_pass'] and alpha is not None:
            return task(math.ceil(1.05 * FLOOR / alpha / dt), 4, 'alpha below floor'), None
        cause = ('W2 refused' if 'W2 cannot be formed:' in check['note'] or 'W2' in stages else
                 'no candidate pole' if alpha is None else 'witness failed')
        return task(math.ceil(1.25 * (n * dt) / dt), 4, cause), None
    cap = math.ceil(16 / frozen['alpha_q_per_s'] / dt)
    if current['phase'] == 'fallback':
        return None, 'rule failure: geometric schedule reached cap'
    if current['phase'] == 3:
        if response['consecutive'] < 2:
            next_n = response['next_n']
            if next_n > cap:
                return task(math.ceil(FLOOR / frozen['alpha_q_per_s'] / dt), 'fallback',
                            'geometric cap fallback'), None
            return task(next_n, 3, 'geometric check'), None
        target = math.ceil(FLOOR / alpha / dt)
        if target <= n:
            return None, 'stopped at step 3'
        origin = 'step 3'
    else:
        if check['witness_pass'] and alpha is not None and alpha * n * dt >= FLOOR:
            return None, 'stopped at step 4'
        if state['step4_count'] >= 3:
            return None, 'rule failure: four step-4 identifications'
        target = math.ceil(FLOOR / alpha / dt) if check['witness_pass'] and alpha is not None else math.ceil(1.25 * (n * dt) / dt)
        origin = 'step 4'
    if target > cap:
        return None, f'rule failure: {origin} T_stop above cap'
    return task(target, 4, f'{origin} target'), None


def projected_wall(state, n, cached, estimates):
    """Use measured card timings when available and explicit bootstrap estimates."""
    timing = state['timing']
    rate = timing['seconds_per_step'] if timing['seconds_per_step'] is not None else estimates['seconds_per_step']
    compile_s = timing['compile_s'] if timing['compile_s'] is not None else estimates['compile_s']
    measured_n = timing['identification_n'] if 'identification_n' in timing else estimates['identification_n']
    measured_s = timing['identification_s'] if 'identification_s' in timing else estimates['identification_s']
    return rate * n + (0. if cached else compile_s) + measured_s * (n / measured_n) ** 2


def failure_detail(exc):
    """Retain the exact message and a stable failure kind for restart matching."""
    message = str(exc)
    lower = message.lower()
    kind = ('GPU OOM' if 'out of memory' in lower and any(x in lower for x in ('gpu', 'cuda', 'resource_exhausted'))
            else 'host OOM' if isinstance(exc, MemoryError) else type(exc).__name__)
    return dict(kind=kind, message=message)


def deadline_from_env(deadline, started):
    """Read explicit Unix deadline or RUN_TIMEOUT's duration in seconds/h/m/s."""
    if deadline is not None:
        return deadline
    value = os.environ.get('RUN_TIMEOUT')
    if value is None:
        raise ValueError('RUN_TIMEOUT or --deadline required')
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([hms]?)', value)
    if not match:
        raise ValueError('RUN_TIMEOUT must be seconds or a duration with h/m/s suffix')
    return started + float(match[1]) * {'h': 3600, 'm': 60, 's': 1, '': 1}[match[2]]


def write_logs(out, state):
    """Regenerate both logs from the atomic checkpoint after a save or restart."""
    for name, rows in (('runs', state['runs']), ('evaluations', state['evaluations'])):
        n5().atomic_json(out / (name + '.json'), rows)
        if rows:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            with (out / (name + '.csv')).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                                 for k, v in row.items()} for row in rows)


def execute(state, frozen, solver, identify, plan, out, mode, deadline, *, clock=time.time,
            series_builder=lambda r: r['channels'], device='synthetic', estimates=None,
            s21_difference=None, memory_bound_bytes=88 * 2**30):
    """Run or resume; count only a fully finished run and repeat only pending work."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'checkpoint.json'
    estimates = estimates or dict(seconds_per_step=83 / 781511, compile_s=120.,
                                  identification_n=786247, identification_s=600.)
    def save():
        """Keep counting, completion, optimizer and next request in the same save."""
        n5().save_state(path, state)
        write_logs(out, state)
    pending = state['pending']
    if pending and pending['status'] == 'running':
        pending.update(status='interrupted')
    if pending and any(pending.get('failures', []).count(f) >= 2 for f in pending.get('failures', [])):
        state['stopped'] = 'same failure twice at one run: ' + pending['error']
        save()
        return state
    state['devices'].append(dict(evaluation=state['evaluation'], device_kind=device))
    write_logs(out, state)
    limit = 1 if mode == 'plumb' else 0 if mode == 'eval0' else 80
    while state['evaluation'] <= limit and not state['stopped']:
        if state['task'] is None:
            request = plan(state)
            state['task'] = task(math.ceil(request['length_s'] / frozen['dt_s']), 4, 'previous run alpha')
        current = state['task']
        n = current['n']
        cache = getattr(solver, 'cache', {})
        projected = projected_wall(state, n, (n, True) in cache, estimates)
        if clock() + projected * 1.15 + 600 > deadline:
            state['guard'] = dict(message='wall-time guard: requested run does not fit',
                                  evaluation=state['evaluation'], n=n, projected_s=projected,
                                  remaining_s=deadline - clock(), alpha_id=state['runs'][-1]['alpha_id'] if state['runs'] else None)
            save()
            print('N6_WALL_TIME_GUARD', json.dumps(state['guard']), flush=True)
            return state
        state.pop('guard', None)
        attempts = state['pending']['attempts'] + 1 if state['pending'] else 1
        failures = state['pending'].get('failures', []) if state['pending'] else []
        state['pending'] = dict(status='running', attempts=attempts, task=current, failures=failures)
        save()
        snapshot = copy.deepcopy(state)
        try:
            before = time.monotonic()
            params = np.array(state['params'], np.float32)
            result = solver.run(params, n, gradient=True)
            run_wall = time.monotonic() - before
            invalid = bool(np.any(np.abs(result['S21']) ** 2 <= 0) or not np.isfinite(result['J']))
            response = (dict(check=None, memory_refusal=None, identification_s=0., peak_rss_bytes=0)
                        if invalid else identify(state, result, series_builder(result)))
            gradient = np.asarray(result['g'], dtype=float)
            check = response['check']
            record = dict(evaluation=state['evaluation'], run=len(state['runs']), n=n,
                phase=current['phase'], cause=current['cause'], alpha_id=None if check is None else check['alpha_id'],
                witness_value=None if check is None else check['witness_value'], check=check,
                memory_refusal=response.get('memory_refusal'), memory_refusals=response.get('memory_refusals') or [],
                run_wall_s=run_wall,
                memory_bound_bytes=memory_bound_bytes,
                solve_s=result['solve_s'], identification_s=response['identification_s'],
                worker_wall_s=response.get('worker_wall_s', 0.), peak_rss_bytes=response['peak_rss_bytes'],
                s=float(params[0]), u=float(params[1]), J=result['J'] if math.isfinite(result['J']) else None,
                dJ_ds=float(gradient[0]) if math.isfinite(gradient[0]) else None,
                dJ_du=float(gradient[1]) if math.isfinite(gradient[1]) else None,
                terms=np.asarray(result['terms']).tolist() if not invalid else None,
                powers=(np.abs(result['S21']) ** 2).tolist() if not invalid else None,
                invalid_objective=invalid, device_kind=device, attempts=attempts)
            if mode == 'plumb' and s21_difference:
                record['s21_relative_difference'] = s21_difference(result)
            next_task, outcome = ((None, 'invalid objective') if invalid else
                                  (None, 'plumbing') if mode == 'plumb' else decide(state, response, frozen))
            state['runs'].append(record)
            if mode != 'plumb':
                state['total_steps'] += n
            state['timing']['seconds_per_step'] = result['solve_s'] / n
            compiles = getattr(solver, 'compiles', [])
            if compiles:
                state['timing']['compile_s'] = max(c['compile_s'] for c in compiles)
            if mode != 'plumb' and not invalid:
                state['timing'].update(identification_s=response.get('worker_wall_s', response['identification_s']),
                                       identification_n=n)
            if current['phase'] == 4 and state['evaluation'] == 0:
                state['step4_count'] += 1
            state['task'] = next_task
            if outcome:
                row = dict(record, outcome=outcome, total_steps=state['total_steps'])
                state['evaluations'].append(row)
                if invalid:
                    state['stopped'] = 'invalid objective'
                elif state['evaluation'] < 80:
                    new, m, v, lr = n5().adam_step(params, np.array(state['m']), np.array(state['v']),
                        gradient, state['evaluation'], .4 * np.array([frozen['s_max'], frozen['u_max']]))
                    state.update(params=new.tolist(), m=m.tolist(), v=v.tolist())
                    row.update(lr=np.asarray(lr).tolist(), next_params=new.tolist())
                state['evaluation'] += 1
                if mode == 'plumb':
                    state['task'] = task(PLUMB_STEPS, 'plumb', 'plumbing fixed length')
            state['pending'] = None
        except Exception as exc:
            state.clear()
            state.update(snapshot)
            failure = failure_detail(exc)
            state['pending']['failures'].append(failure)
            state['pending'].update(status='failed', kind=failure['kind'], message=failure['message'],
                                    error=f"{failure['kind']}: {failure['message']}")
            if state['pending']['failures'].count(failure) >= 2:
                state['stopped'] = 'same failure twice at one run: ' + state['pending']['error']
            save()
            raise
        save()
        print('N6_RUN', json.dumps(record, allow_nan=False), flush=True)
    return state


def smoke(args, build, frozen, worker):
    'Numerical simulation or post-processing.'
    import jax
    if jax.default_backend() != 'cpu':
        raise RuntimeError('smoke requires explicit CPU platform')
    scene = build()
    if scene[1]['dt_s'] != frozen['dt_s']:
        raise RuntimeError('scene clock differs from frozen start')
    end = source_end(scene)
    n = 32768
    t = np.arange(n) * frozen['dt_s']
    series = np.column_stack([np.exp(-1e8 * t) * np.cos(2 * np.pi * f * t + k * .2)
                              for k, f in enumerate([*frozen['bins_float32_hz'],
                                                     *frozen['bins_float32_hz'], frozen['bins_float32_hz'][0]])])
    state = initial_state(frozen, n, {})
    response = worker.call(dict(request_context(frozen, end, state), operation='evaluate', n=n, phase=3), series)
    if response['check']['n_record'] != n or response['check']['phase'] != 3:
        raise RuntimeError('smoke did not return the requested Check')
    import h_smoke
    import e4_scene
    print('N6_SMOKE_SCENE', jax.default_backend(), scene[1]['dt_s'], h_smoke.__file__, e4_scene.__file__, flush=True)
    print('N6_SMOKE_CHECK', json.dumps(response, allow_nan=False), flush=True)


def main():
    """Select both pinned environments and persist to a job-independent folder."""
    started = float(os.environ.get('N6_JOB_STARTED', time.time()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['plumb', 'eval0', 'run', 'smoke'], required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--worker-python', required=True)
    parser.add_argument('--worker-pythonpath', required=True)
    parser.add_argument('--memory-gib', type=int, required=True)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    import jax
    jax.config.update('jax_enable_x64', False)
    backend = 'cpu' if args.mode == 'smoke' else 'gpu'
    if jax.__version__ != '0.10.2' or jax.default_backend() != backend or os.environ.get('RFX_SOURCE_SHA') != DRIVER_RFX:
        raise RuntimeError('N-5 GPU revision and JAX 0.10.2 required')
    build, Solves, s21_record = scene_modules()
    frozen = json.loads((COMMON / 'two_pole_square/frozen_r27.json').read_text())
    if frozen['status'] != 'qualified':
        raise RuntimeError('frozen start is not qualified')
    if args.mode == 'smoke':
        worker = Worker(args.worker_python, args.worker_pythonpath, args.out / 'worker', args.memory_gib)
        smoke(args, build, frozen, worker)
        return
    out = args.out or Path(_public_input('n6-partb-input-1')) / ('plumb' if args.mode == 'plumb' else 'arm')
    out.mkdir(parents=True, exist_ok=True)
    if args.mode != 'plumb':
        comparison = json.loads((out.parent / 'plumb/comparison.json').read_text())
        if not comparison['passed']:
            raise RuntimeError('plumbing miss: desk decision required')
    scene = build()
    if scene[1]['dt_s'] != frozen['dt_s']:
        raise RuntimeError('scene clock differs from frozen start')
    n5().atomic_json(out / 'scene.json', scene[1])
    end = source_end(scene)
    worker = Worker(args.worker_python, args.worker_pythonpath, out / 'worker', args.memory_gib)
    config = dict(source=DRIVER_RFX, frozen_sha256=hashlib.sha256((COMMON / 'two_pole_square/frozen_r27.json').read_bytes()).hexdigest(),
                  scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           (Path(__file__), HERE / 'n6_partb_worker.py', HERE / 'n6_rule.py', Path(n5().__file__))},
                  plumbing=args.mode == 'plumb', source_end_s=end)
    path = out / 'checkpoint.json'
    if path.exists():
        state = n5().load_state(path)
        if state['config'] != config:
            raise RuntimeError('checkpoint configuration differs')
    else:
        if args.mode == 'run':
            raise RuntimeError('evaluation zero checkpoint required before continuing')
        state = initial_state(frozen, 1, config)
        first = worker.call(dict(request_context(frozen, end, state), operation='plan'))['next_n'] if args.mode != 'plumb' else PLUMB_STEPS
        state['task'] = task(first, 3 if args.mode != 'plumb' else 'plumb', 'geometric check' if args.mode != 'plumb' else 'plumbing fixed length')
    if args.mode == 'run' and state['evaluation'] == 0:
        raise RuntimeError('finish evaluation zero separately before continuing')
    def identify(state, result, series):
        """Identify exactly this gradient run and its record, once."""
        return worker.call(dict(request_context(frozen, end, state), operation='evaluate',
                               n=state['task']['n'], phase=state['task']['phase']), series)
    def plan(state):
        """Use n6_rule.next_length in the CPU process with per-run history."""
        return worker.call(dict(request_context(frozen, end, state), operation='plan'))
    def difference(result):
        """Write the per-bin difference between host-record and forward S21."""
        actual = s21_record(result['raw'], scene, frozen['bins_float32_hz'])
        return (np.abs(actual - result['S21']) / np.abs(result['S21'])).tolist()
    solver = Solves(scene, frozen['bins_float32_hz'], out)
    state = execute(state, frozen, solver, identify, plan, out, args.mode,
                    deadline_from_env(args.deadline, started), device=jax.devices()[0].device_kind,
                    series_builder=lambda r: channels_from_raw(r['raw'], scene), s21_difference=difference,
                    memory_bound_bytes=worker.bound)
    if args.mode == 'plumb' and len(state['evaluations']) == 2:
        with (COMMON / 'two_pole_square/iterations_B.csv').open() as stream:
            references = list(csv.DictReader(stream))[:2]
        comparison = plumbing_comparison(state['evaluations'], references, jax.devices()[0].device_kind)
        n5().atomic_json(out / 'comparison.json', comparison)
    n5().atomic_json(out / 'end_inputs.json', dict(evaluations=len(state['evaluations']),
        mean_last_ten=n5().mean_end(state['evaluations']).tolist() if len(state['evaluations']) >= 10 else None,
        total_steps=state['total_steps'], stopped=state['stopped']))
    if state['stopped']:
        raise RuntimeError(state['stopped'])


if __name__ == '__main__':
    main()
