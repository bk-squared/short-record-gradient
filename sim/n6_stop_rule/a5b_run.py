"""Scene-switch entry for A5b, using A5's per-run checkpoints and rule decisions."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['a5b-run-input-1', 'a5b-run-input-2'])

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from a5_common import COMMON, HERE, n6
from a5b_common import frozen_inputs


def scene_modules():
    'Simulation input or numerical reduction.'
    for path in (COMMON.parents[1] / 'validation/research/fdtd_acc', COMMON / 'end_criteria/r21_support',
                 COMMON / 'filter_one_pole', COMMON / 'single_pole', COMMON):
        sys.path.insert(0, str(path))
    import r23_dl1
    return r23_dl1.build, r23_dl1.Solves, r23_dl1.s21_record


class Worker(n6.Worker):
    """Retain N-6's file protocol while selecting the A5-only worker entry."""

    def call(self, request, series=None):
        """Use the pinned CPU process and preserve failed-run retry semantics."""
        self.out.mkdir(parents=True, exist_ok=True)
        request = dict(request, memory_bound_bytes=self.bound)
        if series is not None:
            path = self.out / 'channels.npy'
            np.save(path, series, allow_pickle=False)
            request['channels_file'] = str(path.resolve())
        inp, output = self.out / 'request.json', self.out / 'response.json'
        n6.n5().atomic_json(inp, request)
        output.unlink(missing_ok=True)
        env = dict(os.environ, PYTHONPATH=self.pythonpath, JAX_PLATFORMS='cpu',
                   JAX_ENABLE_X64='true', XLA_PYTHON_CLIENT_PREALLOCATE='false')
        started = time.monotonic()
        with (self.out / 'worker.stderr').open('w') as errors:
            result = subprocess.run([self.python, str(HERE / 'a5_worker.py'),
                '--request', str(inp), '--response', str(output)], env=env, stderr=errors)
        if result.returncode:
            error = (self.out / 'worker.stderr').read_text()[-4000:]
            if 'out of memory' in error.lower() or 'MemoryError' in error:
                raise MemoryError('host OOM: ' + error)
            raise RuntimeError(f'CPU worker exit {result.returncode}: ' + error)
        response = json.loads(output.read_text())
        response.update(worker_wall_s=time.monotonic() - started, memory_bound_bytes=self.bound)
        return response


def request_context(frozen, end, state):
    """Every identification uses the same original target and frozen start half-width."""
    request = n6.request_context(frozen, end, state)
    request.update(scene='round23', candidate_window={key: frozen[key] for key in ('target_hz', 'HWHM_start_hz')})
    if state['arm'] != 'R':
        request.update(evaluation=1, prior_checks=[])
    return request


def main(args):
    """Require the GPU smoke, both plumbing bars and the step-0 gate before arms."""
    import jax
    from a5_run import execute, initial_state, save
    from a5b_solve import Solves
    from a5b_read import step0_read, attach_coefficient_prediction
    from a5b_plumbing import plumbing
    jax.config.update('jax_enable_x64', False)
    if jax.__version__ != '0.10.2' or jax.default_backend() != 'gpu' or os.environ.get('RFX_SOURCE_SHA') != n6.DRIVER_RFX:
        raise RuntimeError('N-5 GPU revision and JAX 0.10.2 required')
    device = jax.devices()[0].device_kind
    if args.memory_gib < 0:
        raise ValueError("memory must be nonnegative")
    build, _, _ = scene_modules()
    scene = build(dx=.0005)
    grid_dt = float(scene[0]._build_nonuniform_grid().dt)
    if grid_dt != scene[1]['dt_s']:
        raise RuntimeError('built grid and scene clocks differ')
    frozen_path = COMMON / 'single_pole/inputs/frozen.json'
    frozen = frozen_inputs(json.loads(frozen_path.read_text()), grid_dt)
    arm = 'R' if args.mode == 'R0' else args.mode
    out = args.root / arm
    out.mkdir(parents=True, exist_ok=True)
    n6.n5().atomic_json(out / 'scene.json', scene[1])
    n6.n5().atomic_json(out / 'frozen_inputs.json', frozen)
    sources = [p for p in sorted(HERE.glob('*.py')) if not p.name.startswith('test_')]
    sources += [Path(n6.__file__), Path(n6.n5().__file__),
                COMMON / 'n6_stop_rule/n6_partb_worker.py', COMMON / 'n6_stop_rule/n6_rule.py',
                *sorted((COMMON / 'filter_one_pole').glob('r23_dl1*.py')),
                *sorted((COMMON / 'end_criteria/r21_support').glob('*.py')),
                COMMON / 'single_pole/n10_qext.py', COMMON / 'single_pole/n10_scene.py', frozen_path]
    end = n6.source_end(scene)
    config = dict(scene='round23', arm=arm, driver_rfx=n6.DRIVER_RFX,
        worker_rfx='b56d5abaa74c4f97631d8c51a87033ee6aa3ad94', source_end_s=end,
        scripts={str(p.relative_to(COMMON)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    initial = np.asarray([*frozen['initial_theta'], 0.], np.float32)
    solver = Solves(scene, frozen['bins_hz'], out, hold_ell=arm == 'plumb')
    deadline = n6.deadline_from_env(args.deadline, float(os.environ.get('A5_JOB_STARTED', time.time())))
    if arm == 'smoke':
        from r23_dl1_common import clean
        result = solver.run(initial, 4096)
        finite = bool(np.isfinite(result['J']) and result['g'].shape == (17,) and np.isfinite(result['g']).all())
        receipt = dict(passed=finite, n=4096, params=initial.tolist(), J=result['J'],
                       gradient=result['g'].tolist(), held_edges=result['held_edges'],
                       device_kind=device, solve_s=result['solve_s'], config=config)
        receipt = clean(receipt)
        n6.n5().atomic_json(out / 'smoke.json', receipt)
        print('A5B_GPU_SMOKE', json.dumps(receipt, allow_nan=False), flush=True)
        if not finite:
            raise RuntimeError('whole-box GPU smoke failed')
        return
    smoke = json.loads((args.root / 'smoke/smoke.json').read_text())
    if not smoke['passed'] or smoke['config']['scripts'] != config['scripts']:
        raise RuntimeError('whole-box GPU smoke required first')
    required = 32 if arm == 'plumb' else 96 if args.mode in ('step0', 'R0') else None
    if required is None:
        measured = step0_read(json.loads((args.root / 'step0/checkpoint.json').read_text()))
        if not measured['resource_request']:
            raise RuntimeError('completed step0 identification window peaks required for continuation')
        required = measured['resource_request']['memory_gib']
    if args.memory_gib == 0:
        args.memory_gib = required
    if args.memory_gib != required:
        raise RuntimeError(f'A5b {args.mode} requires {required} GiB from Revision 1 item 6')
    if arm == 'plumb':
        plumbing(out, scene, frozen, device, config, solver, deadline, args.record_host_oom)
        return
    if not json.loads((args.root / 'plumb/comparison.json').read_text())['passed']:
        raise RuntimeError('plumbing miss: no automatic continuation')
    if arm != 'step0':
        step = step0_read(json.loads((args.root / 'step0/checkpoint.json').read_text()))
        if not step['passed']:
            raise RuntimeError('step 0 precondition failed: ' + json.dumps(step))
    path = out / 'checkpoint.json'
    state = n6.n5().load_state(path) if path.exists() else initial_state(frozen, arm, config)
    if state['config'] != config:
        raise RuntimeError('checkpoint configuration differs')
    if args.record_host_oom:
        if not state['pending']:
            raise RuntimeError('host OOM requires the interrupted pending run')
        state['pending']['failures'].append(dict(kind='host OOM', message=args.record_host_oom))
        state['pending'].update(status='failed', error='host OOM: ' + args.record_host_oom)
        save(out, state)
    if args.mode == 'R' and state['evaluation'] == 0:
        raise RuntimeError('finish R0 and read its memory/time before continuing R')
    worker = Worker(args.worker_python, args.worker_pythonpath, out / 'worker', args.memory_gib)
    limit = 1 if arm == 'step0' else 0 if args.mode == 'R0' else 80
    execute(state, frozen, solver, worker, lambda s: request_context(frozen, end, s),
            scene, out, deadline, limit, device)
    if arm == 'step0':
        report = step0_read(state)
        coefficients = json.loads((args.root / 'plumb/plumbing_ii.json').read_text())
        attach_coefficient_prediction(report, coefficients)
        n6.n5().atomic_json(out / 'step0.json', report)
    if state['stopped']:
        raise RuntimeError(state['stopped'])
