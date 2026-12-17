"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n10-arm-input-1'])
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

HELPERS = ('n10_gradient.py', 'n10_identify.py', 'n10_arm_identify.py', 'n10_prelim.py',
           'n10_scene.py', 'n10_comparator.py', 'n10_stage1.py', 'n10_records.py')


def frozen_target(inputs, preliminary):
    """Use the frozen target and refuse a conflicting preliminary target."""
    target = json.loads((inputs/'frozen.json').read_text())['target_hz']
    if not math.isfinite(target) or target <= 0:
        raise ValueError('invalid frozen target')
    if preliminary.get('target_hz', target) != target:
        raise ValueError('preliminary target differs from frozen target')
    return target


def resume_config(args, source_dir=None):
    """Hash the runner, imported helpers, both tree markers and input identity."""
    source_dir = Path(__file__).resolve().parent if source_dir is None else source_dir
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(code_sha256=digest(Path(__file__)), arm=args.arm, alpha_route=args.alpha_route,
        alpha_record=args.alpha_record, preliminary_sha256=digest(args.prelim),
        frozen_sha256=digest(args.inputs/'frozen.json'),
        helper_sha256={name: digest(source_dir/name) for name in HELPERS},
        tree_marker_sha256={name: hashlib.sha256(subprocess.check_output(['git','-C',str(tree),'rev-parse','HEAD'])).hexdigest() for name, tree in
                            (('old', args.old_tree), ('new', args.new_tree))},
        smoke=args.smoke, smoke_n=args.smoke_n, smoke_checkpoint_s=args.smoke_checkpoint_s)


def atomic_json(path, value):
    """Flush one finite JSON document before atomically replacing its predecessor."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def mark(name, value):
    """Publish the lane's checkpoint/resume timestamp when requested."""
    if name in os.environ:
        path = Path(os.environ[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(str(value))
        temporary.replace(path)


def save_state(path, state):
    """Preserve exact parameter and float64 moment values and every attempt row."""
    state['saved_at'] = int(time.time())
    atomic_json(path, state)
    mark('CHECKPOINT_MARK', state['saved_at'])


def learning_rate(i):
    """Return the round-23 cosine schedule for update indices zero through 79."""
    return .0002 + .0018 * .5 * (1 + math.cos(math.pi * i / 79))


def adam(theta, m, v, g, i, factor):
    """Ascend J with float64 moments, bias correction and clipped float32 blocks."""
    theta, m, v, g = (np.asarray(x, dtype=float) for x in (theta, m, v, g))
    m = .9 * m + .1 * g
    v = .999 * v + .001 * g ** 2
    trial = theta + factor * learning_rate(i) * (m / (1 - .9 ** (i + 1))) / (
        np.sqrt(v / (1 - .999 ** (i + 1))) + 1e-8)
    return np.clip(trial, 1, 10).astype(np.float32).tolist(), m.tolist(), v.tolist()


def steps(arm, peak, tau, dt, alpha):
    """Round the end clock from source peak, retaining fixed A and adaptive B."""
    return round((peak + (2 * tau if arm == 'A' else 6.64 / alpha)) / dt)


def next_alpha(used, identified):
    """Retain the previously used alpha on failure or a change exceeding 50 percent."""
    if identified is None or not math.isfinite(identified) or identified <= 0:
        return used, True
    if abs(identified / used - 1) > .5:
        return used, True
    return identified, False


def stop_reason(row, previous_x):
    """Stop only on nonfinite J/g or an identified coordinate step above two."""
    if row['J'] is None or any(g is None for g in row['gradient']):
        return 'nonfinite J or gradient'
    if not math.isfinite(row['J']) or not all(map(math.isfinite, row['gradient'])):
        return 'nonfinite J or gradient'
    if row['x'] is not None and previous_x is not None and abs(row['x'] - previous_x) > 2:
        return 'coordinate step above 2'
    return None


def initial_state(config, theta, alpha):
    """Start at the frozen design with zero float64 moments and no completed run."""
    return dict(config=config, theta=np.asarray(theta, np.float32).tolist(), m=[0.] * 16,
        v=[0.] * 16, next_iteration=0, alpha_used=alpha, fallback=False, previous_x=None,
        stop_count=0, lr_factor=1., rows=[], previous=None, attempts={}, complete=False,
        ended=False, recovery=None)


def load_state(path, config):
    """Refuse a different code hash, route, record, inputs or smoke configuration."""
    state = json.loads(path.read_text())
    if state['config'] != config:
        raise ValueError('checkpoint configuration differs')
    mark('RESUME_MARK', state['saved_at'])
    return state


def run_loop(path, state, evaluate, checkpoint, *, updates=80, pause_after=None):
    """Commit each iteration before its successor; resume at the next saved index."""
    if state['ended'] or state['complete']:
        return state
    completed = 0
    while state['next_iteration'] < updates:
        i = state['next_iteration']
        key = str(i)
        if state['attempts'].get(key, 0) >= 2:
            state.update(ended=True, failure=f'second run failure at iteration {i}')
            save_state(path, state)
            return state
        state['attempts'][key] = state['attempts'].get(key, 0) + 1
        save_state(path, state)
        before = {k: deepcopy(state[k]) for k in
                  ('theta', 'm', 'v', 'alpha_used', 'fallback', 'previous_x')}
        try:
            row = evaluate(i, state['theta'], state['alpha_used'])
            row.update(iteration=i, theta=deepcopy(state['theta']), alpha_used=state['alpha_used'],
                fallback=state['fallback'], lr=learning_rate(i) * state['lr_factor'],
                delta_x=None if row['x'] is None or state['previous_x'] is None
                else row['x'] - state['previous_x'])
            reason = stop_reason(row, state['previous_x'])
            row['stop_reason'] = reason
            if not reason and i % 10 == 0:
                checkpoint(i, state['theta'])
        except Exception as error:
            state['run_error'] = f'{type(error).__name__}: {error}'
            if state['attempts'][key] >= 2:
                state.update(ended=True, failure=f'second run failure at iteration {i}')
            save_state(path, state)
            if state['ended']:
                return state
            raise
        state['rows'].append(row)
        recovery_row = None
        if reason:
            state['stop_count'] += 1
            if i == 0 or state['stop_count'] > 1:
                state.update(ended=True, failure=reason)
            else:
                previous = state['previous']
                state.update(deepcopy(previous['before']))
                state['lr_factor'] = .5
                state['theta'], state['m'], state['v'] = adam(state['theta'], state['m'],
                    state['v'], previous['row']['gradient'], i - 1, state['lr_factor'])
                recovery_row = dict(deepcopy(previous['row']), row_type='recovery_update',
                    trigger_iteration=i, theta=deepcopy(previous['before']['theta']),
                    lr=learning_rate(i - 1) * state['lr_factor'], theta_after=deepcopy(state['theta']))
                state['rows'].append(recovery_row)
                state['alpha_used'], state['fallback'] = next_alpha(
                    previous['before']['alpha_used'], previous['row']['alpha_win'])
                state['previous_x'] = previous['row']['x']
                state['recovery'] = f'half-rate recovery from iteration {i - 1}'
                state['attempts'][key] = 0
        else:
            state['previous'] = dict(before=before, row=deepcopy(row))
            state['theta'], state['m'], state['v'] = adam(state['theta'], state['m'],
                state['v'], row['gradient'], i, state['lr_factor'])
            state['alpha_used'], state['fallback'] = next_alpha(state['alpha_used'], row['alpha_win'])
            state['previous_x'] = row['x']
            state['next_iteration'] = i + 1
            state['attempts'].pop(key, None)
        save_state(path, state)
        print('N10_ARM_ITER', json.dumps(row), flush=True)
        if recovery_row is not None:
            print('N10_ARM_ITER', json.dumps(recovery_row), flush=True)
        if state['ended']:
            return state
        completed += 1
        if pause_after is not None and completed >= pause_after:
            return state
    checkpoint('end', state['theta'])
    state['complete'] = True
    save_state(path, state)
    return state


@contextmanager
def record_partial_blocks():
    """Record the largest admitted block without changing the fits decision."""
    from importlib import import_module
    pencil = import_module('rfx.ringdown._pencil')
    original = pencil._partial_fits
    recorded = dict(partial_svd_b=None)

    def checked(shape, b):
        admitted = original(shape, b)
        if admitted:
            recorded['partial_svd_b'] = max(recorded['partial_svd_b'] or 0, b)
        return admitted

    pencil._partial_fits = checked
    try:
        yield recorded
    finally:
        pencil._partial_fits = original


def identify_child(args):
    """Identify one saved record in a fresh interpreter with its selected rfx tree."""
    started = time.monotonic()
    import rfx
    import rfx.ringdown as rd
    from comparator import track_poles
    from n10_identify import PINNED, CURRENT, FREQ_MAX, require_partial, partial_only, set_identify_memory_bound
    from n10_prelim import port_signals
    from n10_scene import build
    commit = subprocess.check_output(['git','-C',str(Path(rfx.__file__).resolve().parent.parent),'rev-parse','HEAD'],text=True).strip()
    if not commit.startswith(PINNED if args.alpha_route == 'A' else CURRENT):
        raise ValueError('wrong identification tree')
    with np.load(args.identify_record, allow_pickle=False) as record:
        raw, dt = record['raw'], float(record['dt'])
    scene = build('0p25')
    if dt != scene[1]['dt_s'] or raw.dtype != np.float32:
        raise ValueError('record clock or dtype differs')
    y = port_signals(raw, scene)
    low, high = (len(raw) + 1) // 2, len(raw)
    seed = json.loads(args.prelim.read_text())['windows']['primary']
    blocks = dict(partial_svd_b=None)
    if args.alpha_route == 'B':
        set_identify_memory_bound()
        _, nd = rd._identification_plan(high-low, dt, FREQ_MAX, 4)
        with record_partial_blocks() as blocks, partial_only():
            require_partial((nd, 4), high-low)
            model = rd._identify(y, dt, low, high, freq_max=FREQ_MAX, svd='partial')
    else:
        model = rd.identify(y, dt, low, high, freq_max=FREQ_MAX)
    indices, tracking = track_poles(np.array([-seed['alpha_per_s'] + 2j*np.pi*seed['f_hz']]), model.s)
    pole = complex(model.s[int(indices[0])])
    f, alpha = pole.imag/(2*np.pi), -pole.real
    if not 5e9 < f < 7.5e9 or alpha <= 0:
        raise RuntimeError('no passive TM110 near anchor')
    atomic_json(args.identify_result, dict(alpha_win=alpha, f_win=f, window_steps=[low, high],
        tracking=tracking, rfx_commit=commit,
        identify_memory_bound_bytes=rd.IDENTIFY_MEMORY_BOUND_BYTES,
        **blocks, model_poles=len(model.s), wall_s=time.monotonic()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))


class ArmRuns:
    """Adapt the existing gradient, forward, identifier and checkpoint APIs."""

    def __init__(self, args, scene, preliminary, bins):
        """Keep one GPU scene and a stage-1-compatible manifest for this arm."""
        from n10_records import digest
        from n10_scene import environment, realized
        self.args, self.scene, self.prelim, self.bins = args, scene, preliminary, bins
        self.target_hz = frozen_target(args.inputs, preliminary)
        self.manifest_path = args.out / 'stage1_forward.json'
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            if self.manifest['target_hz'] != self.target_hz:
                raise ValueError('manifest target differs from frozen target')
        else:
            self.manifest = dict(mesh='0p25', environment=environment(not args.smoke), scene=scene[1],
                realized_grid=realized(scene), target_hz=self.target_hz, bins_hz=bins,
                half_width_hz=preliminary['half_width_hz'], tau_s=preliminary['tau_s'],
                duration_s=args.smoke_checkpoint_s or 16*preliminary['tau_s'],
                preliminary=str(args.prelim), preliminary_sha256=digest(args.prelim),
                placement=None, placement_sha256=None, arms=dict(arm=args.arm),
                requested_designs=[], forward_records=[], complete=False)
            atomic_json(self.manifest_path, self.manifest)

    def checkpoint(self, iteration, theta):
        """Reuse a matching verified receipt; acquire each missing checkpoint once."""
        from n10_comparator import acquire
        from n10_records import verify_record
        label = f'{self.args.arm}_{iteration:03d}' if isinstance(iteration, int) else f'{self.args.arm}_end'
        if self.args.smoke and iteration != 0:
            return
        design = dict(label=label, iteration=iteration, theta=list(theta))
        record = self.args.out / f'{label}.npz'
        receipt_path = record.with_suffix('.receipt.json')
        existing = next((r for r in self.manifest['forward_records'] if r['label'] == label), None)
        if record.exists() and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            verify_record(record, receipt['sha256'])
            with np.load(record, allow_pickle=False) as saved:
                if not np.array_equal(saved['theta'], theta):
                    raise ValueError('checkpoint design differs')
            if existing is None:
                pilot_path = record.with_suffix('.pilot.json')
                if not pilot_path.exists():
                    from r23_dl1_common import identify_mode
                    with np.load(record, allow_pickle=False) as saved:
                        pilot = identify_mode(saved['raw'][:, -3:], self.scene[1]['dt_s'], self.prelim['f_hz'])
                    atomic_json(pilot_path, pilot)
                pilot = json.loads(pilot_path.read_text())
                self.manifest['forward_records'].append(dict(design, record=str(record),
                    sha256=receipt['sha256'], steps=receipt['steps'], receipt=receipt, pilot=pilot))
        else:
            if record.exists() or receipt_path.exists():
                raise RuntimeError('incomplete checkpoint bytes; refuse overwrite')
            def saved(row):
                self.manifest['forward_records'].append(dict(row, iteration=iteration, theta=list(theta)))
                atomic_json(self.manifest_path, self.manifest)
            acquire(self.scene, self.args.out, label, theta, self.manifest['duration_s'], self.bins,
                    self.prelim, forward_only=True, on_forward=saved)
        if design not in self.manifest['requested_designs']:
            self.manifest['requested_designs'].append(design)
        if iteration == 'end':
            self.manifest['complete'] = True
        atomic_json(self.manifest_path, self.manifest)

    def evaluate(self, i, theta, alpha):
        """Keep each gradient record and launch a reaped CPU child for its window."""
        import jax
        from n10_gradient import gradient, _CACHE
        from n10_prelim import forward
        from n10_scene import pulse_times
        started = time.monotonic()
        dt = self.scene[1]['dt_s']
        n = self.args.smoke_n or steps(self.args.arm, pulse_times()[0], self.prelim['tau_s'], dt, alpha)
        _CACHE_KEYS = list(_CACHE)
        for key in _CACHE_KEYS:
            if key[1] != n:
                del _CACHE[key]
        value, g, _, raw = jax.block_until_ready(gradient(self.scene, theta, n, self.bins, 1024))
        raw = np.asarray(raw)
        if raw.dtype != np.float32 or len(raw) != n:
            raise ValueError('gradient record length or dtype differs')
        tag = f'{self.args.arm}_{i:03d}'
        attempt = 0
        while (self.args.out / f'gradient_{tag}.npz').exists():
            attempt += 1
            tag = f'{self.args.arm}_{i:03d}_attempt{attempt}'
        path = self.args.out / f'gradient_{tag}.npz'
        np.savez(path, raw=raw, dt=dt, theta=np.asarray(theta, np.float32), n=n)
        identification_record = path
        if self.args.alpha_record == 'plain':
            plain = forward(self.scene, theta, (n - .5)*dt, self.bins)
            if plain['steps'] != n:
                raise ValueError('plain forward length differs')
            identification_record = self.args.out / f'plain_{tag}.npz'
            np.savez(identification_record, raw=plain['raw'], dt=dt, theta=theta, n=n)
        result_path = self.args.out / f'identify_{tag}.json'
        tree = self.args.old_tree if self.args.alpha_route == 'A' else self.args.new_tree
        excluded = (str(self.args.old_tree), str(self.args.new_tree))
        paths = [str(tree)] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p and p not in excluded]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), JAX_PLATFORMS='cpu')
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--identify-record', str(identification_record),
            '--identify-result', str(result_path), '--prelim', str(self.args.prelim), '--alpha-route', self.args.alpha_route]
        identify_log = self.args.out / f'identify_{tag}.log'
        with identify_log.open('w') as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                status = process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        ident = json.loads(result_path.read_text()) if status == 0 else dict(
            alpha_win=None, f_win=None, identification_error=f'child exit {status}')
        if 'wall_s' in ident:
            ident['identify_wall_s'] = ident.pop('wall_s')
        stats = jax.devices()[0].memory_stats()
        finite = lambda v: float(v) if np.isfinite(v) else None
        return dict(J=finite(value), gradient=[finite(v) for v in np.asarray(g)], n=n, **ident,
            x=None if ident['f_win'] is None else (ident['f_win']-self.target_hz)/self.prelim['half_width_hz'],
            gradient_record=str(path), identify_log=str(identify_log), alpha_route=self.args.alpha_route, alpha_record=self.args.alpha_record,
            wall_s=time.monotonic()-started, device_peak_bytes_in_use=None if stats is None else stats.get('peak_bytes_in_use'))


def main():
    """Dispatch the production arm or a single isolated identification child."""
    p = argparse.ArgumentParser()
    p.add_argument('--identify-record', type=Path)
    p.add_argument('--identify-result', type=Path)
    p.add_argument('--alpha-route', choices=('A', 'B'), required=True)
    p.add_argument('--alpha-record', choices=('gradient', 'plain'))
    p.add_argument('--prelim', type=Path, required=True)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--arm', choices=('A', 'B'))
    p.add_argument('--old-tree', type=Path)
    p.add_argument('--new-tree', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-n', type=int)
    p.add_argument('--smoke-checkpoint-s', type=float)
    p.add_argument('--pause-after', type=int)
    a = p.parse_args()
    if a.identify_record:
        identify_child(a)
        return
    if not all((a.inputs, a.out, a.arm, a.old_tree, a.new_tree, a.alpha_record)):
        p.error('arm, inputs, output, both trees and alpha record required')
    if not a.smoke and any((a.smoke_n, a.smoke_checkpoint_s, a.pause_after)):
        p.error('smoke-only flags require --smoke')
    if a.smoke and not (a.smoke_n and a.smoke_checkpoint_s):
        p.error('smoke requires explicit record and checkpoint lengths')
    if not a.smoke and str(a.out) != f'{_public_input("n10-arm-input-1")}{a.arm}':
        p.error('production output is fixed per arm')
    from n10_scene import build, environment
    from n10_stage1 import load_prelim, objective_bins
    from n10_records import digest
    environment(not a.smoke)
    prelim = load_prelim(a.prelim, '0p25')
    scene = build('0p25')
    a.out.mkdir(parents=True, exist_ok=True)
    config = resume_config(a)
    target_hz = frozen_target(a.inputs, prelim)
    path = a.out/'state.json'
    state = load_state(path, config) if path.exists() else initial_state(config,
        json.loads((a.inputs/'frozen.json').read_text())['initial_theta'], 1/prelim['tau_s'])
    runs = ArmRuns(a, scene, prelim, objective_bins(target_hz, prelim['half_width_hz']))
    state = run_loop(path, state, runs.evaluate, runs.checkpoint,
                     updates=2 if a.smoke else 80, pause_after=a.pause_after)
    atomic_json(a.out/'final_design.json', dict(theta=state['theta'], complete=state['complete'],
        ended=state['ended'], next_iteration=state['next_iteration'], recovery=state['recovery']))
    if state['ended']:
        raise RuntimeError(state['failure'])


if __name__ == '__main__':
    main()
