"""One pinned N-3 arm and rung per process; no arm-level analysis."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n3-rung-input-1', 'n3-rung-input-2', 'n3-rung-input-3', 'n3-rung-input-4', 'n3-rung-input-5', 'n3-rung-input-6', 'n3-rung-ident-sha'])

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

import n3_arms as harness

IDENT_SHA = _public_input('n3-rung-ident-sha')
LONG_STEPS = 137889
GATE_STEPS = 27578


def arm_table():
    """Extend the unchanged harness with float64 noise-matched thresholds."""
    rows = harness.arms()
    for snr in (80., 60., 40., 30., 20.):
        for seed in range(5):
            rows.append(dict(name=f'noise_matched_{snr:g}_seed{seed}', family='noise_matched',
                             **{**harness.DEFAULT, 'snr': snr, 'seed': seed,
                                'sv_rel': float(np.float64(10.) ** (-np.float64(snr) / 20.))}))
    return {row['name']: row for row in rows}


def digest(path):
    """Hash file bytes without materializing large archives."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def exclusive_json(path, row):
    """Publish complete strict JSON atomically, refusing any existing destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.n3-rung-', dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        harness.write(tmp, row)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def identity():
    """Bind receipts to the staged, archive-checked code and analysis commit."""
    commit = os.environ['N3_ANALYSIS_COMMIT'].strip()
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('invalid analysis commit')
    if os.environ['N3_PRODUCT_COMMIT'] != harness.RFX_SHA or os.environ['N3_IDENT_COMMIT'] != IDENT_SHA:
        raise ValueError('pinned archive identity mismatch')
    return dict(product_commit=harness.RFX_SHA, identification_commit=IDENT_SHA,
                analysis_commit=commit, runner_sha256=digest(__file__),
                harness_sha256=digest(harness.__file__))


def noise_record(y, arm):
    """Rebuild the full seeded float64 noise before selecting any prefix."""
    sigma = np.sqrt(np.mean(y[13789:27578] ** 2, axis=0)) * 10 ** (-arm['snr'] / 20)
    noise = np.random.default_rng(arm['seed']).normal(size=y.shape)
    noise *= sigma
    receipt = dict(sigma=sigma, sigma_sha256=hashlib.sha256(memoryview(sigma)).hexdigest(),
                   noise_sha256=hashlib.sha256(memoryview(noise)).hexdigest(),
                   draw_shape=list(y.shape), seed=arm['seed'], snr=arm['snr'],
                   calibration_steps=[13789, 27578], tangent_noise=0)
    return y + noise, noise, receipt


def noise_singular_ratio(noise, noisy, dt, start, arm):
    """Compare largest Hankel singular values with the same noisy-channel RMS.

    Both inputs use the product's decimation, pencil shape and channel stacking.
    The noisy record supplies the common RMS normalization; normalizing noise by
    its own RMS would erase the amplitude whose ratio is being measured.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    with harness.settings(arm) as rd:
        factors, _ = rd.decimation_plan(len(noisy) - start, dt, 12e9)
        a, b = [rd._decimate(v[start:], factors) if factors else v[start:]
                for v in (noise, noisy)]
        columns = rd._harminv._pencil_columns(len(b), rd.PENCIL_PARAMETER)
    rows = len(b) - columns
    rms = np.sqrt(np.mean(np.abs(b) ** 2, axis=0))
    singular = []
    for v in (a, b):
        matrix = np.concatenate([sliding_window_view(v[:, c].astype(np.complex128) / rms[c], columns)[:rows]
                                 for c in range(v.shape[1])], axis=1)
        singular.append(float(np.linalg.svd(matrix, compute_uv=False)[0]))
        del matrix
    return dict(ratio=singular[0] / singular[1], noise_largest=singular[0], noisy_largest=singular[1],
                decimation=list(factors), hankel_shape=[rows, columns * noisy.shape[1]],
                window_start=start, normalization='common noisy-record channel RMS')


class MainMemory(BaseException):
    """Bypass the unchanged harness's ValueError handler for a memory refusal."""


def is_memory(exc):
    """Recognize only MemoryError and the identification memory refusal."""
    return isinstance(exc, MemoryError) or any(cls.__name__ == 'IdentificationMemoryRefused'
                                              for cls in type(exc).__mro__)


@contextlib.contextmanager
def memory_boundary(arm, steps, state, checkpoint=None):
    """Keep a computed main result when only the check cannot fit in memory."""
    original = harness.fit
    def fitted(*args, **kwargs):
        """Delegate arithmetic unchanged and preserve named memory failures."""
        try:
            if checkpoint and args[4] != round(steps * arm['window']):
                checkpoint('early-started', None)
            result = original(*args, **kwargs)
            if checkpoint and args[4] == round(steps * arm['window']):
                checkpoint('main', result)
            state.setdefault('fits', []).append(dict(start=args[4], **result[2]))
            return result
        except Exception as exc:
            if not is_memory(exc):
                raise
            detail = dict(cause=f'{type(exc).__name__}: {exc}',
                          needed_bytes=getattr(exc, 'needed_bytes', None))
            if args[4] == round(steps * arm['window']):
                state['main_memory'] = detail
                raise MainMemory() from exc
            state['check_memory'] = detail
            raise ValueError('not formed (memory)') from exc
    harness.fit = fitted
    try:
        yield
    finally:
        harness.fit = original


def require_gate(path, provenance, stored):
    """Refuse further noisy rungs until the exact pinned reproduction passed."""
    gate = json.loads(Path(path).read_text())
    if not gate['passed'] or gate['identity'] != provenance:
        raise RuntimeError('reproduction receipt missing, failed or from different code')
    old = stored / 'noise_80_seed0_rung_27578.json'
    if digest(old) != gate['stored_sha256'] or digest(gate['rung_path']) != gate['rung_sha256']:
        raise RuntimeError('reproduction inputs or output changed')
    return gate


def require_prediction(path, arm):
    """Require a probe-based main-fit peak at or below 192 GiB for a long noisy rung."""
    prediction = json.loads(Path(path).read_text())
    item = prediction['arms'][arm['name']]
    if item['steps'] != LONG_STEPS or not 0 < item['main_fit_predicted_peak_bytes'] <= 192 * 2**30:
        raise RuntimeError('no admissible probe prediction for this 131 ns rung')
    for evidence in prediction['probe_receipts']:
        if digest(evidence['path']) != evidence['sha256']:
            raise RuntimeError('probe evidence changed')
    if not prediction['probe_receipts'] or not prediction['computation']:
        raise RuntimeError('prediction needs probe receipts and its computation')
    return dict(path=str(path), sha256=digest(path), **item)


def gate_comparison(old, row, arm):
    """Compare one reproduction and expose its relative difference without raw values."""
    previous = float(old['epsilon_tm110'])
    current = float(row.get('epsilon_tm110', math.inf))
    difference = abs(current - previous) / abs(previous) if previous else (0. if current == 0. else math.inf)
    rank_equal = row.get('rank') == old['rank']
    n_poles_equal = row.get('n_poles') == old['n_poles']
    passed = (old['product_commit'] == harness.RFX_SHA and old['settings'] == arm
              and row['status'] == 'computed' and rank_equal and n_poles_equal
              and math.isclose(current, previous, rel_tol=1e-12, abs_tol=0.))
    return dict(passed=passed, epsilon_tm110_relative_difference=difference,
                rank_equal=rank_equal, n_poles_equal=n_poles_equal)


def output_path(a):
    """Use the stored rung filename in the caller's new result directory."""
    return a.out / f'{a.arm}_rung_{a.steps}.json'


def run(a):
    """Compute exactly one rung, or the single reproduction rung in gate mode."""
    path = output_path(a)
    if path.exists():
        raise FileExistsError(path)
    arm = arm_table()[a.arm]
    provenance = identity()
    noisy = math.isfinite(arm['snr'])
    if a.mode == 'gate':
        if a.arm != 'noise_80_seed0' or a.steps != GATE_STEPS or a.gate.exists():
            raise ValueError('gate requires a fresh receipt and the 80 dB seed-0 27578-step rung')
    elif noisy:
        require_gate(a.gate, provenance, a.stored)
    prediction = None
    if noisy and a.steps == LONG_STEPS:
        if os.environ['MEMORY_CLASS'] != 'gpu-a6000' or os.environ['MEMORY_LIMIT'] != '192Gi':
            raise RuntimeError('131 ns noisy rung requires the one 192 GiB class attempt')
        prediction = require_prediction(a.prediction, arm)
        claim = a.out.parent / 'attempts-192' / path.stem
        claim.parent.mkdir(parents=True, exist_ok=True)
        claim.mkdir()
        exclusive_json(claim / 'job.json', dict(job=os.environ['JOB_ID'], prediction=prediction, identity=provenance))
    comparator = json.loads((a.stored / 'comparator.json').read_text())
    if not comparator['within_FACT_rounding']:
        raise RuntimeError('stored comparator did not pass')
    plan, y, dy, f, tm = harness.read_input(a.data)
    if a.steps not in plan['completed_steps']:
        raise ValueError('rung absent from frozen plan')
    with np.load(a.stored / 'direct_reference.npz') as z:
        gr = z['gradient']
        if not np.array_equal(z['frequencies_hz'], f):
            raise ValueError('cached reference bins differ')
    noise = None
    noise_receipt = None
    if noisy:
        yy, noise, noise_receipt = noise_record(y, arm)
        paired = a.out.parent / 'noise-hashes' / f"{arm['snr']:g}_seed{arm['seed']}.json"
        hashes = {key: noise_receipt[key] for key in ('sigma_sha256', 'noise_sha256')}
        try:
            exclusive_json(paired, hashes)
        except FileExistsError:
            if json.loads(paired.read_text()) != hashes:
                raise RuntimeError('paired arms have different noise bytes')
    else:
        yy = y[:, :arm['channels']]
    progress = a.out / 'progress' / path.stem
    context = dict(steps=a.steps, T_ns=a.steps * plan['dt'] * 1e9, arm=a.arm, settings=arm,
                   **provenance, noise=noise_receipt, prediction=prediction, job=os.environ.get('JOB_ID'),
                   memory_class=os.environ['MEMORY_CLASS'], memory_limit=os.environ['MEMORY_LIMIT'])
    exclusive_json(progress / 'context.json', context)
    def checkpoint(phase, result):
        """Persist the main result before the memory-intensive early fit."""
        snapshot = dict(context)
        if result is not None:
            spectrum, gradient, info = result
            e = abs(gradient - gr) / np.max(abs(gr))
            snapshot.update(info, gradient=gradient, s11=spectrum, reference_gradient=gr,
                            frequencies_hz=f, epsilon_per_bin=e, epsilon_band=float(e.max()),
                            epsilon_tm110=float(abs(gradient[tm] - gr[tm]) / abs(gr[tm])))
        exclusive_json(progress / (phase + '.json'), snapshot)
    state = {}
    began = time.perf_counter()
    try:
        with memory_boundary(arm, a.steps, state, checkpoint):
            row = harness.measure_rung(yy, dy[:, :arm['channels']], plan['dt'], f, gr, tm,
                                       a.steps, arm, plan)
        if 'check_memory' in state:
            row.update(check_status='not formed (memory)', check_memory=state['check_memory'],
                       check_formed=False, check_accepts=False)
        row['status'] = 'computed'
    except (MainMemory, MemoryError) as exc:
        row = dict(status='not computed (memory)', memory=state.get('main_memory', dict(cause=str(exc))))
    except Exception as exc:
        if is_memory(exc):
            row = dict(status='not computed (memory)', memory=dict(cause=str(exc)))
        else:
            row = dict(status='computed', failure=f'{type(exc).__name__}: {exc}',
                       epsilon_tm110=math.inf, epsilon_band=math.inf, check_formed=False,
                       check_accepts=False, check_value=math.inf, n_poles=0)
    exclusive_json(progress / 'measured.json', row)
    if noise is not None and arm['family'] == 'noise_matched' and row['status'] == 'computed':
        try:
            row['noise_singular_values'] = [dict(label=label, **noise_singular_ratio(
                noise[:a.steps], yy[:a.steps], plan['dt'], start, arm)) for label, start in
                [('late', round(a.steps * arm['window'])), ('early', round(a.steps * arm['window'] / 2))]]
        except Exception as exc:
            if not is_memory(exc):
                raise
            row['noise_singular_values_status'] = f'not computed (memory): {exc}'
    job_memory = cgroup_memory()
    row.update(job_peak_bytes=None if job_memory is None else job_memory['peak'], steps=a.steps, T_ns=a.steps * plan['dt'] * 1e9, arm=a.arm, settings=arm,
               **provenance, noise=noise_receipt, fits=state.get('fits', []), prediction=prediction,
               job=os.environ.get('JOB_ID'), memory_class=os.environ['MEMORY_CLASS'],
               memory_limit=os.environ['MEMORY_LIMIT'], wall_s=time.perf_counter() - began,
               peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if row['status'] == 'not computed (memory)' and os.environ['MEMORY_LIMIT'] != '192Gi':
        exclusive_json(a.out / 'attempts' / path.name, row)
        return 86
    exclusive_json(path, row)
    if a.mode == 'gate':
        oldpath = a.stored / path.name
        old = json.loads(oldpath.read_text())
        comparison = gate_comparison(old, row, arm)
        ok = comparison['passed']
        exclusive_json(a.gate, dict(**comparison, job=os.environ.get('JOB_ID'),
                                   identity=provenance, stored_sha256=digest(oldpath),
                                   rung_path=str(path.resolve()), rung_sha256=digest(path)))
        if not ok:
            raise RuntimeError('80 dB seed-0 reproduction failed; stop N-3')
    print('RUNG', a.arm, a.steps, row['status'], flush=True)
    return 0


def strict_json(path):
    """Read JSON while refusing nonstandard numeric constants."""
    def refused(value):
        """Reject NaN and infinities rather than accepting Python extensions."""
        raise ValueError('nonstandard JSON constant')
    return json.loads(Path(path).read_text(), parse_constant=refused)


def memory_outcome(a, evidence):
    """Validate and build the same checkpoint outcome for either OOM witness."""
    required = ('job', 'memory_class', 'memory_limit', 'job_peak_bytes', 'cause', 'log_path')
    if any(key not in evidence for key in required) or evidence['cause'] != 'OOMKilled':
        raise ValueError('completed-job OOM evidence is required')
    if evidence['arm'] != a.arm or evidence['steps'] != a.steps:
        raise ValueError('OOM evidence does not describe this rung')
    prediction = require_prediction(a.prediction, arm_table()[a.arm]) if a.steps == LONG_STEPS else None
    context_path = a.out / 'progress' / output_path(a).stem / 'context.json'
    if getattr(a, 'scheduler_json', None) is not None and not context_path.exists():
        raise ValueError('context.json absent for whole-job OOM')
    context = strict_json(context_path) if context_path.exists() else dict(
        evidence.get('identity', {}), context_status='context absent')
    if context_path.exists() and context.get('job') != evidence['job']:
        raise ValueError('OOM evidence names a different job')
    row = dict(context, arm=a.arm, steps=a.steps, status='not computed (memory)', prediction=prediction,
               job=evidence['job'], memory_class=evidence['memory_class'], memory_limit=evidence['memory_limit'],
               memory=evidence, job_peak_bytes=evidence['job_peak_bytes'])
    progress = context_path.parent
    if (progress / 'measured.json').exists():
        row.update(json.loads((progress / 'measured.json').read_text()))
        row['noise_singular_values_status'] = 'not computed (memory)'
    elif not (progress / 'main.json').exists() and (progress / 'early-started.json').exists():
        raise ValueError('main.json absent with early-started.json present')
    elif (progress / 'main.json').exists():
        try:
            snapshot = strict_json(progress / 'main.json')
        except (ValueError, UnicodeError):
            snapshot = None
        if isinstance(snapshot, dict):
            if any(snapshot.get(key) != expected for key, expected in (
                    ('job', evidence['job']), ('arm', a.arm), ('steps', a.steps))):
                raise ValueError('main checkpoint names a different job, arm or steps')
            if all(key in snapshot for key in ('epsilon_tm110', 'epsilon_band')):
                if not (progress / 'early-started.json').exists():
                    raise ValueError('complete main checkpoint without early-started checkpoint')
                row.update(snapshot, status='computed', check_status='not formed (memory)',
                           check_formed=False, check_accepts=False)
    row['job_peak_bytes'] = evidence['job_peak_bytes']
    if context_path.exists() and (row['product_commit'] != harness.RFX_SHA or row['identification_commit'] != IDENT_SHA):
        raise ValueError('OOM evidence has different pinned commits')
    if evidence['memory_limit'] == '192Gi' and evidence['memory_class'] == 'gpu-a6000':
        claim = a.out.parent / 'attempts-192' / output_path(a).stem / 'job.json'
        if a.steps == LONG_STEPS and json.loads(claim.read_text())['job'] != evidence['job']:
            raise ValueError('OOM job differs from the single permitted attempt')
        destination = output_path(a)
    elif row['status'] == 'computed':
        destination = output_path(a)
    else:
        destination = a.out / 'attempts' / output_path(a).name
    for key in ('job_peak_source', 'scheduler_usage_sampled', 'scheduler_usage_note'):
        if key in evidence:
            row[key] = evidence[key]
    return destination, row


def record_memory(a, child_evidence=None):
    """Simulation input or post-processing routine."""
    if getattr(a, 'scheduler_json', None) is not None:
        scheduler = strict_json(a.scheduler_json)
        if len(scheduler.get('runs') or []) != 1 or len(scheduler.get('pods') or []) != 1:
            raise ValueError('whole-job OOM needs exactly one run and exactly one pod')
        run_end = (scheduler.get('runs') or [{}])[-1].get('end_reason')
        pod_end = (scheduler.get('pods') or [{}])[-1].get('end_reason')
        if scheduler.get('oom') is not True or run_end != 'OOMKilled' or pod_end != 'OOMKilled':
            raise ValueError(f'refused end: oom={scheduler.get("oom")} run={run_end} pod={pod_end}')
        sources = {'memory.peak absent': 'no cgroup peak exposed to the job',
                   'memory.peak exists': 'cgroup peak exposed but the whole job was killed before it was read'}
        matches = [line for line in a.log.read_text().splitlines() if line in sources]
        if len(set(matches)) > 1:
            raise ValueError('job log needs an unambiguous memory.peak line')
        env = scheduler['spec']['env']
        evidence = dict(job=scheduler['name'], arm=a.arm, steps=a.steps, cause='OOMKilled',
                        memory_class=env['MEMORY_CLASS'], memory_limit=env['MEMORY_LIMIT'],
                        job_peak_bytes='unreadable', job_peak_source=(sources[matches[0]] if matches else
                            'the job printed no cgroup line; the whole job was killed'),
                        scheduler_json=scheduler, log_path=str(a.log), log_line=matches[0] if matches else None)
        if 'usage' in scheduler:
            evidence.update(scheduler_usage_sampled=scheduler['usage'], scheduler_usage_note='sampled; lower bound of the peak')
    else:
        evidence = dict(child_evidence) if child_evidence is not None else strict_json(a.evidence)
        if not isinstance(evidence.get('job_peak_bytes'), (int, float)) or evidence['job_peak_bytes'] <= 0:
            raise ValueError('child-only OOM evidence needs a measured peak')
    evidence['finalizer_sha256'] = digest(__file__)
    evidence_path = a.out.parent / 'oom-evidence' / f"{a.arm}_{a.steps}_{evidence['job']}.json"
    destination, row = memory_outcome(a, evidence)
    row['finalizer_sha256'] = evidence['finalizer_sha256']
    if destination.exists():
        raise FileExistsError(destination)
    exclusive_json(evidence_path, evidence)
    row['evidence_sha256'] = digest(evidence_path)
    exclusive_json(destination, row)
    try:
        finite = math.isfinite(float(row.get('epsilon_tm110', math.inf)))
    except (TypeError, ValueError):
        finite = False
    print('status', row['status'], 'check_status', row.get('check_status'),
          'epsilon_tm110_finite', finite, 'job_peak_bytes', row['job_peak_bytes'],
          'source', row.get('job_peak_source', 'measured cgroup peak'), flush=True)


def cgroup_memory():
    """Read this job's cgroup v2 OOM counter and peak when exposed."""
    root = Path('/sys/fs/cgroup')
    try:
        values = dict(line.split() for line in (root / 'memory.events').read_text().splitlines())
        return dict(oom_kill=int(values['oom_kill']), peak=int((root / 'memory.peak').read_text()))
    except (OSError, KeyError, ValueError):
        return None


def cgroup_diagnostics():
    """Read diagnostic counters independently, retaining any readable fields."""
    root = Path('/sys/fs/cgroup')
    counters = dict(oom='unreadable', oom_kill='unreadable', peak='unreadable')
    try:
        events = dict(line.split() for line in (root / 'memory.events').read_text().splitlines())
    except (OSError, ValueError):
        events = {}
    for key in ('oom', 'oom_kill'):
        try:
            counters[key] = int(events[key])
        except (KeyError, ValueError):
            pass
    try:
        counters['peak'] = int((root / 'memory.peak').read_text())
    except (OSError, ValueError):
        pass
    return counters


def supervise(a):
    """Run one measuring child and finalize an observed child-only cgroup OOM.

    A whole-job kill needs record-memory after completion. A generic SIGKILL,
    timeout or infrastructure failure never becomes a memory verdict here.
    """
    command = [sys.executable, str(Path(__file__).resolve()), a.child_mode,
               '--arm', a.arm, '--steps', str(a.steps)]
    for key in ('data', 'stored', 'out', 'gate', 'prediction'):
        command.extend(['--' + key, str(getattr(a, key))])
    before_diagnostics = cgroup_diagnostics()
    before = cgroup_memory()
    result = subprocess.run(command, check=False)
    after = cgroup_memory()
    after_diagnostics = cgroup_diagnostics()
    if result.returncode < 0:
        print('child signal', -result.returncode, 'cgroup before', before_diagnostics,
              'after', after_diagnostics, file=sys.stderr, flush=True)
    if result.returncode == -9 and before and after and after['oom_kill'] > before['oom_kill']:
        evidence = dict(arm=a.arm, steps=a.steps, job=os.environ['JOB_ID'],
                        memory_class=os.environ['MEMORY_CLASS'], memory_limit=os.environ['MEMORY_LIMIT'],
                        job_peak_bytes=after['peak'], cause='OOMKilled',
                        log_path=f"{_public_input('n3-rung-input-1')}/{os.environ['JOB_ID']}.log",
                        cgroup_before=before, cgroup_after=after, identity=identity())
        record_memory(a, evidence)
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


def main():
    """Dispatch a single-rung process, OOM finalizer or noncomputing schedule list."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['run', 'gate', 'record-memory', 'list', 'supervise'])
    p.add_argument('--child-mode', choices=['run', 'gate'], default='run')
    p.add_argument('--arm', choices=arm_table())
    p.add_argument('--steps', type=int)
    p.add_argument('--data', type=Path, default=Path(_public_input('n3-rung-input-2')))
    p.add_argument('--stored', type=Path, default=Path(_public_input('n3-rung-input-3')))
    p.add_argument('--out', type=Path, default=Path(_public_input('n3-rung-input-4')))
    p.add_argument('--gate', type=Path, default=Path(_public_input('n3-rung-input-5')))
    p.add_argument('--prediction', type=Path, default=Path(_public_input('n3-rung-input-6')))
    p.add_argument('--evidence', type=Path)
    p.add_argument('--scheduler-json', type=Path)
    p.add_argument('--log', type=Path)
    p.add_argument('--group', choices=['short', 'long', 'all'], default='all')
    a = p.parse_args()
    if a.mode == 'list':
        plan = json.loads((a.data / 'plan.json').read_text())
        for name, arm in arm_table().items():
            if a.arm and a.arm != name:
                continue
            for steps in plan['completed_steps']:
                if a.group == 'short' and steps == LONG_STEPS or a.group == 'long' and steps != LONG_STEPS:
                    continue
                if not (a.stored / f'{name}_rung_{steps}.json').exists() and not (a.out / f'{name}_rung_{steps}.json').exists():
                    print(name, steps)
        return 0
    if a.arm is None or a.steps is None:
        p.error('--arm and --steps are required')
    if a.mode == 'supervise':
        return supervise(a)
    if a.mode == 'record-memory':
        if a.evidence is not None or a.scheduler_json is None or a.log is None:
            p.error('--scheduler-json and --log are required; --evidence is supervisor-only')
        record_memory(a)
        return 0
    try:
        return run(a)
    except MemoryError as exc:
        row = dict(identity(), status='not computed (memory)', arm=a.arm, steps=a.steps,
                   prediction=require_prediction(a.prediction, arm_table()[a.arm]) if a.steps == LONG_STEPS else None,
                   memory=dict(cause=f'MemoryError: {exc}'), job=os.environ.get('JOB_ID'),
                   memory_class=os.environ['MEMORY_CLASS'], memory_limit=os.environ['MEMORY_LIMIT'],
                   peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        destination = output_path(a) if os.environ['MEMORY_LIMIT'] == '192Gi' else a.out / 'attempts' / output_path(a).name
        exclusive_json(destination, row)
        return 86


if __name__ == '__main__':
    sys.exit(main())
