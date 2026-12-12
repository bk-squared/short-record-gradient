"""Sample one unchanged N-3 rung in a fresh process; never run the 131 ns rung."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n3-memory-probe-input-1', 'n3-memory-probe-input-2', 'analysis-revision'])

import argparse
import contextlib
import functools
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time


def proc_memory():
    """Read Linux resident and high-water bytes without importing numerical libraries."""
    fields = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('VmRSS', 'VmHWM'):
            fields[key] = int(value.split()[0]) * 1024
    return fields


class StageSampler:
    'Simulation input or numerical reduction.'

    def __init__(self, path=None, interval=.020):
        self.path = path
        self.interval = interval
        self.rows = []
        self.active = []
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.error = None

    def flush(self):
        'Simulation input or numerical reduction.'
        if self.path is not None:
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.rows, indent=2) + '\n')
            temporary.replace(self.path)

    def sample(self):
        'Simulation input or numerical reduction.'
        with self.lock:
            rss = proc_memory()['VmRSS']
            for row in self.active:
                row['peak_rss_bytes'] = max(row['peak_rss_bytes'], rss)
                row['samples'] += 1
            self.flush()
            return rss

    def loop(self):
        """Take periodic samples until stopped; surface thread failures to the caller."""
        try:
            while not self.stop.wait(self.interval):
                self.sample()
        except BaseException as exc:
            self.error = exc

    def __enter__(self):
        self.thread = threading.Thread(target=self.loop, name='n3-rss-sampler')
        self.thread.start()
        return self

    def __exit__(self, typ, value, traceback):
        self.stop.set()
        self.thread.join()
        if self.error is not None and typ is None:
            raise RuntimeError('RSS sampling failed') from self.error

    @contextlib.contextmanager
    def stage(self, name, **sizes):
        """Record entry/peak/exit RSS and elapsed time, even if the operation raises."""
        with self.lock:
            rss = self.sample()
            row = dict(stage=name, entry_rss_bytes=rss, peak_rss_bytes=rss,
                       exit_rss_bytes=None, wall_s=None, samples=0, sizes=sizes)
            self.rows.append(row)
            self.active.append(row)
            began = time.perf_counter()
            self.flush()
        try:
            yield row
        finally:
            with self.lock:
                row['exit_rss_bytes'] = self.sample()
                row['wall_s'] = time.perf_counter() - began
                self.active.remove(row)
                self.flush()


@contextlib.contextmanager
def patch(module, name, value):
    """Restore each runtime wrapper on both success and failure."""
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield original
    finally:
        setattr(module, name, original)


def file_sha(path):
    """Hash an input without changing it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimates(request):
    """Call the pinned identification archive's own refusal estimator, without fitting.

    A one-byte bound exposes needed_bytes in IdentificationMemoryRefused. No
    estimate formula is reimplemented here; the exact source accompanies results.
    """
    import rfx.ringdown as rd
    _pencil = importlib.import_module('rfx.ringdown._pencil')
    fn = _pencil._check_identification_memory
    rows = []
    for item in request:
        factors, nd = rd.decimation_plan(item['window_samples'], item['dt'], 12e9)
        for rank in (None, item['rank']):
            try:
                returned = fn(item['window_samples'], (nd, 5), r=rank,
                              bound=1., pencil_parameter=.33)
            except _pencil.IdentificationMemoryRefused as exc:
                result = {k: getattr(exc, k) for k in
                          ('stage', 'needed_bytes', 'bound_bytes', 'n_win', 'Nd', 'C', 'L', 'M', 'k', 'r')}
                result['exception'] = str(exc)
            else:
                result = dict(returned=returned)
            rows.append(dict(**item, factors=factors, result=result))
    return dict(function=fn.__module__ + '.' + fn.__name__, source=inspect.getsource(fn), rows=rows)


def instrument(sampler, rd, rj, jax, harness, frequencies, fits):
    """Wrap only functions used by the pinned product's identify and harness fit."""
    stack = contextlib.ExitStack()
    current = {}
    original_fit = harness.fit

    @functools.wraps(original_fit)
    def fitted(y, dy, dt, f, start, arm):
        label = 'late' if start == round(len(y) * arm['window']) else 'early'
        factors, nd = rd.decimation_plan(len(y) - start, dt, 12e9)
        columns = rd._harminv._pencil_columns(nd, rd.PENCIL_PARAMETER)
        sizes = dict(window_samples=len(y)-start, window_start=start,
                     decimation_factors=list(factors), decimated_samples=nd,
                     hankel_shape=[nd-columns, columns*y.shape[1]], channels=y.shape[1],
                     frequencies=len(f), dtype=str(y.dtype), hankel_dtype='complex128',
                     residue_dtype='complex128')
        current.update(label=label, sizes=sizes)
        with sampler.stage(label + '.fit', **sizes) as row:
            answer = original_fit(y, dy, dt, f, start, arm)
            with sampler.lock:
                for observed in sampler.rows:
                    if observed['stage'].startswith(label + '.'):
                        observed['sizes'].update(rank=answer[2]['rank'], poles_kept=answer[2]['n_poles'])
        return answer

    stack.enter_context(patch(harness, 'fit', fitted))
    for module, name, label in ((rd, '_decimate', 'decimation'),
                                (rd, '_pencil', 'hankel_svd_pencil'),
                                (rd, '_fit_residues', 'residue_fit'),
                                (rj, 'host_poles', 'host_poles'),
                                (jax, 'jvp', 'completion_jvp'),
                                (rd, 'identify', 'identify')):
        original = getattr(module, name)

        def wrapped(*args, _fn=original, _label=label, **kwargs):
            sizes = dict(current['sizes'])
            if _label == 'residue_fit':
                sizes.update(residue_samples=len(args[0]), residue_poles=len(args[1]))
            with sampler.stage(current['label'] + '.' + _label, **sizes) as row:
                result = _fn(*args, **kwargs)
                if _label in ('completion_jvp', 'host_poles'):
                    jax.block_until_ready(result)
                with sampler.lock:
                    if _label == 'hankel_svd_pencil':
                        current['sizes']['rank'] = int(result[1])
                        row['sizes']['rank'] = int(result[1])
                    elif _label == 'identify':
                        current['sizes'].update(rank=int(result.rank), poles_kept=len(result.s))
                        row['sizes'].update(current['sizes'])
                        fits[current['label']] = dict(current['sizes'])
                return result

        stack.enter_context(patch(module, name, wrapped))
    witness = rd.gradient_witness

    def witnessed(*args, **kwargs):
        with sampler.stage('witness', frequencies=len(frequencies), channels=5,
                           dtype=str(args[0].dtype), fits=fits):
            return witness(*args, **kwargs)

    stack.enter_context(patch(rd, 'gradient_witness', witnessed))
    return stack


def probe(a):
    """Reproduce exactly one saved noise arm rung and retain measurements before comparison."""
    import numpy as np
    import jax
    from rfx import _ringdown_jax as rj
    import rfx.ringdown as rd
    import n3_arms as harness

    jax.config.update('jax_enable_x64', True)
    a.out.mkdir(parents=True, exist_ok=False)
    fits = {}
    with StageSampler(a.out/'stages.json') as sampler:
        with sampler.stage('load_inputs'):
            plan, y, dy, f, tm = harness.read_input(a.data)
            with np.load(a.results/'direct_reference.npz') as z:
                gr = z['gradient']
                if not np.array_equal(z['frequencies_hz'], f):
                    raise ValueError('reference cache bins differ')
            saved_path = a.results/f'noise_80_seed0_rung_{a.steps}.json'
            saved = json.loads(saved_path.read_text())
            arm = next(v for v in harness.arms() if v['name'] == 'noise_80_seed0')
            if saved['settings'] != arm or saved['product_commit'] != harness.RFX_SHA:
                raise ValueError('stored rung settings or product differ')
        with sampler.stage('full_length_noise', samples=len(y), channels=y.shape[1], dtype=str(y.dtype)):
            sigma = np.sqrt(np.mean(y[round(27578/2):27578]**2, axis=0))*10**(-arm['snr']/20)
            noise = np.random.default_rng(arm['seed']).normal(size=y.shape)
            noise_sha = hashlib.sha256(memoryview(noise)).hexdigest()
            yy = y + noise*sigma
            del noise
        with instrument(sampler, rd, rj, jax, harness, f, fits):
            row = harness.measure_rung(yy, dy, plan['dt'], f, gr, tm, a.steps, arm, plan)
    harness.write(a.out/'rung.json', row)
    fields = ('epsilon_tm110', 'rank', 'n_poles', 'early_n_poles')
    comparisons = {key: dict(computed=row.get(key), stored=saved[key],
                            difference=None if key not in row else float(row[key])-float(saved[key]),
                            equal=row.get(key) == saved[key]) for key in fields}
    request = [dict(label=label, steps=a.steps, window_samples=sizes['window_samples'],
                    dt=plan['dt'], rank=sizes['rank'], rank_source='measured product identification')
               for label, sizes in fits.items()]
    request += [dict(label=label, steps=137889, window_samples=137889-round(137889*part),
                     dt=plan['dt'], rank=rank, rank_source='supplied estimate; not run')
                for label, part, rank in [('late', .5, 2150), ('early', .25, 2700)]]
    env = dict(os.environ, PYTHONPATH=os.environ['N9_IDENT_PYTHONPATH'])
    estimated = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--estimate'],
                               input=json.dumps(request), text=True, capture_output=True, env=env, check=True)
    estimate = json.loads(estimated.stdout)
    end_memory = proc_memory()
    end_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    receipt = dict(steps=a.steps, job=os.environ['JOB_ID'], memory_limit=os.environ['MEMORY_LIMIT'],
                   analysis_commit=_public_input('analysis-revision'),
                   probe_sha256=file_sha(Path(__file__)), product_commit=harness.RFX_SHA,
                   identification_commit='b56d5abaa74c4f97631d8c51a87033ee6aa3ad94',
                   stored_path=str(saved_path), stored_sha256=file_sha(saved_path),
                   direct_reference_sha256=file_sha(a.results/'direct_reference.npz'),
                   plan_sha256=file_sha(a.data/'plan.json'), reference_shape=list(y.shape),
                   sigma_sha256=hashlib.sha256(sigma.tobytes()).hexdigest(), noise_sha256=noise_sha,
                   fits=fits, comparison=comparisons,
                   largest_abs_difference=max((abs(v['difference']) for v in comparisons.values()
                                               if v['difference'] is not None), default=None),
                   ru_maxrss_bytes=end_maxrss, **end_memory, estimator=estimate,
                   verdict='')
    harness.write(a.out/'receipt.json', receipt)
    print(json.dumps(dict(steps=a.steps, comparison=comparisons, ru_maxrss_bytes=end_maxrss,
                          **end_memory)), flush=True)
    if set(fits) != {'late', 'early'} or not all(v['equal'] for v in comparisons.values()):
        raise RuntimeError('stored rung reproduction differs; measurements retained; stop N-3')


def main():
    """Dispatch an estimator-only child, an import smoke, or one permitted rung."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--estimate', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--steps', type=int, choices=(27578, 55156))
    p.add_argument('--data', type=Path, default=None)
    p.add_argument('--results', type=Path, default=None)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.estimate:
        print(json.dumps(estimates(json.load(sys.stdin))))
    elif a.smoke:
        import jax
        import n3_arms
        import rfx.ringdown as rd
        from rfx import _ringdown_jax as rj
        for name in ('identify', '_decimate', '_pencil', '_fit_residues', 'gradient_witness'):
            if not callable(getattr(rd, name)):
                raise TypeError(name)
        if not callable(rj.host_poles) or not callable(rj.completion) or not callable(jax.jvp):
            raise TypeError('completion entry points')
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--estimate'],
                       input='[]', text=True, check=True,
                       env=dict(os.environ, PYTHONPATH=os.environ['N9_IDENT_PYTHONPATH']))
        print('SMOKE imports and wrapper entry points ready; no rung run', flush=True)
    elif a.steps is None or a.out is None:
        p.error('--steps and --out are required for a rung')
    else:
        a.data = a.data or Path(_public_input('n3-memory-probe-input-1'))
        a.results = a.results or Path(_public_input('n3-memory-probe-input-2'))
        probe(a)


if __name__ == '__main__':
    main()
