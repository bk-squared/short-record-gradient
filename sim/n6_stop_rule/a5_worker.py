"""A5 CPU entry: unchanged N-6 schedule/refusals, fixed-window A5b candidates."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import resource
import threading
import time

import n6_partb_worker as base


def rss():
    """Read Linux resident bytes; no model or record arrays enter the profiler."""
    fields = Path('/proc/self/statm').read_text().split()
    import os
    return int(fields[1]) * os.sysconf('SC_PAGE_SIZE')


@contextmanager
def window_peaks(windows, dt):
    """Measure each identify call, including nested WE/W2, at 2 ms intervals.

    The kernel's high-water mark is included when it rises during the call.
    Peak RSS is sampled otherwise; method and interval accompany every window.
    """
    rd = base.rule.rd
    names = ('identify', 'early_start_witness', 'two_window_witness')
    originals = {name: getattr(rd, name) for name in names}
    active = ['main']

    def witness(name, stage):
        """Label nested identify windows without altering refusal handling."""
        def call(*args, **kwargs):
            previous, active[0] = active[0], stage
            try:
                return originals[name](*args, **kwargs)
            finally:
                active[0] = previous
        return call

    def identify(*args, **kwargs):
        """Keep exact sample bounds, elapsed time, peak and completion status."""
        import inspect
        bound = inspect.signature(originals['identify']).bind(*args, **kwargs)
        arguments = bound.arguments
        record = dict(stage=active[0], n_start=arguments.get('n_start'),
                      n_stop=arguments.get('n_stop'), dt_s=dt, completed=False,
                      sampling_interval_s=.002, method='sampled RSS plus new kernel high-water mark')
        peak, errors, done = [rss()], [], threading.Event()
        high_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        def monitor():
            """Sample within this allocation's lifetime, including failed calls."""
            while not done.wait(.002):
                try:
                    peak[0] = max(peak[0], rss())
                except Exception as exc:
                    errors.append(exc)
                    return
        thread = threading.Thread(target=monitor)
        thread.start()
        started = time.monotonic()
        try:
            result = originals['identify'](*args, **kwargs)
            record['completed'] = True
            return result
        finally:
            peak[0] = max(peak[0], rss())
            done.set()
            thread.join()
            high_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if high_after > high_before:
                peak[0] = max(peak[0], high_after)
            record.update(peak_rss_bytes=peak[0], wall_s=time.monotonic() - started)
            windows.append(record)
            if errors:
                raise errors[0]
    rd.identify = identify
    rd.early_start_witness = witness('early_start_witness', 'WE')
    rd.two_window_witness = witness('two_window_witness', 'W2')
    try:
        yield
    finally:
        for name, fun in originals.items():
            setattr(rd, name, fun)


def handle(request):
    'Simulation input or numerical reduction.'
    if request.get('scene', 'round28') == 'round28':
        return base.handle(request)
    if request['scene'] != 'round23' or 'candidate_window' not in request:
        raise ValueError('round23 requires its frozen candidate window')
    from a5b_rule import _evaluate
    original = base.rule._evaluate
    windows = []
    def evaluate(*args):
        """Select candidates inside the worker before forming alpha_id or Q."""
        return _evaluate(*args, window=request['candidate_window'])
    base.rule._evaluate = evaluate
    try:
        with window_peaks(windows, request['dt']):
            response = base.handle(request)
    finally:
        base.rule._evaluate = original
    response['identification_windows'] = windows
    response['candidate_window'] = request['candidate_window']
    response['device_kind'] = 'CPU'
    return base.finite_json(response)


def main():
    """Exchange the inherited strict JSON protocol with the GPU driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=Path)
    parser.add_argument('--response', required=True, type=Path)
    args = parser.parse_args()
    args.response.write_text(json.dumps(handle(json.loads(args.request.read_text())), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
