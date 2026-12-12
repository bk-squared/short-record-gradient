'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import n6_rule as rule


H_CONVENTION = 'exp(+j*pi*f_original*dt)'


@contextmanager
def record_refusals(refusals):
    """Observe swallowed witness refusals while leaving the replay module intact."""
    originals = {name: getattr(rule.rd, name) for name in ('identify', 'early_start_witness', 'two_window_witness')}
    active = ['main']
    def wrapped(name, stage):
        """Attach the active window and preserve each allocation's exact bytes."""
        def call(*args, **kwargs):
            previous = active[0]
            if stage != 'main':
                active[0] = stage
            try:
                return originals[name](*args, **kwargs)
            except rule.IdentificationMemoryRefused as exc:
                detail = dict(kind='identification memory', stage=active[0],
                              allocation_stage=exc.stage, needed_bytes=exc.needed_bytes,
                              bound_bytes=exc.bound_bytes)
                if detail not in refusals:
                    refusals.append(detail)
                raise
            except rule.RfxRefusal as exc:
                if active[0] != 'W2':
                    raise
                raise ValueError(str(exc)) from exc
            finally:
                active[0] = previous
        return call
    try:
        for name, stage in (('identify', 'main'), ('early_start_witness', 'WE'), ('two_window_witness', 'W2')):
            setattr(rule.rd, name, wrapped(name, stage))
        yield
    finally:
        for name, original in originals.items():
            setattr(rule.rd, name, original)


def finite_json(value):
    """Convert dataclasses' arrays, poles and unavailable floats to strict JSON."""
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if hasattr(value, '_asdict'):
        return finite_json(value._asdict())
    if isinstance(value, (tuple, list, np.ndarray)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def observable(frequencies, dt, convention=H_CONVENTION):
    """Map completed V1,I1,V2,I2 spectra to S21 on the original read bins."""
    if convention != H_CONVENTION:
        raise ValueError('unknown H convention')
    h = np.exp(1j * np.pi * np.asarray(frequencies) * dt)
    def s21(spectra):
        """Apply the port's 50 ohm quotient after spectral completion."""
        return (spectra[:, 2] - 50 * spectra[:, 3] * h) / (spectra[:, 0] + 50 * spectra[:, 1] * h)
    return s21


def schedule(request):
    """Rebuild the native schedule from every earlier evaluation-zero check."""
    dt = request['dt']
    spec = rule.rd.RingdownSpec()
    first = max(rule.rd._first_check_record(math.ceil(request['source_end'] / dt),
                                            spec.window_start, rule.rd.STOP_CHUNK),
                math.ceil(1 / (request['start_alpha'] * dt) / rule.rd.STOP_CHUNK) * rule.rd.STOP_CHUNK)
    native = rule.rd._StopSchedule(first)
    for check in request.get('prior_checks', []):
        alpha = check['alpha_id']
        native.record(check['n_record'], check['record_s'], dict(
            sources_off=True, we=math.nan if check['witness_value'] is None else check['witness_value'],
            we_ok=check['witness_pass'], tau_own_s=math.nan if alpha is None else 1 / alpha), 0.)
    return native


def handle(request):
    """Return one Check, native schedule progress and independently measured RSS."""
    started = time.monotonic()
    rule._check_rfx()
    native = schedule(request) if request.get('evaluation', 0) == 0 else None
    chunk = rule.rd.STOP_CHUNK
    if request['operation'] == 'plan':
        return dict(next_n=math.ceil(native.next / chunk) * chunk if native is not None else None,
                    length_s=rule.next_length(request.get('previous_alpha_id'),
                        recent_alpha_ids=request.get('recent_alpha_ids', []),
                        start_alpha=request['start_alpha']))
    bound = request['memory_bound_bytes']
    if isinstance(bound, bool) or not math.isfinite(bound) or bound <= 0:
        raise ValueError('positive identification memory bound required')
    series = np.load(request['channels_file'], allow_pickle=False)
    n, dt = request['n'], request['dt']
    if (series.shape != (n, 7) or series.dtype != np.float64 or not np.all(np.isfinite(series))
            or n <= 0 or not math.isfinite(dt) or dt <= 0):
        raise ValueError('expected n by seven finite float64 channels and positive dt')
    frequencies = np.asarray(request['frequencies'])
    mixer = rule.mixer_for_read_frequencies(frequencies)
    if request['mixer_hz'] != mixer:
        raise ValueError('mixer differs from the three-bin definition')
    channels = rule.Channels(tuple(range(7)), observable(frequencies, dt, request['h_convention']),
                             mixer_hz=mixer)
    spec = rule.rd.RingdownSpec()
    old = rule.rd.IDENTIFY_MEMORY_BOUND_BYTES
    refusals = []
    try:
        rule.rd.IDENTIFY_MEMORY_BOUND_BYTES = bound
        try:
            with record_refusals(refusals):
                alpha, poles, name, value, window, note, raw, peak = rule._evaluate(
                    series, dt, frequencies, n, request['source_end'], channels, spec)
        except rule.IdentificationMemoryRefused as exc:
            alpha, poles, name, value, window, note, raw, peak = (
                None, (), 'WE', math.nan, None, rule._memory_note(exc), math.nan, None)
    finally:
        rule.rd.IDENTIFY_MEMORY_BOUND_BYTES = old
    passed = alpha is not None and math.isfinite(value) and value <= spec.witness_tol
    progress = (native.record(n, n * dt, dict(sources_off=True, we=value, we_ok=passed,
                             tau_own_s=math.nan if alpha is None else 1 / alpha), 0.) if native is not None else None)
    consecutive = progress.consecutive if progress is not None else None
    check = rule.Check(request['phase'], n, n * dt, (round(spec.window_start * n) * dt, n * dt),
                       window, alpha, name, value, passed, poles, consecutive, note, raw, peak)
    return finite_json(dict(check=asdict(check), memory_refusal=refusals[0] if refusals else None,
        memory_refusals=refusals, memory_bound_bytes=bound,
        next_n=math.ceil(native.next / chunk) * chunk if native is not None else None, consecutive=consecutive,
        identification_s=time.monotonic() - started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))


def main():
    """Exchange strict JSON and a non-pickled channel file with the GPU process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--response', type=Path, required=True)
    args = parser.parse_args()
    response = handle(json.loads(args.request.read_text()))
    args.response.write_text(json.dumps(response, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
