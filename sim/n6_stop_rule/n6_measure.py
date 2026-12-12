'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import csv
import inspect
import json
import math
from pathlib import Path

import numpy as np

import n6_replay as replay
from rfx.measurement.ringdown_tail import plain_dft
from rfx.ringdown._pencil import IdentificationMemoryRefused

rd = replay.rule.rd
BASEBAND_MAX = 0.4e9
BASEBAND_OFFSET = 0.2e9


def memory_estimate(n, channels, dt, frequency):
    'Numerical simulation or post-processing.'
    _, decimated = rd.decimation_plan(n, dt, frequency)
    estimates = {}
    for rank in (None, 40):
        try:
            rd._check_identification_memory(n, (decimated, channels), r=rank,
                                            bound=1., pencil_parameter=rd.PENCIL_PARAMETER)
            needed = 0
        except IdentificationMemoryRefused as error:
            needed = int(error.needed_bytes)
        estimates[str(rank)] = needed
    return dict(needed_bytes=max(estimates.values()), by_rank=estimates,
                samples=n, decimated_samples=decimated, channels=channels,
                dt_s=dt, freq_max_hz=frequency)


def observable_magnitude(stored, n):
    """Apply the unchanged loader observable to the rectangular record DFT."""
    if n > len(stored.record):
        return dict(requested_samples=n, available=False, magnitude=None)
    spectra = plain_dft(stored.record[:n, stored.channels.indices], stored.dt, [stored.frequency])
    value = stored.channels.observable(spectra)
    return dict(requested_samples=n, available=True, magnitude=float(np.abs(value).item()))


def measure(stored):
    """Measure metadata, three prefix observables, and twelve allocation windows."""
    spec = rd.RingdownSpec()
    first_raw = rd._first_check_record(math.ceil(stored.source_end / stored.dt),
                                       spec.window_start, rd.STOP_CHUNK)
    first = math.ceil(first_raw / rd.STOP_CHUNK) * rd.STOP_CHUNK
    stop = math.ceil(6.64 / stored.alpha / stored.dt)
    lengths = dict(n_1=first, n_stop=stop, full=len(stored.record))
    metadata_file = stored.path / ('meta.json' if stored.provenance['loader'] == 'load_n1' else 'reference.json')
    sources = dict(f_read=stored.provenance['frequency_key'],
                   dt=(str(stored.path / 'reference.npz') + ':t[1]-t[0]' if stored.provenance['loader'] == 'load_n1'
                       else str(metadata_file) + ':dt_s'),
                   source_end=dict(file=stored.provenance['source_end_file'], key=stored.provenance['source_end_key'],
                                   time_origin_s=stored.provenance['time_origin_s']),
                   channels=str(stored.path / 'reference.npz') + ':y.shape[1]',
                   record_length=str(stored.path / 'reference.npz') + ':len(y)',
                   n_1='n6_rule.replay: ceil(_first_check_record(ceil(source_end/dt), window_start, STOP_CHUNK)/STOP_CHUNK)*STOP_CHUNK',
                   n_stop=dict(formula='ceil(6.64 / alpha_reference / dt)', alpha=stored.alpha_source),
                   observable='n6_replay.' + stored.provenance['loader'] + ':Channels.observable; rfx plain_dft')
    estimates = []
    for label in ('n_1', 'n_stop'):
        n = lengths[label]
        for window, start in (('identification', round(spec.window_start * n)),
                              ('WE', round(spec.window_start * n / 2))):
            for route, fmax in (('staged', 12e9), ('read', stored.frequency), ('baseband', BASEBAND_MAX)):
                estimates.append(dict(length=label, n_record=n, window=window, start=start, stop=n,
                                      route=route, mixer_hz=stored.frequency - BASEBAND_OFFSET if route == 'baseband' else 0.,
                                      **memory_estimate(n - start, len(stored.channels.indices), stored.dt, fmax)))
    return dict(f_read_hz=stored.frequency, dt_s=stored.dt, source_end_s=stored.source_end,
                channel_count=len(stored.channels.indices), record_samples=len(stored.record),
                record_length_s=len(stored.record) * stored.dt, first_unrounded_samples=first_raw,
                alpha_reference_per_s=stored.alpha, **lengths, sources=sources,
                units=(dict(observable='dt-weighted DFT of Meep field times trace_scale',
                            magnitude='Meep arbitrary field unit * second * trace_scale')
                       if stored.provenance['loader'] == 'load_n1' and stored.meta['case'] == 3
                       else dict(observable='S parameter', magnitude='dimensionless')),
                observables={key: observable_magnitude(stored, n) for key, n in lengths.items()},
                memory=estimates)


def synthetic_record(poles):
    """Build distinct channel residues at 6 GHz with decimating windows."""
    dt, frequency, alpha = 1e-12, 6e9, 2e7
    t = np.arange(120000) * dt
    envelope = np.exp(-alpha * t)
    series = np.column_stack((envelope * np.cos(2 * np.pi * frequency * t),
                              .003 * envelope * np.sin(2 * np.pi * frequency * t)))
    if poles == 2:
        fast = np.exp(-6e7 * t)
        series[:, 0] += .3 * fast * np.cos(2 * np.pi * 6.1e9 * t + .2)
        series[:, 1] -= .0004 * fast * np.sin(2 * np.pi * 6.1e9 * t + .1)
    return series, dt, frequency, alpha


def model_details(model):
    """Retain realized preprocessing and the transition-band guard count."""
    return dict(D=int(model.D), decimation_factors=list(model.factors),
                n_guard_dropped=int(model.n_guard_dropped))


def window_plan(n, dt, fmax):
    """Read the pinned planner without allocating an identification matrix."""
    factors, kept = rd.decimation_plan(n, dt, fmax)
    return dict(samples=n, decimated_samples=kept, decimation_factors=list(factors),
                D=math.prod(factors))


def quotient(spectra):
    """Read an S quotient from V and I spectra with fixed 50-ohm impedance."""
    return (spectra[:, 0] - 50 * spectra[:, 1]) / (spectra[:, 0] + 50 * spectra[:, 1])


def attempt(function):
    """Record acceptance or a named refusal without substituting another route."""
    try:
        return dict(accepted=True, **function())
    except Exception as error:
        return dict(accepted=False, error_type=type(error).__name__, reason=str(error))


def synthetic_measurements():
    """Measure identifier and witness feasibility on constructed records only."""
    results = []
    spec = rd.RingdownSpec()
    for count in (1, 2):
        real, dt, frequency, alpha = synthetic_record(count)
        centre = frequency - BASEBAND_OFFSET
        mixed = real * np.exp(-2j * np.pi * centre * np.arange(len(real)) * dt)[:, None]
        for route, series, read, fmax, shift in (
                ('real', real, frequency, frequency, 0.),
                ('baseband', mixed, frequency - centre, BASEBAND_MAX, centre)):
            n = len(series)
            start = round(spec.window_start * n)
            def identify():
                """Report all poles shifted to the original frequency coordinates."""
                model = rd.identify(series, dt, start, n, freq_max=fmax)
                poles = [dict(f_hz=float(p.f_hz + shift), alpha_per_s=float(p.decay_per_s)) for p in model.poles()]
                candidates = [p['alpha_per_s'] for p in poles if p['alpha_per_s'] > 0 and
                              abs(p['f_hz'] - frequency) <= 5 * p['alpha_per_s'] / (2 * np.pi)]
                return dict(alpha_id=min(candidates, default=None), poles=poles, **model_details(model))
            def identify_observable():
                """Probe the observable keyword explicitly, including unsupported signatures."""
                rd.identify(series, dt, start, n, freq_max=fmax, observable=quotient)
                return {}
            row = dict(pole_count=count, route=route, complex_record=bool(np.iscomplexobj(series)),
                       alpha_reference_per_s=alpha, f_read_hz=read, freq_max_hz=fmax, mixer_hz=shift,
                       witness_tol=spec.witness_tol,
                       plans={name: window_plan(stop - begin, dt, fmax) for name, begin, stop in (
                           ('identification', start, n), ('WE', round(spec.window_start * n / 2), n),
                           ('W2_short', start, round(spec.split * n)))},
                       identify=attempt(identify),
                       identify_with_observable=attempt(identify_observable))
            for name, function, window in (('WE', rd.early_start_witness, spec.window_start),
                                            ('W2', rd.two_window_witness, start)):
                def witness():
                    """Retain the absolute witness and its comparison with the pinned tolerance."""
                    result = function(series, dt, [read], n, window, freq_max=fmax, observable=quotient)
                    value = float(result.value)
                    return dict(value=value if math.isfinite(value) else None, finite=math.isfinite(value),
                                passed=math.isfinite(value) and value <= spec.witness_tol,
                                models=({'WE': model_details(result.model_long)} if name == 'WE' else
                                        {'identification': model_details(result.model),
                                         'W2_short': model_details(result.model_short)}))
                row[name] = attempt(witness)
            results.append(row)
    return results


def write_outputs(out, records):
    """Persist record and memory rows before synthetic identification starts."""
    result = dict(rfx_commit=replay.rule.RFX_COMMIT, records=records,
                  estimator_source='n12_alpha_from_record/n12_alpha.py:memory_need',
                  identify_signature=str(inspect.signature(rd.identify)))
    (out / 'n6_measure.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    fields = ['kind', 'record', 'route', 'length', 'window', 'details']
    with (out / 'n6_measure.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow(dict(kind='record', record=row['record'], details=json.dumps({k:v for k,v in row.items() if k != 'memory'})))
            for estimate in row['memory']:
                writer.writerow(dict(kind='memory', record=row['record'], route=estimate['route'],
                                     length=estimate['length'], window=estimate['window'], details=json.dumps(estimate)))


def write_synthetic(out):
    """Keep synthetic results or an unexpected error separate from record output."""
    result = attempt(lambda: dict(synthetic=synthetic_measurements()))
    (out / 'n6_synthetic.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def main():
    """Read the eight unchanged loaders; identify synthetic inputs only."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', type=Path, default=Path('/work'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    replay.rule._check_rfx()
    rows = []
    for name, layout, relative in replay.RECORDS:
        stored = (replay.load_n1 if layout == 'n1' else replay.load_n8)(args.work_root / relative)
        rows.append(dict(record=name, **measure(stored)))
        print(f'N6_MEASURE_COMPLETE {name}', flush=True)
        del stored
    write_outputs(args.out, rows)
    write_synthetic(args.out)


if __name__ == '__main__':
    main()
