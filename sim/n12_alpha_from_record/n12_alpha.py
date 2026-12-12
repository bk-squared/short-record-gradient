'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from n12_records import load_all, read_json, digest
from native_stops.n1_analyse import write

EMPTY_NOTE = ''
RUNGS = (1., 1.5, 2., 3., 4., 5., 6.)
UNAVAILABLE = 'alpha not available'


def quantities(epsilon_g, alpha_ref, alpha_T, T):
    'Numerical simulation or post-processing.'
    x, xt = alpha_ref*T, alpha_T*T
    lr, lt = np.log1p(x)-x, np.log1p(xt)-xt
    rr, rt = epsilon_g/np.exp(lr), epsilon_g/np.exp(lt)
    relative = alpha_T/alpha_ref-1
    return dict(alpha_relative_error=relative, estimate_ref=float(np.exp(lr)),
                estimate_record=float(np.exp(lt)), ratio_ref=rr, ratio_record=rt,
                pc_measured_log_change=float(np.log(rt/rr)),
                pc_first_order=x*x/(1+x)*relative, pc_exact_log_change=float(lr-lt))


def indicator(alpha_long, alpha_short):
    """Availability is fixed by the 0.25 percent selected-alpha difference."""
    difference = abs(alpha_short/alpha_long-1)
    return dict(status='available' if difference <= .0025 else UNAVAILABLE,
                alpha_long=alpha_long, alpha_short=alpha_short,
                alpha_window_relative_difference=difference)


def select(model, frequency, T, centre=0., alpha_ref=None):
    """Select the largest-amplitude passive pole inside +/-1/T, without alpha_ref."""
    s = np.asarray(model.s) + 2j*np.pi*centre
    frequency_hz = s.imag/(2*np.pi)
    inside = np.flatnonzero(abs(frequency_hz-frequency) <= 1/T)
    candidates = inside[s[inside].real < 0]
    if not len(candidates):
        raise ValueError('no decaying pole inside selection interval')
    amplitude = np.asarray(model.amplitude)
    k = int(candidates[np.argmax(amplitude[candidates])])
    def pole(j):
        return dict(index=int(j), frequency_hz=float(frequency_hz[j]),
                    alpha_per_s=float(-s[j].real), amplitude=float(amplitude[j]))
    nearest = int(candidates[np.argmin(abs(frequency_hz[candidates]-frequency))])
    result = dict(selected=pole(k), interval_hz=[frequency-1/T, frequency+1/T],
                  other_poles_in_interval=[pole(int(j)) for j in inside if j != k],
                  reference_frequency_nearest_index=nearest, matches_reference_frequency_pole=k == nearest,
                  rank=int(model.rank), natural_rank=int(np.sum(np.asarray(model.singular_values) > 1e-6*model.singular_values[0])),
                  decimation_factors=list(model.factors), singular_values=model.singular_values,
                  all_poles=[pole(j) for j in range(len(s))])
    if alpha_ref is not None:
        result['selected_alpha_relative_to_reference'] = float(-s[k].real/alpha_ref-1)
    return result


@contextmanager
def identification_settings(rd):
    'Numerical simulation or post-processing.'
    from rfx.measurement.matrix_pencil import _pencil
    previous, bound = rd._pencil, rd.IDENTIFY_MEMORY_BOUND_BYTES
    def capped(y, sv_rel, unit_tol):
        """Keep the 1e-6 cut, with no more than forty singular directions."""
        return _pencil(y, sv_rel, unit_tol, pencil_parameter=rd.PENCIL_PARAMETER, max_rank=40)
    rd._pencil = capped
    rd.IDENTIFY_MEMORY_BOUND_BYTES = 100*2**30
    try:
        yield
    finally:
        rd._pencil, rd.IDENTIFY_MEMORY_BOUND_BYTES = previous, bound


def memory_need(rd, n, channels, dt, fmax):
    """Read both allocation estimates before a window is identified."""
    from rfx.ringdown._pencil import IdentificationMemoryRefused
    _, nd = rd.decimation_plan(n, dt, fmax)
    needs = []
    for rank in (None, 40):
        try:
            rd._check_identification_memory(n, (nd, channels), r=rank, bound=1., pencil_parameter=rd.PENCIL_PARAMETER)
            needs.append(0)
        except IdentificationMemoryRefused as error:
            needs.append(int(error.needed_bytes))
    return max(needs)


def container_memory_limit(paths=None):
    """Read a finite cgroup v2 or v1 memory limit, refusing unknown limits."""
    paths = paths if paths is not None else (
        Path('/sys/fs/cgroup/memory.max'),
        Path('/sys/fs/cgroup/memory/memory.limit_in_bytes'),
        Path('/sys/fs/cgroup/memory.limit_in_bytes'))
    for path in paths:
        try:
            limit = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
        if 0 < limit < 2**60:
            return limit
    raise ValueError('no finite container memory limit readable')


def memory_preflight(records, rd):
    """Check every actual rung against the container before any identification."""
    limit = container_memory_limit()
    gradients = {}
    for name, record in records.items():
        largest, largest_rung = -1, None
        gradients[name] = {}
        for x in RUNGS:
            started = time.monotonic()
            gradient = record.gradient(x/record.alpha_ref)
            gradients[name][x] = (gradient, time.monotonic()-started)
            T = gradient[2]
            n = int(np.ceil((T-record.origin)/record.dt-1e-9))
            need = memory_need(rd, n-int(n/3), record.y.shape[1], record.dt, 12e9)
            if need >= rd.IDENTIFY_MEMORY_BOUND_BYTES:
                continue
            if need > largest:
                largest, largest_rung = need, x
        required = largest + 4*2**30
        if required > limit:
            raise ValueError(f'{name} rung {largest_rung}: estimated memory {largest} bytes '
                             f'+ 4 GiB = {required} bytes exceeds container limit {limit} bytes')
    return gradients


def fit_windows(y, dt, origin, T, frequency, *, rd=None, route='default', start_fraction=.5, alpha_ref=None):
    """Use two_window_witness's two models on the actual half and 0.9T windows."""
    if rd is None:
        import rfx.ringdown as rd
    centre = frequency-.2e9 if route == 'baseband' else 0.
    fmax = .4e9 if route == 'baseband' else 12e9
    n = int(np.ceil((T-origin)/dt-1e-9))
    lo = int(np.ceil((start_fraction*T-origin)/dt-1e-9))
    split = int(np.ceil((.9*T-origin)/dt-1e-9))
    if not 0 <= lo < split < n <= len(y):
        return dict(status=UNAVAILABLE, reason='identification window outside record', interval_hz=[frequency-1/T, frequency+1/T])
    details = dict(route=route, window_indices=[lo, n], short_window_indices=[lo, split],
                   window_s=[origin+lo*dt, origin+n*dt], short_window_s=[origin+lo*dt, origin+split*dt],
                   interval_hz=[frequency-1/T, frequency+1/T])
    try:
        need = memory_need(rd, n-lo, y.shape[1], dt, fmax)
        details['estimated_memory_bytes'] = need
        if need > rd.IDENTIFY_MEMORY_BOUND_BYTES:
            raise MemoryError(f'identification needs {need} bytes')
        yy = np.asarray(y[:n], float)
        if centre:
            yy = yy*np.exp(-2j*np.pi*centre*(origin+np.arange(n)*dt))[:, None]
        witness = rd.two_window_witness(yy, dt, [frequency-centre], n, lo,
                                        freq_max=fmax, sv_rel=1e-6, split=split/n)
        full = select(witness.model, frequency, T, centre, alpha_ref)
        short = select(witness.model_short, frequency, T, centre, alpha_ref)
        details.update(indicator(full['selected']['alpha_per_s'], short['selected']['alpha_per_s']),
                       full=full, short=short, completion_witness_value=witness.value)
    except (ValueError, RuntimeError, ArithmeticError, MemoryError, np.linalg.LinAlgError) as error:
        details.update(status=UNAVAILABLE, reason=f'{type(error).__name__}: {error}')
    return details


def same_data_check(record, rd):
    """Qualify baseband on a reference subwindow fitting the default memory bound."""
    lo = int(np.ceil((record.source_end+2/record.alpha_ref-record.origin)/record.dt))
    width = 1.2/record.alpha_ref
    while True:
        hi = int(np.ceil((record.source_end+2/record.alpha_ref+width-record.origin)/record.dt))
        if hi > len(record.y):
            return dict(passed=False, reason='same-data reference window outside record')
        if memory_need(rd, hi-lo, record.y.shape[1], record.dt, 12e9) < rd.IDENTIFY_MEMORY_BOUND_BYTES:
            break
        width /= 2
        if width*record.alpha_ref < .01:
            return dict(passed=False, reason='cannot form same-data memory check')
    fits = []
    for centre, fmax in ((0., 12e9), (record.frequency-.2e9, .4e9)):
        win = np.asarray(record.y[lo:hi], float)
        if centre:
            win = win*np.exp(-2j*np.pi*centre*record.t[lo:hi])[:, None]
        model = rd.identify(win, record.dt, 0, len(win), freq_max=fmax, sv_rel=1e-6)
        fits.append(select(model, record.frequency, hi*record.dt+record.origin, centre, record.alpha_ref))
    a, b = [f['selected'] for f in fits]
    da = abs(b['alpha_per_s']/a['alpha_per_s']-1)
    df = abs(b['frequency_hz']/a['frequency_hz']-1)
    return dict(passed=da <= 1e-4 and df <= 1e-6, alpha_relative=da, frequency_relative=df,
                window_indices=[lo, hi], default=fits[0], baseband=fits[1])


def comparator(config, out):
    """Finish every frozen-rung comparison before any record-alpha identification."""
    result = dict(structures={}, verdict=EMPTY_NOTE)
    for name, loader in load_all(config):
        try:
            record = loader()
            tolerance = .001 if name.startswith('rfx') else .02
            rows = []
            for frozen in record.frozen:
                gt, gr, T = record.gradient(frozen['T_s'])
                error = float(abs(gt-gr)/abs(gr))
                estimate = (1+frozen['x'])*np.exp(-frozen['x'])
                ratio = error/estimate
                stored = frozen['epsilon_g']/estimate
                rows.append(dict(frozen, actual_T_s=T, gradient=gt, gradient_reference=gr,
                                 recomputed_epsilon_g=error, ratio_ref=float(ratio), manuscript_ratio=float(stored),
                                 difference=float(ratio-stored), passed=bool(abs(ratio-stored) <= tolerance)))
            result['structures'][name] = dict(passed=bool(rows and all(r['passed'] for r in rows)),
                tolerance=tolerance, rows=rows, fingerprints=record.fingerprints(),
                channels=record.channels, convention=record.convention, time_origin_s=record.origin,
                source_end_s=record.source_end, reference_frequency_hz=record.frequency,
                alpha_ref_per_s=record.alpha_ref, floor=record.floor)
        except (OSError, ValueError, KeyError, ArithmeticError) as error:
            result['structures'][name] = dict(passed=False, reason=f'{type(error).__name__}: {error}')
        write(out/'comparator.json', result)
    return result


def output_name(structures):
    """Keep the original name for full runs and isolate selected runs."""
    return 'alpha' if structures is None else 'alpha-' + '+'.join(structures)


def provenance(comparator_path):
    """Bind shards to the source commit and comparator bytes."""
    commit = os.environ.get('N12_SOURCE_COMMIT')
    if commit is None:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    return dict(source_commit=commit, comparator_sha256=digest(comparator_path))


def merge(out, comparator_path=None):
    """Refuse missing, repeated or inconsistent structures before writing."""
    comparator_path = comparator_path or out/'comparator.json'
    admitted = read_json(comparator_path)['structures']
    expected = {name for name, entry in admitted.items() if entry.get('passed', False)}
    result = dict(structures={}, verdict=EMPTY_NOTE,
                  optional_higher_modes='P-b only; no N-9 centre-2 formed-record input supplied')
    witness = None
    for path in sorted(out.glob('alpha-*.json')):
        if path.name.endswith('_usage.json'):
            continue
        shard = read_json(path)
        current = shard['provenance']
        if current['comparator_sha256'] != digest(comparator_path):
            raise ValueError('comparator sha256 mismatch')
        if witness is not None and current != witness:
            raise ValueError('source commit or comparator mismatch')
        witness = current
        for name, entry in shard['structures'].items():
            if name not in expected:
                raise ValueError(f'non-admitted structure: {name}')
            if name in result['structures']:
                raise ValueError(f'duplicate structure: {name}')
            if entry.get('fingerprints') != admitted[name]['fingerprints']:
                raise ValueError(f'input fingerprints mismatch: {name}')
            if [r['requested_alpha_ref_T'] for r in entry.get('rows', [])] != list(RUNGS):
                raise ValueError(f'incomplete rungs: {name}')
            result['structures'][name] = entry
    if expected != set(result['structures']):
        raise ValueError('missing admitted structure')
    result['provenance'] = witness or provenance(comparator_path)
    for name, entry in admitted.items():
        if not entry.get('passed', False):
            result['structures'][name] = dict(status='comparator not validated', verdict=EMPTY_NOTE)
    write(out/'alpha.json', result)
    return result


def alpha(config, out, structures=None, comparator_path=None):
    'Numerical simulation or post-processing.'
    comparator_path = comparator_path or out/'comparator.json'
    admitted = read_json(comparator_path)['structures']
    loaders = load_all(config)
    if structures is not None:
        if not structures or len(set(structures)) != len(structures):
            raise ValueError('empty or duplicate structures')
        known = dict(loaders)
        for name in structures:
            if name not in known or not admitted.get(name, {}).get('passed', False):
                raise ValueError(f'unknown or non-admitted structure: {name}')
        loaders = [(name, known[name]) for name in structures]
    import rfx.ringdown as rd
    target = out/(output_name(structures)+'.json')
    result = dict(structures={}, verdict=EMPTY_NOTE,
                  optional_higher_modes='P-b only; no N-9 centre-2 formed-record input supplied')
    result['provenance'] = provenance(comparator_path)
    with identification_settings(rd):
        records = {}
        for name, loader in loaders:
            entry = admitted.get(name, {})
            if not entry.get('passed', False):
                result['structures'][name] = dict(status='comparator not validated', verdict=EMPTY_NOTE)
                continue
            record = loader()
            if entry['fingerprints'] != record.fingerprints():
                result['structures'][name] = dict(status='comparator not validated', reason='input fingerprints changed', verdict=EMPTY_NOTE)
                continue
            records[name] = record
        gradients = memory_preflight(records, rd)
        for name, record in records.items():
            entry = admitted[name]
            fingerprints = record.fingerprints()
            rows, qualification = [], None
            def finish_rung(row, started):
                """Persist timing for every rung, including source-on exclusions."""
                row['wall_s'] = time.monotonic()-started
                print('N12_RUNG', name, row['requested_alpha_ref_T'], row['wall_s'],
                      datetime.now(timezone.utc).isoformat(), flush=True)
                rows.append(row)
                result['structures'][name] = dict(rows=rows, same_data_check=qualification,
                                                  fingerprints=fingerprints, verdict=EMPTY_NOTE)
                write(target, result)
            for x in RUNGS:
                started = time.monotonic()
                requested = x/record.alpha_ref
                (gt, gr, T), gradient_wall_s = gradients[name][x]
                started -= gradient_wall_s
                error = float(abs(gt-gr)/abs(gr))
                xr = record.alpha_ref*T
                ratio = error/((1+xr)*np.exp(-xr))
                exclusions = []
                if record.population != 'P-a': exclusions.append('P-b population')
                if x not in (2., 3., 4., 5.): exclusions.append('outside judged rungs')
                if not .96 <= ratio <= 1.04: exclusions.append('alpha_ref miss')
                if error < 10*record.floor: exclusions.append('floor')
                row = dict(requested_alpha_ref_T=x, alpha_ref_T=xr, requested_T_s=requested, T_s=T,
                           epsilon_g=error, gradient=gt, gradient_reference=gr, floor=record.floor,
                           estimate_ref=float((1+xr)*np.exp(-xr)),
                           interval_hz=[record.frequency-1/T, record.frequency+1/T],
                           ratio_ref=ratio, manuscript_rungs=entry['rows'], exclusions=exclusions, verdict=EMPTY_NOTE)
                if T/2 <= record.source_end:
                    row.update(status='source on in the window', eligible=False, numeric_pass=None)
                    exclusions.append('source on')
                    finish_rung(row, started)
                    continue
                n = int(np.ceil((T-record.origin)/record.dt-1e-9))
                samples = record.samples(T) if record.samples is not None else record.y
                need = memory_need(rd, n-int(n/3), record.y.shape[1], record.dt, 12e9)
                route = 'default' if need < rd.IDENTIFY_MEMORY_BOUND_BYTES else 'baseband'
                row['route'] = route
                if route == 'baseband' and qualification is None:
                    try:
                        qualification = same_data_check(record, rd)
                    except (ValueError, RuntimeError, MemoryError, ArithmeticError) as error:
                        qualification = dict(passed=False, reason=str(error))
                if route == 'baseband' and not qualification['passed']:
                    fit = dict(status=UNAVAILABLE, reason='same-data qualification failed')
                else:
                    fit = fit_windows(samples, record.dt, record.origin, T, record.frequency,
                                      rd=rd, route=route, alpha_ref=record.alpha_ref)
                row.update(status=fit['status'], identification=fit, eligible=not exclusions)
                if fit['status'] == 'available':
                    row.update(quantities(error, record.alpha_ref, fit['alpha_long'], T))
                row['numeric_pass'] = bool(fit['status'] == 'available' and .96 <= row.get('ratio_record', np.inf) <= 1.04) if row['eligible'] else None
                if T/3 <= record.source_end:
                    row['third_window'] = dict(status='source on in the window')
                elif route == 'baseband' and not qualification['passed']:
                    row['third_window'] = dict(status=UNAVAILABLE, reason='same-data qualification failed')
                else:
                    third = fit_windows(samples, record.dt, record.origin, T, record.frequency,
                                        rd=rd, route=route, start_fraction=1/3, alpha_ref=record.alpha_ref)
                    if 'alpha_long' in third:
                        third['quantities'] = quantities(error, record.alpha_ref, third['alpha_long'], T)
                    row['third_window'] = third
                finish_rung(row, started)
            result['structures'][name] = dict(rows=rows, same_data_check=qualification, fingerprints=fingerprints, verdict=EMPTY_NOTE,
                available_alpha_ref_T=[r['requested_alpha_ref_T'] for r in rows if r['status'] == 'available'],
                passing_alpha_ref_T=[r['requested_alpha_ref_T'] for r in rows if r['numeric_pass'] is True])
    write(target, result)
    return result


def main():
    """Run exactly one stage; comparator artifacts are mandatory for alpha."""
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('comparator', 'alpha', 'merge'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--structures')
    parser.add_argument('--comparator', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    structures = args.structures.split(',') if args.structures is not None else None
    if args.stage != 'alpha' and structures is not None:
        parser.error('--structures requires alpha')
    if args.stage == 'merge':
        merge(args.out, args.comparator)
    else:
        if args.config is None:
            parser.error('--config required for comparator and alpha')
        config = read_json(args.config)
        if args.stage == 'alpha':
            alpha(config, args.out, structures, args.comparator)
        else:
            comparator(config, args.out)
    usage = dict(stage=args.stage, wall_s=time.monotonic()-start,
                 cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, verdict=EMPTY_NOTE)
    write(args.out/((output_name(structures) if args.stage == 'alpha' else args.stage)+'_usage.json'), usage)
    print('N12_STAGE_COMPLETE', args.stage, flush=True)


if __name__ == '__main__':
    main()
