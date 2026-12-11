"""Write C8 cuts, comparators and demodulations without a conclusion."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

import n1_cases45 as cases
from n1_case5_ripple import LABELS, channels, delay_factor, demodulate, serial, spectra


def counts(record, cut):
    """Count samples independently on each channel clock."""
    return {key: int(np.count_nonzero(record[clock] <= cut))
            for key, clock in (('u', 'u_time'), ('i', 'i_time'))}


def nominal_counts(records, cut):
    """Choose both index bounds exclusively from the nominal clock."""
    return counts(records['nominal'], cut)


def index_cut(record, keep):
    """Keep prefixes on the original clocks, refusing insufficient records."""
    result = {}
    for key, clock, channel in (('u', 'u_time', 'voltage'), ('i', 'i_time', 'current')):
        if min(len(record[clock]), len(record[channel])) < keep[key]:
            raise ValueError(f'record shorter than required {key} count {keep[key]}')
        result[clock] = record[clock][:keep[key]]
        result[channel] = record[channel][:keep[key]]
    return result


def gradient(records, frequency, h, cut=None, keep=None):
    """Finite difference S using time cuts or common channel prefix counts."""
    values = []
    for label in ('h_plus', 'h_minus'):
        if keep is None:
            v, i = channels(records[label], frequency, cut)
            values.append((v-50*i)/(v+50*i))
        else:
            values.append(spectra(index_cut(records[label], keep), [frequency])[0])
    return (values[0]-values[1])/(2*h)


def comparison(value, stored, tolerance):
    """Write both values and the relative difference; apply no acceptance test."""
    difference = abs(value-stored)
    relative = difference/abs(stored) if stored else (0. if difference == 0 else None)
    return dict(value=value, stored=stored, relative_difference=relative, tolerance=tolerance)


def ladder_comparison(row, tau, stored):
    """Compare the time-cut epsilon to the Section IV law using reference tau."""
    x = row['time_s']/tau
    law = (1+x)*np.exp(-x)
    return dict(T_over_tau=x, estimate=law,
                **comparison(row['time_cut']['epsilon_g']/law, stored, 1e-6))


def analyse(records, meta, fine, ripple):
    """Replay stored row times and fit C4 to the common-count gradient error."""
    alpha, frequency, h = fine['alpha_per_s'], meta['frequency_hz'], meta['h']
    tc = ripple['reference']['T_c_s']
    reference_counts = nominal_counts(records, tc)
    common = {label: index_cut(rec, reference_counts) for label, rec in records.items()}
    timed = {label: index_cut(rec, counts(rec, tc)) for label, rec in records.items()}
    time_reference = gradient(timed, frequency, h, cut=tc)
    same_reference = gradient(common, frequency, h, keep=reference_counts)
    native_times = timed['nominal']['u_time']
    cache = {}
    def row(t):
        t = float(t)
        if t not in cache:
            keep = nominal_counts(records, t)
            x = alpha*t
            estimate = (1+x)*np.exp(-x)
            fd = float(delay_factor(x))
            cuts = {}
            for name, g, reference in (
                    ('time_cut', gradient(timed, frequency, h, cut=t), time_reference),
                    ('same_count', gradient(records, frequency, h, keep=keep), same_reference)):
                delta = g-reference
                epsilon = float(abs(delta)/abs(reference))
                cuts[name] = dict(gradient=g, delta_g=delta, epsilon_g=epsilon,
                                  epsilon_over_estimate=epsilon/estimate,
                                  epsilon_over_estimate_F_D=epsilon/(estimate*fd))
            cache[t] = dict(time_s=t, alpha_T=x, estimate=estimate, F_D=fd,
                            is_port_sample=bool(np.any(native_times == t)),
                            time_counts={label: counts(rec, t) for label, rec in timed.items()},
                            same_count_counts={label: dict(keep) for label in LABELS}, **cuts)
        return cache[t]
    def fit(rows):
        times = np.array([r['time_s'] for r in rows])
        x = alpha*times
        delta = np.array([r['same_count']['delta_g'] for r in rows])
        fitted = demodulate(times, delta*np.exp(x)/(1+x), alpha, frequency)
        coef = fitted['coefficients']
        fitted.update(Q_minus_over_P_total=float(abs(coef[2])/abs(coef[0])),
                      Q_plus_over_P_total=float(abs(coef[3])/abs(coef[0])))
        return dict(alpha_T_mean=float(x.mean()), coefficient_order=['P', 'P1', 'Q_minus', 'Q_plus'],
                    fits=dict(same_count=fitted))
    native = [row(r['time_s']) for r in ripple['native_rows']]
    windows = []
    for old in ripple['windows']:
        rows = [row(r['time_s']) for r in old['rows']]
        windows.append(dict(criterion=old['criterion'], rows=rows,
                            stop=row(old['stop']['time_s']), demodulation=fit(rows),
                            conjugate_prediction=old['conjugate_prediction']))
    tau = meta['reference']['tau_s']
    ladder = []
    for m in (1, 1.5, 2, 3, 4, 5, 6, 7, 8):
        r = dict(row(m*tau))
        stored = next(v['rerun'] for v in meta['comparator']['rows'] if v['T_over_tau'] == m)
        r.update(T_over_tau=m, comparator=ladder_comparison(r, tau, stored))
        ladder.append(r)
    broad = [r for r in native if 3 <= r['alpha_T'] <= 8]
    return dict(alpha_per_s=alpha, frequency_hz=frequency, h=h,
                reference=dict(T_c_s=tc, same_count_counts=reference_counts,
                               time_cut_gradient=time_reference, same_count_gradient=same_reference,
                               time_counts={label: counts(rec, tc) for label, rec in timed.items()}),
                native_rows=native, windows=windows, curve=[row(r['time_s']) for r in fine['curve']],
                ladder=ladder, alpha_T_3_to_8=dict(rows=broad, demodulation=fit(broad)),
                native_comparisons=[dict(time_s=r['time_s'],
                    **comparison(r['time_cut']['epsilon_g'], old['epsilon_g'], 1e-12))
                    for r, old in zip(native, ripple['native_rows'])], conclusion='')


def main():
    """Simulation input or post-processing routine."""
    parser = argparse.ArgumentParser()
    for name in ('records', 'fine', 'ripple', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    records, native = {}, {}
    paths = [args.records/'meta.json', args.fine, args.ripple]
    for label in LABELS:
        folder = args.records/label
        native[label] = cases.read(folder/'record.json')
        with np.load(folder/'port_record.npz') as archive:
            records[label] = {key: archive[key] for key in ('u_time', 'i_time', 'voltage', 'current')}
        paths.extend([folder/'record.json', folder/'port_record.npz'])
    steps = [native[label]['solver']['timesteps'] for label in LABELS]
    if len(set(steps)) != 1:
        raise ValueError('common fixed reference unavailable: solver timesteps differ')
    result = analyse(records, cases.read(args.records/'meta.json'), cases.read(args.fine), cases.read(args.ripple))
    result.update(inputs=cases.provenance(paths), fixed_solver_steps=steps,
                  wall_seconds=time.monotonic()-started,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    (args.out/'samecount.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    print(f'Completed case 5 same-count: {args.out / "samecount.json"}', flush=True)


if __name__ == '__main__':
    main()
