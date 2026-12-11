"""Write C1–C6 diagnostics without assigning a physical conclusion."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

import n1_cases45 as cases
from n1_case5_fine import window_times
from round5_common import dft

ALPHA_T_P = 1 - 1 / 2.181
"""Dimensionless source delay from Section IV of the manuscript."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
LABELS = ('nominal', 'h_plus', 'h_minus')


def spectra(record, frequencies, cut=None):
    """Form S11 by `o2_openems.spectra`, imported on use as `case5_analysis` imports it."""
    from o2_openems import spectra as stored
    return stored(record, frequencies, cut)


def delay_factor(x):
    """Evaluate the prescribed delay factor at dimensionless duration x."""
    return np.exp(ALPHA_T_P) * (1 + x - ALPHA_T_P) / (1 + x)


def basis(times, alpha, frequency):
    """Order the columns as constant, trend, negative rotation, positive rotation."""
    x = alpha * np.asarray(times)
    phase = 4j * np.pi * frequency * np.asarray(times)
    return np.column_stack((np.ones(len(x)), x - x.mean(), np.exp(-phase), np.exp(phase)))


def demodulate(times, z, alpha, frequency):
    """Fit an already scaled complex series and retain its reconstruction."""
    matrix = basis(times, alpha, frequency)
    coef = np.linalg.lstsq(matrix, z, rcond=None)[0]
    fit = matrix @ coef
    return dict(coefficients=coef, relative_residual=float(np.linalg.norm(z-fit) / np.linalg.norm(z)),
                fitted_z=fit)


def channels(record, frequency, cut, matched=False):
    """Keep each DFT's clock; matched cuts extend I to V's last index."""
    count = int(np.count_nonzero(record['u_time'] <= cut))
    current_cut = record['i_time'][count-1] if matched and count else cut
    return (dft(record['u_time'], record['voltage'], [frequency], cut)[0],
            dft(record['i_time'], record['current'], [frequency], current_cut)[0])


def split_parts(records, frequency, h, cut, tc):
    """Return the three additive C2 gradient parts using the fixed reference."""
    parts = []
    for label in ('h_plus', 'h_minus'):
        v, i = channels(records[label], frequency, cut)
        vr, ir = channels(records[label], frequency, tc)
        a, ar, b = v + 50*i, vr + 50*ir, v - 50*i
        parts.append(np.array([(v-vr)/ar, -50*(i-ir)/ar, b*(1/a-1/ar)]))
    return dict(zip(('voltage_tail', 'current_tail', 'denominator'), (parts[0]-parts[1])/(2*h)))


def peak_list(frequencies, magnitudes):
    """Return strict interior maxima above the prescribed relative magnitude."""
    threshold = 1e-4 * max(magnitudes)
    return [dict(frequency_hz=float(frequencies[k]), magnitude=float(magnitudes[k]))
            for k in range(1, len(frequencies)-1)
            if magnitudes[k] > magnitudes[k-1] and magnitudes[k] > magnitudes[k+1]
            and magnitudes[k] > threshold]


def after_source_spectra(records, frequency, h, lower, tc):
    """Form channel combinations only after complex DFTs on their own clocks."""
    grid = np.arange(0., 12e9 + 1, 2e6)
    frequencies = np.append(grid, 3*frequency)
    transforms = {}
    for label, rec in records.items():
        values = []
        for clock, channel, scale in (('u_time', 'voltage', 1), ('i_time', 'current', 50)):
            keep = rec[clock] >= lower
            values.append(scale*dft(rec[clock][keep], rec[channel][keep], frequencies, tc))
        transforms[label] = values
    dv, di = [(transforms['h_plus'][k]-transforms['h_minus'][k])/(2*h) for k in (0, 1)]
    curves = dict(d_v=dv, d_50i=di, d_v_minus_50i=dv-di, d_v_plus_50i=dv+di,
                  nominal_v=transforms['nominal'][0], nominal_50i=transforms['nominal'][1])
    return dict(frequencies_hz=grid, lower_s=lower, upper_s=tc,
                curves={name: dict(magnitudes=abs(y[:-1]), peaks=peak_list(grid, abs(y[:-1])),
                                   at_3f=dict(frequency_hz=3*frequency, magnitude=float(abs(y[-1]))))
                        for name, y in curves.items()})


def analyse(records, meta, fine):
    """Replay native samples, windows, cuts, fits and spectra on the common reference."""
    tc = min(float(rec[clock][-1]) for rec in records.values() for clock in ('u_time', 'i_time'))
    for rec in records.values():
        for clock, channel in (('u_time', 'voltage'), ('i_time', 'current')):
            keep = rec[clock] <= tc
            rec[channel], rec[clock] = rec[channel][keep], rec[clock][keep]
    alpha, frequency, h = fine['alpha_per_s'], meta['frequency_hz'], meta['h']
    def gradient(t):
        return (spectra(records['h_plus'], [frequency], t)[0] -
                spectra(records['h_minus'], [frequency], t)[0])/(2*h)
    gr = gradient(tc)
    lower = meta['source_end_s'] + .3/alpha
    times = records['nominal']['u_time']
    native = times[(times >= lower) & (times < tc)]
    spacing = float(np.median(np.diff(times)))
    def prediction(t):
        x = alpha*t
        return dict(time_s=t, alpha_T=x, continuous=alpha/(4*np.pi*frequency)*x/(1+x),
                    sampled=alpha*spacing/abs(1-np.exp(-4j*np.pi*frequency*spacing))*x/(1+x))
    cache = {}
    def row(t):
        t = float(t)
        if t in cache:
            return cache[t]
        g = gradient(t)
        parts = split_parts(records, frequency, h, t, tc)
        matched_s = []
        counts = {}
        for label, rec in records.items():
            v, i = channels(rec, frequency, t, True)
            matched_s.append((v-50*i)/(v+50*i))
            counts[label] = dict(u=int(np.count_nonzero(rec['u_time'] <= t)),
                                 i=int(np.count_nonzero(rec['i_time'] <= t)),
                                 matched_i=int(np.count_nonzero(rec['u_time'] <= t)))
        matched = (matched_s[1]-matched_s[2])/(2*h)-gr
        delta = g-gr
        x = alpha*t
        estimate = (1+x)*np.exp(-x)
        cache[t] = dict(time_s=t, alpha_T=x, gradient=g, delta_g=delta, parts=parts,
                        numerator_tail=parts['voltage_tail']+parts['current_tail'],
                        parts_sum=sum(parts.values()),
                        split_relative_difference=float(abs(sum(parts.values())-delta)/abs(delta)),
                        counts=counts, matched_delta_g=matched, epsilon_g=float(abs(delta)/abs(gr)),
                        matched_epsilon_g=float(abs(matched)/abs(gr)), estimate=estimate,
                        F_D=float(delay_factor(x)), is_port_sample=bool(np.any(times == t)))
        return cache[t]
    def fit(rows):
        t = np.array([r['time_s'] for r in rows])
        x = alpha*t
        series = dict(total=[r['delta_g'] for r in rows],
                      numerator_tail=[r['numerator_tail'] for r in rows],
                      matched=[r['matched_delta_g'] for r in rows])
        series.update({key: [r['parts'][key] for r in rows] for key in rows[0]['parts']})
        result = {key: demodulate(t, np.asarray(y)*np.exp(x)/(1+x), alpha, frequency)
                  for key, y in series.items()}
        p = abs(result['total']['coefficients'][0])
        for value in result.values():
            value.update(Q_minus_over_P_total=float(abs(value['coefficients'][2])/p),
                         Q_plus_over_P_total=float(abs(value['coefficients'][3])/p))
        return dict(alpha_T_mean=float(x.mean()),
                    coefficient_order=['P', 'P1', 'Q_minus', 'Q_plus'], fits=result)
    def compare(r, stored):
        old = complex(*stored['gradient'])
        return dict(time_s=r['time_s'], gradient_relative_difference=float(abs(r['gradient']-old)/abs(old)))
    windows = []
    for old in fine['windows']:
        stop_time = old['stop']['time_s']
        rows = [dict(row(t)) for t, _ in window_times(times, stop_time, alpha)]
        fitted = fit(rows)
        for r, z in zip(rows, fitted['fits']['total']['fitted_z']):
            r['reconstructed_ratio'] = float(abs(z)/abs(gr)/r['F_D'])
        ratios = [r['epsilon_g']/(r['estimate']*r['F_D']) for r in rows if r['is_port_sample']]
        windows.append(dict(criterion=old['criterion'], rows=rows,
                            stop=next(r for r in rows if r['time_s'] == stop_time),
                            native_ratio_summary=dict(min=float(min(ratios)), max=float(max(ratios)),
                                                      mean=float(np.mean(ratios))),
                            comparisons=[compare(row(s['time_s']), s) for s in old['rows']],
                            stop_comparison=compare(row(stop_time), old['stop']), demodulation=fitted,
                            conjugate_prediction=dict(stop=prediction(stop_time), centre=prediction(stop_time))))
    broad = [row(t) for t in native if 3 <= alpha*t <= 8]
    clocks = {}
    for label, rec in records.items():
        n = min(len(rec['u_time']), len(rec['i_time']))
        offset = rec['i_time'][:n]-rec['u_time'][:n]
        clocks[label] = dict(matched_indices=n, median_offset_s=float(np.median(offset)),
                             offset_range_s=[float(min(offset)), float(max(offset))])
    return dict(alpha_per_s=alpha, frequency_hz=frequency, h=h, alpha_t_p=ALPHA_T_P,
                reference=dict(T_c_s=tc, gradient=gr), clocks=clocks, port_spacing_s=spacing,
                native_rows=[row(t) for t in native], windows=windows,
                alpha_T_3_to_8=dict(rows=broad, demodulation=fit(broad)),
                spectra=after_source_spectra(records, frequency, h, lower, tc), conclusion='')


def serial(value):
    """Encode every complex scalar as a real/imaginary pair."""
    if isinstance(value, dict):
        return {key: serial(v) for key, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [serial(v) for v in value]
    if isinstance(value, (complex, np.complexfloating)):
        return [float(value.real), float(value.imag)]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    """Refuse existing output, hash all inputs and print one completion line."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--fine', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    records, native = {}, {}
    paths = [args.records/'meta.json', args.fine]
    for label in LABELS:
        folder = args.records/label
        native[label] = cases.read(folder/'record.json')
        with np.load(folder/'port_record.npz') as archive:
            records[label] = {key: archive[key] for key in ('u_time', 'i_time', 'voltage', 'current')}
        paths.extend([folder/'record.json', folder/'port_record.npz'])
    steps = [native[label]['solver']['timesteps'] for label in LABELS]
    if len(set(steps)) != 1:
        raise ValueError('common fixed reference unavailable: solver timesteps differ')
    result = analyse(records, cases.read(args.records/'meta.json'), cases.read(args.fine))
    result.update(inputs=cases.provenance(paths), fixed_solver_steps=steps,
                  wall_seconds=time.monotonic()-started,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    (args.out/'ripple.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    print(f'Completed case 5 ripple: {args.out / "ripple.json"}', flush=True)


if __name__ == '__main__':
    main()
