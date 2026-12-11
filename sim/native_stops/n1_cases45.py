"""Simulation input or post-processing routine."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n1-cases45-board-summary'])

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import n1_analyse as n1
from w_least_squares import energy_share_least_squares


UNKNOWN = 'cannot judge'
FORMULAS = dict(n1.FORMULAS, epsilon_S='abs(S_T-S_ref)/abs(S_ref)',
    reference_bound='1.7*(1+alpha*T_c)*exp(-alpha*T_c)',
    reference_limited='reference_bound > 0.1*epsilon_g, or alpha unavailable',
    floor='abs(g_h-g_half)/abs(g_half)',
    energy_reference='native_energy*10**(-native_db/10)',
    five_sample_slope='least-squares slope of ln(E) against t, within 2% of -2*alpha')


def read(path):
    """Read a JSON input without modifying it."""
    return json.loads(Path(path).read_text())


def provenance(paths):
    """Record exact input bytes without retaining copies of large arrays."""
    rows = []
    for path in paths:
        path = Path(path)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        rows.append(dict(path=str(path.resolve()), bytes=path.stat().st_size,
                         sha256=digest.hexdigest()))
    return rows


def energy_clock(port_spacing, solver_dt):
    """Recover the solver-step clock from an integer port-sampling stride."""
    k = round(port_spacing / solver_dt)
    if k < 1 or not abs(port_spacing / (k * solver_dt) - 1) <= 1e-6:
        raise ValueError('port spacing must be an integer multiple of solver dt')
    return port_spacing / k, k


def parse_energy(log, dt, tc):
    """Keep native dB and its own maximum, including rising maxima and zero dB."""
    rows = n1.openems_energy(re.sub(r'\(\s*([+-])\s+(?=\d)', r'(\1', log))
    for row in rows:
        row.update(time_s=row['step'] * dt,
                   reference=row['energy'] * 10 ** (-row['db'] / 10))
    if any(b['step'] <= a['step'] for a, b in zip(rows, rows[1:])):
        raise ValueError('native energy steps must increase')
    return [r for r in rows if r['time_s'] <= tc]


def energy_bracket(rows, level, te):
    """Return both native samples bracketing the first post-source crossing."""
    for k in range(1, len(rows)):
        if rows[k]['time_s'] >= te and rows[k - 1]['db'] > level >= rows[k]['db']:
            return dict(status='reached', lower=rows[k - 1], upper=rows[k])
    return dict(status='not reached')


def reference_limit(alpha_tc, epsilon_g):
    """Simulation input or post-processing routine."""
    if alpha_tc is None:
        return dict(reference_limited=True, reference_bound=UNKNOWN)
    bound = float(1.7 * (1 + alpha_tc) * np.exp(-alpha_tc))
    return dict(reference_limited=bool(bound > .1 * epsilon_g), reference_bound=bound)


def five_sample_share(rows, alpha, te, reference):
    """Use the first passing five consecutive native samples after te+4/alpha."""
    for k in range(len(rows) - 4):
        window = rows[k:k + 5]
        t = np.array([r['time_s'] for r in window])
        e = np.array([r['energy'] for r in window])
        if t[0] < te + 4 / alpha or np.any(e <= 0):
            continue
        x = t - te
        slope = float(np.linalg.lstsq(np.column_stack((np.ones(5), x)), np.log(e), rcond=None)[0][1])
        difference = abs(slope / (-2 * alpha) - 1)
        if difference > .02:
            continue
        intercept = float(np.mean(np.log(e) + 2 * alpha * x))
        return dict(status='fit', window_s=[float(t[0]), float(t[-1])],
                    sample_indices=list(range(k, k + 5)), slope_per_s=slope,
                    slope_relative_difference=difference, intercept=intercept,
                    C=float(np.exp(intercept)), reference=reference,
                    w=float(np.exp(intercept) / reference))
    return dict(status=UNKNOWN)


def comparator_rows(frequency_relative, alpha_relative, rows):
    """Simulation input or post-processing routine."""
    wanted = set(range(1, 9))
    present = [r['alpha_T'] for r in rows]
    passed = (set(present) == wanted and len(present) == 8
              and frequency_relative <= 1e-5 and alpha_relative <= 2.5e-4
              and all(np.isfinite(r['gradient_relative']) and r['gradient_relative'] <= 1e-3 for r in rows))
    return dict(passed=bool(passed), frequency_relative=frequency_relative,
                alpha_relative=alpha_relative, tangent_rows=rows)


def wire_values(y, dy, dt, f, cuts):
    """Use the existing native wire DFT and half-step correction."""
    from s11_analyse import dft, wire
    return {n: tuple(v[0] for v in wire(*values, np.array([f]), dt))
            for n, values in dft(y[:, :2], dy[:, :2], dt, np.array([f]), cuts).items()}


def board_gate(case4, board, out):
    """Run the board-1 default route/window with its acquisition rfx revision."""
    import h_smoke as hs
    meta = read(case4 / 'reference.json')
    plan = read(board / 'plan.json')
    dt = meta['dt_s']
    if dt != plan['dt']:
        raise ValueError('board comparator timestep differs')
    with np.load(case4 / 'reference.npz') as z:
        y, dy = z['y'], z['dy0']
    lo, hi = plan['identification']['window_steps']
    ident = hs.poles(y[:, :2], dt, lo, hi)
    selected = ident['selected']
    old = plan['identification']['selected']
    inputs = [case4 / 'reference.json', case4 / 'reference.npz', board / 'plan.json',
              Path(_public_input('n1-cases45-board-summary'))]
    if selected is None:
        result = dict(passed=False, reason='no comparator pole', identification=ident)
    else:
        cuts = plan['plain_steps']
        if len(cuts) != 8:
            raise ValueError('board comparator requires the eight stored plain rungs')
        values = wire_values(y, dy, dt, old['f_hz'], set(cuts))
        rows = []
        for rung, n in enumerate(cuts, 1):
            path = board / f'record_{n}.npz'
            record_meta = board / f'record_{n}.json'
            inputs.extend([path, record_meta])
            stored_meta = read(record_meta)
            if stored_meta['steps'] != n or stored_meta['dt'] != dt:
                raise ValueError('stored tangent rung clock mismatch')
            with np.load(path) as z:
                gy = wire_values(z['y'], z['dy0'], dt, old['f_hz'], {n})[n][1]
            rows.append(dict(alpha_T=rung, realized_alpha_T=old['decay_per_s'] * n * dt,
                             steps=n, time_s=n * dt, new_gradient=values[n][1],
                             stored_gradient=gy,
                             gradient_relative=float(abs(values[n][1] - gy) / abs(gy))))
        result = comparator_rows(abs(selected['f_hz'] / old['f_hz'] - 1),
                                 abs(selected['decay_per_s'] / old['decay_per_s'] - 1), rows)
        result.update(identification=ident, stored_identification=plan['identification'],
                      route='h_smoke.poles: default identify, two port channels, freq_max=12 GHz')
    result.update(inputs=provenance(inputs))
    n1.write(out / 'case4_comparator.json', result)


def post_source_field(t, v, f, te):
    """Replay the Table-I post-source block rule on a native uniform clock."""
    spacing = float(np.median(np.diff(t)))
    first = int(np.searchsorted(t, te, side='right'))
    end = int(np.searchsorted(t, te + 10 / f, side='right'))
    width = int(np.floor(10 / (f * spacing))) + 1
    maximum = 0.
    trace = []
    lo = first
    while end < len(t):
        power = float(np.max(abs(v[lo:end]) ** 2))
        maximum = max(maximum, power)
        ratio = power / maximum if maximum else 0.
        trace.append([end, t[end], power, maximum, ratio])
        if ratio <= 1e-4:
            return dict(time_s=float(t[end]), reference=maximum, ratio=ratio), np.array(trace)
        lo = end
        end += width
    return None, np.array(trace)


def case4_analysis(root, gate, out, peers):
    """Only read stop quantities after the board comparator has passed."""
    comparator = read(gate)
    if not comparator['passed']:
        return dict(case=4, status='not validated', comparator=comparator)
    meta = read(root / 'reference.json')
    pole = read(root / 'ident.json')['identification']['selected']
    te = read(root / 'pulse.json')['source_end_s']
    with np.load(root / 'reference.npz') as z:
        y, dy, et, energy = z['y'], z['dy0'], z['energy_time_s'], z['energy'][:, 0]
    dt = meta['dt_s']
    t = np.arange(len(y)) * dt
    mapped = [0, 1, 0, 1] + list(range(2, y.shape[1]))
    data = dict(t=t, y=y[:, mapped], dy=dy[:, mapped])
    config = dict(case=1, frequency_hz=pole['f_hz'], solver_dt_s=dt,
                  source_end_s=te, alpha0_per_s=pole['decay_per_s'])
    ident = n1.identify(data, config, out)
    if not ident['alpha_check'] or not ident['same_data_check']['passed']:
        return dict(case=4, status='cannot judge alpha', comparator=comparator,
                    identification=ident)
    alpha = ident['windows'][0]['alpha_per_s']
    f = config['frequency_hz']
    from s12_port_signal_stop import window_max
    from dft_stop import meep_rule
    stops = []
    for db in (-30, -40, -50, -60):
        stops.append(dict(criterion=f'energy {db} dB', event=n1.energy_stop(et, energy, db, te)))
    try:
        n, details = window_max(y[:, 0], dt, f, te, out, 'case4_port')
        hit = next(r for r in csv.DictReader((out / 'envelope_case4_port.csv').open()) if r['is_T40'] == 'True')
        event = dict(time_s=n * dt, reference=float(hit['running_max_power']))
    except RuntimeError as exc:
        if 'no S-1 stop within reference' not in str(exc):
            raise
        event, details = None, dict(status='not reached')
    stops.append(dict(criterion='port signal', event=event, replay=details))
    for label, freqs in [('near mode', np.linspace(f - 10 * alpha / (2 * np.pi), f + 10 * alpha / (2 * np.pi), 801)),
                         ('band', np.linspace(5.5e9, 10.5e9, 251))]:
        n, trace = meep_rule(y[:, :2] * [1, 50], dt, freqs, 1e-11, math.ceil(te / dt))
        n1.write(out / ('case4_dft_' + label.replace(' ', '_') + '.json'), dict(frequencies_hz=freqs, trace=trace))
        stops.append(dict(criterion='DFT ' + label, event=None if n is None else dict(time_s=n * dt)))
    cuts = {len(y)} | {min(len(y), round(s['event']['time_s'] / dt)) for s in stops if s['event'] is not None}
    cuts |= {min(len(y), max(1, round(x / (alpha * dt)))) for x in np.linspace(.5, min(15.5, alpha * len(y) * dt), 161)}
    values = wire_values(y, dy, dt, f, cuts)
    sr, gr = values[len(y)]
    def measure(n):
        ss, gg = values[n]
        x = alpha * n * dt
        return dict(time_s=n * dt, alpha_T=x, epsilon_S=float(abs(ss - sr) / abs(sr)),
                    magnitude_error_db=float(abs(20 * np.log10(abs(ss) / abs(sr)))),
                    epsilon_g=float(abs(gg - gr) / abs(gr)), gradient=gg,
                    estimate=float((1 + x) * np.exp(-x)))
    for row in stops:
        
        event = row['event']
        if event is None:
            row['status'] = 'not reached'
            continue
        n = min(len(y), round(event['time_s'] / dt))
        row.update(measure(n), D=ident['D'][0], D_g=ident['D_g'][0] if ident['D_g_check'] else UNKNOWN, floor=0.)
        row['P_a_inputs'] = dict(n1.classification(row['epsilon_g'], row['estimate'], 0.,
                                ident['D_g'][0], ident['D_g_check']), alpha_check=ident['alpha_check'])
        if row['criterion'].startswith('energy'):
            row['w'] = n1.energy_share(et, energy, alpha, te, event['reference'])
        elif row['criterion'] == 'port signal':
            fit = ident['windows'][0]
            row['w'] = float(abs(fit['r0'][fit['k'], 0] * np.exp(fit['s'][fit['k']] * te)) ** 2 / event['reference'])
        else:
            row['w'] = 'no share for DFT rule'
    adjacent = []
    for peer in peers:
        record = read(peer / 'analysis.json')
        build = read(peer / 'build.json')
        adjacent.append(dict(path=str(peer / 'analysis.json'), depth_mm=record['depth_mm'],
                             qd_declared_9p5GHz=build['q_d'], status=record['status'],
                             stops=record.get('stops', [])))
    inputs = [root / name for name in ('reference.json', 'reference.npz', 'ident.json', 'pulse.json')]
    inputs.extend(peer / 'analysis.json' for peer in peers)
    inputs.extend(peer / 'build.json' for peer in peers)
    return dict(case=4, status='computed', comparator=comparator, inputs=provenance(inputs),
                frequency_hz=f, alpha_per_s=alpha, Q=np.pi * f / alpha,
                identification=ident, reference_S=sr, reference_gradient=gr,
                stops=stops, curve=[measure(n) for n in sorted(cuts)], N8_beside=adjacent,
                formulas=FORMULAS)


def patch_identification(rec, meta, out):
    """Simulation input or post-processing routine."""
    import rfx.ringdown as rd
    t = rec['u_time']
    dt = float(np.median(np.diff(t)))
    a0, te, f0 = meta['alpha0_per_s'], meta['source_end_s'], meta['frequency_hz']
    fits = []
    for i, bounds in enumerate(((2, 8), (3, 10)), 1):
        lo, hi = np.searchsorted(t, [te + bounds[0] / a0, te + bounds[1] / a0])
        if hi >= len(t) or hi - lo < 10:
            return dict(alpha_check=False, reason='identification window unavailable', windows=fits)
        model = rd.identify(rec['voltage'][:, None], dt, int(lo), int(hi), freq_max=3e9)
        s = np.asarray(model.s)
        candidates = np.flatnonzero((s.imag > 0) & (s.real < 0) & (abs(s.imag / (2 * np.pi) - f0) < 50e6)
                                   & (-s.real >= a0 / 2) & (-s.real <= 2 * a0))
        if not len(candidates):
            return dict(alpha_check=False, reason='no patch pole in declared window', windows=fits)
        k = int(candidates[np.argmax(np.asarray(model.amplitude)[candidates])])
        shifted = t[lo:hi] - t[lo]
        poles = np.r_[s[s.imag > 0], s[s.imag > 0].conj()]
        coef = np.linalg.lstsq(np.exp(shifted[:, None] * poles), rec['voltage'][lo:hi], rcond=None)[0]
        kk = int(np.argmin(abs(poles - s[k])))
        residues = coef * np.exp(-poles * t[lo])
        r0 = residues[kk]
        n1.write(out / f'case5_window{i}.json', dict(s=s, coefficients=model.c, selected=k))
        fits.append(dict(route='default rfx.ringdown.identify, voltage, freq_max=3 GHz',
                         bounds=bounds, indices=[int(lo), int(hi)], window_s=[t[lo], t[hi - 1]],
                         s=s[k], rV0=r0, poles=poles, residues_V0=residues, selected=kk,
                         alpha_per_s=float(-s[k].real), frequency_hz=float(s[k].imag / (2 * np.pi))))
    difference = abs(fits[1]['alpha_per_s'] / fits[0]['alpha_per_s'] - 1)
    return dict(windows=fits, alpha_relative_difference=difference, alpha_check=bool(difference <= .0025))


def case5_analysis(root, out, *, measurement_reader=None):
    """Gate first, fix one resonance bin/common length, then replay up to Tc."""
    comparator = read(root / 'comparator.json')
    if not comparator['passed']:
        return dict(case=5, status='not validated', comparator=comparator)
    meta = read(root / 'meta.json')
    labels = ('nominal', 'h_plus', 'h_minus', 'half_plus', 'half_minus')
    paths = [root / 'comparator.json', root / 'meta.json']
    required = [root / label / name for label in labels for name in ('record.json', 'port_record.npz')]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        return dict(case=5, status='required reference records unavailable', epsilon_g=UNKNOWN,
                    missing_inputs=missing, comparator=comparator)
    import o2_openems as old
    records, native = {}, {}
    for label in labels:
        folder = root / label
        paths.extend([folder / 'record.json', folder / 'port_record.npz'])
        native[label] = read(folder / 'record.json')
        with np.load(folder / 'port_record.npz') as z:
            records[label] = {key: z[key] for key in ('u_time', 'i_time', 'voltage', 'current')}
    tc = min(float(records[label][clock][-1]) for label in labels[:3] for clock in ('u_time', 'i_time'))
    steps = [native[label]['solver']['timesteps'] for label in labels[:3]]
    if len(set(steps)) != 1:
        return dict(case=5, status='common fixed reference unavailable', epsilon_g=UNKNOWN,
                    fixed_solver_steps=steps, comparator=comparator)
    if any(float(records[label][clock][-1]) < tc for label in labels for clock in ('u_time', 'i_time')):
        return dict(case=5, status='half-step floor records shorter than common reference',
                    epsilon_g=UNKNOWN, T_c_s=tc, comparator=comparator)
    for rec in records.values():
        for clock, channel in (('u_time', 'voltage'), ('i_time', 'current')):
            keep = rec[clock] <= tc
            rec[channel], rec[clock] = rec[channel][keep], rec[clock][keep]
    ident = patch_identification(records['nominal'], meta, out)
    alpha_ok = ident['alpha_check']
    alpha = ident['windows'][0]['alpha_per_s'] if alpha_ok else None
    f = meta['frequency_hz']
    a0 = meta['alpha0_per_s']
    def spectrum(label, T):
        return old.spectra(records[label], [f], T)[0]
    def gradient(T, half=False):
        return (spectrum('half_plus' if half else 'h_plus', T)
                - spectrum('half_minus' if half else 'h_minus', T)) / (meta['h'] if half else 2 * meta['h'])
    sr, gr, gh = spectrum('nominal', tc), gradient(tc), gradient(tc, True)
    floor = float(abs(gr - gh) / abs(gh))
    log_path = root / 'nominal/_openems_stdout.log'
    paths.append(log_path)
    log = log_path.read_text()
    criteria = re.findall(r'EndCriteria\s*(?:=|:)\s*([\deE+.-]+)', log)
    reference = dict(T_c_s=tc, alpha_T_c=UNKNOWN if alpha is None else alpha * tc,
                     alpha0_T_c=a0 * tc, fixed_solver_steps=steps,
                     EndCriteria=1e-30, native_EndCriteria_lines=criteria,
                     setting_source='N-2 n2_openems_patch.py run(..., n=n, end=1e-30)',
                     N2_length_check=bool(a0 * tc >= 16),
                     alpha_length_check=UNKNOWN if alpha is None else bool(alpha * tc >= 16))
    if not reference['N2_length_check'] or (alpha is not None and alpha * tc < 16):
        return dict(case=5, status='reference shorter than declared minimum', reference=reference,
                    epsilon_g=UNKNOWN, comparator=comparator, identification=ident)
    def measure(T):
        if T >= tc:
            return dict(time_s=T, epsilon_S=UNKNOWN, epsilon_g=UNKNOWN, status=UNKNOWN)
        ss, gg = spectrum('nominal', T), gradient(T)
        eg = float(abs(gg - gr) / abs(gr))
        x = None if alpha is None else alpha * T
        estimate = UNKNOWN if x is None else float((1 + x) * np.exp(-x))
        row = dict(time_s=T, alpha_T=UNKNOWN if x is None else x,
                   epsilon_S=float(abs(ss - sr) / abs(sr)), epsilon_g=eg,
                   magnitude_error_db=float(abs(20 * np.log10(abs(ss) / abs(sr)))), gradient=gg,
                   floor=floor, floor_limited=bool(eg < 10 * floor), estimate=estimate,
                   departure_from_estimate=UNKNOWN if x is None else eg / estimate - 1)
        row.update(reference_limit(None if alpha is None else alpha * tc, eg))
        row['range_eligible'] = bool(not row['floor_limited'] and not row['reference_limited'])
        row['exclusion_reasons'] = ([name for name in ('floor_limited', 'reference_limited') if row[name]])
        return row
    if measurement_reader is not None:
        return measurement_reader(measure, records['nominal'], alpha, reference)
    energy_dt, sample_steps = energy_clock(
        float(np.median(np.diff(records['nominal']['u_time']))),
        native['nominal']['solver']['dt_s'])
    reference.update(energy_step_dt_s=energy_dt,
                     energy_clock_source='solver steps: u_time spacing / k',
                     port_sample_steps=sample_steps,
                     solver_summary_dt_s=native['nominal']['solver']['dt_s'])
    energy = parse_energy(log, energy_dt, tc)
    stops = []
    for db in (-30, -40, -50, -60):
        bracket = energy_bracket(energy, db, meta['source_end_s'])
        row = dict(criterion=f'energy {db} dB', bracket=bracket, status=bracket['status'])
        if bracket['status'] == 'reached':
            row.update(measure(bracket['upper']['time_s']))
            row['lower_values'] = measure(bracket['lower']['time_s'])
            row['alpha_T_bracket'] = UNKNOWN if alpha is None else [alpha * bracket[key]['time_s'] for key in ('lower', 'upper')]
            row['w'] = UNKNOWN if alpha is None else five_sample_share(energy, alpha, meta['source_end_s'], bracket['upper']['reference'])
        stops.append(row)
    nominal = records['nominal']
    t, v = nominal['u_time'], nominal['voltage']
    hit, trace = post_source_field(t, v, f, meta['source_end_s'])
    n1.write(out / 'case5_port_trace.json', dict(trace=trace))
    row = dict(criterion='port signal', status='not reached' if hit is None else 'reached', event=hit)
    if hit is not None:
        row.update(measure(hit['time_s']))
        fit = ident['windows'][0] if alpha is not None else None
        row['w'] = UNKNOWN if fit is None else float(abs(fit['rV0'] * np.exp(fit['s'] * meta['source_end_s'])) ** 2 / hit['reference'])
    stops.append(row)
    from round5_common import dft
    freq = np.linspace(f - a0 / (2 * np.pi), f + a0 / (2 * np.pi), 81)
    hit, trace = native_dft_stop(nominal, freq, meta['source_end_s'])
    n1.write(out / 'case5_dft_trace.json', dict(frequencies_hz=freq, trace=trace))
    row = dict(criterion='DFT near mode', event=hit, status='not reached' if hit is None else 'reached', w='no share for DFT rule')
    if hit is not None:
        row.update(measure(hit['time_s']))
    stops.append(row)
    D = UNKNOWN
    if alpha is not None:
        fit = ident['windows'][0]
        sm = fit['s']
        poles = fit['poles']
        residues = []
        for clock, channel in (('u_time', 'voltage'), ('i_time', 'current')):
            times = nominal[clock]
            lo, hi = np.searchsorted(times, fit['window_s'])
            tt = times[lo:hi]
            coef = np.linalg.lstsq(np.exp((tt - tt[0])[:, None] * poles), nominal[channel][lo:hi], rcond=None)[0]
            residues.append(coef[fit['selected']] * np.exp(-sm * tt[0]))
        A = dft(nominal['u_time'], v, [f])[0] + 50 * dft(nominal['i_time'], nominal['current'], [f])[0]
        D = float(abs((residues[0] - 50 * residues[1]) / (2j * np.pi * f - sm) / A) / abs(sr))
    for row in stops:
        row.update(D=D, P_a='not applied')
    return dict(case=5, status='computed', comparator=comparator, identification=ident,
                inputs=provenance(paths), reference=reference, reference_S=sr,
                reference_gradient=gr, half_step_gradient=gh, frequency_hz=f,
                bin_source='N-2 meta.json reference identified pole, fixed before replay',
                alpha_per_s=UNKNOWN if alpha is None else alpha,
                Q=UNKNOWN if alpha is None else np.pi * f / alpha, floor=floor, D=D,
                energy_log=energy, stops=stops,
                curve=[measure(float(T)) for T in np.linspace(max(meta['source_end_s'], .5 / a0), np.nextafter(tc, 0), 161)],
                corrected_prediction='not available in N-2 openEMS acquisition', formulas=FORMULAS)


def native_dft_stop(rec, frequencies, te):
    """Replay DFT norm changes on native V/I clocks without resampling I."""
    t = rec['u_time']
    dt = float(np.median(np.diff(t)))
    period = 1 / max(frequencies)
    accum = np.zeros((len(frequencies), 2), complex)
    done = [0, 0]
    previous, maximum, last = 0., 0., 0.
    trace = []
    k = int(np.searchsorted(t, period, side='right'))
    while k < len(t):
        T = float(t[k])
        for column, (clock, channel, scale) in enumerate((('u_time', 'voltage', 1), ('i_time', 'current', 50))):
            times = rec[clock]
            end = int(np.searchsorted(times, T, side='right'))
            lo = done[column]
            accum[:, column] += (np.exp(-2j * np.pi * frequencies[:, None] * times[None, lo:end]) @ rec[channel][lo:end]) * float(np.median(np.diff(times))) * scale
            done[column] = end
        norm = float(np.linalg.norm(accum))
        change = abs(previous - norm)
        maximum = max(maximum, change)
        if previous == 0:
            previous = norm
            k += 1
            continue
        ratio = change / maximum if maximum else 1.
        trace.append([T, norm, change, maximum, ratio])
        if T >= te and ratio <= 1e-11:
            return dict(time_s=T, reference=maximum, ratio=ratio), np.array(trace)
        previous, last = norm, T
        k = int(np.searchsorted(t, last + period, side='right'))
    return None, np.array(trace)


def export_csv(path, record):
    """Keep nested witnesses and bracket values in explicit JSON-valued cells."""
    def json_value(value):
        """Convert nested NumPy values and complex numbers to JSON values."""
        if isinstance(value, np.ndarray):
            return json_value(value.tolist())
        if isinstance(value, np.generic):
            return json_value(value.item())
        if isinstance(value, complex):
            return [value.real, value.imag]
        if isinstance(value, dict):
            return {key: json_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_value(item) for item in value]
        return value

    rows = record.get('stops', [])
    fields = sorted(set().union(*(r.keys() for r in rows))) if rows else ['status', 'verdict']
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows or [dict(status=record['status'])]:
            writer.writerow({key: json.dumps(json_value(value), ensure_ascii=False)
                             if isinstance(value, (dict, list, tuple, complex, np.ndarray, np.generic))
                             else value for key, value in row.items()})


def main():
    """Separate the historical comparator environment from modern identification."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--export-only', type=Path)
    parser.add_argument('--case4', type=Path)
    parser.add_argument('--case5', type=Path)
    parser.add_argument('--board', type=Path)
    parser.add_argument('--n8-peer', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--board-gate-only', action='store_true')
    args = parser.parse_args()
    if args.export_only:
        results = read(args.export_only)
        args.out.mkdir(parents=True, exist_ok=True)
        for name in ('case4', 'case5'):
            export_csv(args.out / (name + '.csv'), results[name])
        return
    if any(value is None for value in (args.case4, args.case5, args.board)):
        parser.error('--case4, --case5 and --board are required unless --export-only is used')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.board_gate_only:
        board_gate(args.case4, args.board, args.out)
        return
    case4_out, case5_out = args.out / 'case4', args.out / 'case5'
    case4_out.mkdir(exist_ok=True)
    case5_out.mkdir(exist_ok=True)
    results = dict(case4=case4_analysis(args.case4, args.out / 'case4_comparator.json', case4_out, args.n8_peer),
                   case5=case5_analysis(args.case5, case5_out))
    n1.write(args.out / 'cases45.json', results)
    for name in ('case4', 'case5'):
        export_csv(args.out / (name + '.csv'), results[name])
    print('N1_CASES45_CODE_COMPLETE', {name: results[name]['status'] for name in ('case4', 'case5')}, flush=True)


if __name__ == '__main__':
    main()
