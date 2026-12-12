'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

import n13a_coeffs as coeffs
from n13a_runner import build_gate, precision_gate

CUTS = (1., 1.5, 2., 3., 4., 5., 6., 16.)
EMPTY_NOTE = ''
PREFIX = ("At αT = 1, 1.5, 2, 3, 4, 5 and 6 on the manuscript's cavity (box, fill and port), "
          'Richardson-extrapolated three-point differences, which use the nominal run and the realized coefficient steps, '
          'give the same relative truncation error as forward-mode AD of the same truncated run, each against its own '
          '16τ value, to within a tenth of it')
PASS = (PREFIX + ". This holds on rfx's graded path in float32, on which the paper's cavity numbers were computed, "
        "and on rfx's uniform path with float64 fields; the E-update coefficients are formed from float32 material values "
        'on both paths. The converged derivatives agree within {deltas}. openEMS and Meep are covered by their step-halving rows.')
PATHS = dict(A='uniform path with float64 fields', B='graded path in float32')


class Refused(RuntimeError):
    'Numerical simulation or post-processing.'


class DeclaredStop(Refused):
    'Numerical simulation or post-processing.'


def quotient(numerator, denominator):
    """Return undefined as NaN internally; JSON and CSV publish it as null/empty."""
    if denominator == 0 or not np.isfinite(denominator) or not np.isfinite(numerator):
        return float('nan')
    return numerator / denominator


def bars(ad, richardson):
    """C7 complex relative errors and independent long-record agreement."""
    ad, richardson = np.asarray(ad, complex), np.asarray(richardson, complex)
    if ad.shape != (8,) or richardson.shape != (8,):
        raise Refused('C7 requires the eight K4 cuts')
    za = np.array([quotient(g - ad[-1], ad[-1]) for g in ad], complex)
    zr = np.array([quotient(g - richardson[-1], richardson[-1]) for g in richardson], complex)
    eps_ad, eps_fd = abs(za), abs(zr)
    difference = abs(zr - za)
    limits = .1 * eps_ad
    met = np.isfinite(difference[:7]) & np.isfinite(limits[:7]) & (difference[:7] <= limits[:7])
    delta = np.array([abs(quotient(r - a, a)) for r, a in zip(richardson, ad)])
    long_met = bool(np.isfinite(delta[-1]) and delta[-1] <= 1.e-2)
    return dict(epsilon_g_AD=eps_ad, epsilon_g_FD=eps_fd, complex_error_AD=za,
                complex_error_FD=zr, complex_bar_difference=difference, complex_bar_limit=limits,
                met=met.tolist(), long_met=long_met, delta=delta, meets=bool(all(met) and long_met))


def diagnostics(s0, ad, signed, steps, probe_s, probe_g):
    """Q1/C2/C7/C8/Q5 arithmetic; every vector follows the K4 cut order."""
    gs = [coeffs.three_point(s0, signed[s['k']], signed[-s['k']], s['h_plus'], s['h_minus'])
          for s in steps]
    r12 = coeffs.richardson(gs[0], gs[1], steps[0]['v'], steps[1]['v'])
    r23 = coeffs.richardson(gs[1], gs[2], steps[1]['v'], steps[2]['v'])
    result = bars(ad, r12)
    result.update(S_T=s0, G_AD=ad, S_probe=probe_s, G_probe=probe_g,
                  S_signed={str(k): s for k, s in signed.items()}, G_k=gs, R_12=r12, R_23=r23,
                  d1=np.array([abs(quotient(b - c, a)) for b, c, a in zip(gs[2], gs[1], ad)]),
                  d2=np.array([abs(quotient(b - c, a)) for b, c, a in zip(gs[1], gs[0], ad)]),
                  d_R=np.array([abs(quotient(b - c, a)) for b, c, a in zip(r23, r12, ad)]),
                  epsilon_g_FD_k1=np.array([abs(quotient(g - gs[0][-1], gs[0][-1])) for g in gs[0]]),
                  epsilon_g_FD_k2=np.array([abs(quotient(g - gs[1][-1], gs[1][-1])) for g in gs[1]]))
    for label, probe, nominal in [('S', probe_s, s0), ('G', probe_g, ad)]:
        result['probe_' + label] = np.array([abs(quotient(np.max(abs(probe[:i + 1] - nominal[:i + 1])), nominal[i]))
                                           for i in range(8)])
    return result


def number(value):
    """Fill a numerical sentence field without suppressing undefined values."""
    return format(float(value), '.3g') if value is not None and np.isfinite(value) else 'undefined'


def cut_list(values):
    'Numerical simulation or post-processing.'
    return ', '.join(format(x, 'g') for x in values)


def missed_clause(arm, result):
    """C9's met/missed form with its special empty-met wording."""
    met = [x for x, ok in zip(CUTS[:7], result['met']) if ok]
    missed = [x for x, ok in zip(CUTS[:7], result['met']) if not ok]
    start = 'On the ' + PATHS[arm] + ' they '
    if not met:
        text = 'The ' + PATHS[arm] + ' meets the tolerance at no αT of 1-6'
    else:
        text = start + 'agree to that tolerance at αT ' + cut_list(met)
        if missed:
            text += ' and not at αT ' + cut_list(missed)
    if not result['long_met']:
        text += '; the converged derivatives differ by ' + number(result['delta'][-1])
    return text + '; δ, d1, d2, d_R, M and the probe are given, and no cause is named.'


def outcome(arms):
    'Numerical simulation or post-processing.'
    a, b = arms['A'], arms['B']
    result = dict(verdict=EMPTY_NOTE, sentence=None, return_to_desk=False)
    if a.get('reader_refusal'):
        return dict(result, case='reader refusal', stops={'A': a['stop']}, return_to_desk=True)
    if a.get('stop'):
        return dict(result, case='arm-A stop', stops={'A': a['stop']}, return_to_desk=True)
    if b.get('stop'):
        if a['meets']:
            text = (PREFIX + ", on rfx's uniform path with float64 fields and coefficients formed from float32 material values; "
                    'the converged derivatives agree within ' + number(a['delta'][-1]) + '.')
        else:
            text = missed_clause('A', a)
        return dict(result, case='arm-B stop', sentence=text +
                    ' The graded float32 path the paper used was not checked: ' + b['stop'].rstrip('.') + '.',
                    stops={'B': b['stop']}, return_to_desk=True)
    if a['meets'] and b['meets']:
        return dict(result, case='both meet', sentence=PASS.format(
            deltas='arm A: ' + number(a['delta'][-1]) + '; arm B: ' + number(b['delta'][-1])))
    if a['meets'] != b['meets']:
        good, bad = ('A', 'B') if a['meets'] else ('B', 'A')
        text = ("On rfx's " + PATHS[good] + ', differences and AD of the same truncated run give the same relative truncation '
                'error to within a tenth of it at αT 1, 1.5, 2, 3, 4, 5 and 6; the converged derivatives agree within ' +
                number(arms[good]['delta'][-1]) + '. ' + missed_clause(bad, arms[bad]))
        return dict(result, case='one meets', sentence=text, return_to_desk=True)
    return dict(result, case='both miss', sentence=missed_clause('A', a) + ' ' + missed_clause('B', b), return_to_desk=True)


def read_json(path):
    """Read JSON without allowing executable object serialization."""
    return json.loads(Path(path).read_text())


def spectra(directory, tangent, frequency=coeffs.FREQUENCY, alpha=coeffs.ALPHA):
    'Numerical simulation or post-processing.'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from native_stops.n8_analyse import dft, wire
    directory = Path(directory)
    metadata = read_json(directory / 'reference.json')
    dt = metadata['dt_s']
    if not math.isfinite(dt) or dt <= 0:
        raise Refused('nonpositive or nonfinite record dt')
    cuts = [int(math.floor(x / alpha / dt + .5)) for x in CUTS]
    with np.load(directory / 'reference.npz', allow_pickle=False) as saved:
        y = np.asarray(saved['y'][:, :2], np.float64)
        dy = np.asarray(saved['dy0'][:, :2], np.float64) if tangent else np.zeros_like(y)
        if 'metadata_json' in saved and json.loads(str(saved['metadata_json'])) != metadata:
            raise Refused('NPZ/JSON metadata differ')
    if min(cuts) < 1 or max(cuts) > len(y) or dy.shape != y.shape or not np.all(np.isfinite(y)) or not np.all(np.isfinite(dy)):
        raise Refused('invalid record shape, samples, or cut coverage')
    frequencies = np.array([frequency], np.float64)
    transformed = dft(y, dy, dt, frequencies, set(cuts))
    pairs = [wire(*transformed[n], frequencies, dt) for n in cuts]
    s = np.array([pair[0][0] for pair in pairs], complex)
    g = np.array([pair[1][0] for pair in pairs], complex)
    return s, g, cuts, metadata


def coefficient_samples(classes, nominal_classes):
    """Read actual coefficients on every nominal class's physical edge set."""
    by_site = {tuple(site): row['nominal'] for row in classes for site in row['sites']}
    if set(by_site) != {tuple(site) for row in nominal_classes for site in row['sites']}:
        raise Refused('K3 recorded coefficient edge sets differ')
    result = []
    for row in nominal_classes:
        values = [by_site[tuple(site)] for site in row['sites']]
        if any(value != values[0] for value in values):
            raise DeclaredStop('Q2 nominal coefficient class splits in acquisition')
        result.append(values[0])
    return result


def record_gate(arm, meta, kind, choice, k=None, sign=None):
    """Bind acquisitions to their request, native audit and committed choice."""
    spec = meta['spec']
    if spec['arm'] != arm or spec['kind'] != kind or spec['amplitude'] != (1.1 if kind == 'probe' else 1.):
        raise Refused('acquisition arm, kind or amplitude differs')
    expected_epsilon = coeffs.EPS_FILL if k is None else coeffs.EPS_FILL + (k if sign == '+' else -k) * coeffs.DELTA
    if spec['epsilon'] != expected_epsilon or spec['sigma'] != 'nominal':
        raise Refused('K9 acquisition epsilon or fixed sigma differs')
    if meta['build']['rfx_commit'] != coeffs.RFX_SHA or meta['build']['scene_commit'] != coeffs.SCENE_SHA:
        raise Refused('acquisition source provenance differs')
    if meta['build']['fill']['realized']['eps_r_values_on_fill'] != [expected_epsilon]:
        raise Refused('K9 realized fill differs')
    audit = meta['precision_audit']
    if not audit['passed']:
        raise Refused('A3(b) precision audit failed')
    precision_gate(arm, audit['fields'], audit['updates'], audit['records'], audit['coefficient_dtypes'])
    if arm == 'B':
        if meta['build'].get('k1b_replica_equals_cpu_chain') is not True:
            raise Refused('K1-B replica/CPU chain audit failed')
        coeffs.k1b_entries_gate(meta['build'].get('k1b', {}).get('differences'))
        replica_passed = True
    else:
        replica_passed = meta['build']['coefficient_replica_bit_equal']
    if not replica_passed or not meta['native_readout']['coefficient_bit_equal_to_K1']:
        raise Refused('K1 native coefficient audit failed')
    if meta['dt_s'] != choice['build']['grid']['dt_s']:
        raise Refused('record and coefficient-choice dt differ')
    if arm == 'B' and meta['build']['device_name'] != choice['build']['device_name']:
        raise Refused('C6 acquisition and choice device classes differ')
    if k is not None and (spec['k'] != k or spec['sign'] != sign):
        raise Refused('signed acquisition rung differs')


def analyse_arm(arm, inputs):
    """Read one arm, using actual run Cb values and a previously selected step."""
    if inputs.get('stop'):
        return dict(arm=arm, stop=inputs['stop'], verdict=EMPTY_NOTE)
    choice_path = Path(inputs['choice'])
    choice = read_json(choice_path)
    if choice['arm'] != arm:
        raise Refused('choice arm differs')
    if choice.get('stop') or choice.get('chosen') is None:
        return dict(arm=arm, stop=choice.get('stop', 'empty eligible set'), choice=choice, verdict=EMPTY_NOTE)
    r3 = {}
    if arm == 'A':
        twin = read_json(inputs['twin_comparator'])
        original = read_json(inputs['r3_original'])
        r3 = dict(passed=twin['passed'], link1_passed=twin['link1']['passed'],
                  link2_passed=twin['link2']['passed'], S11_relative=original['S11_relative'])
        failed = [key for key in ('passed', 'link1_passed', 'link2_passed') if r3[key] is not True]
        if not r3['S11_relative'] <= 1.e-3:
            failed.append('S11_relative')
        if failed:
            return dict(arm=arm, stop='R3 failed: ' + ', '.join(failed), r3=r3, verdict=EMPTY_NOTE)
    chosen = next(row for row in choice['candidates'] if row['k1'] == choice['chosen'])
    if not chosen['eligible']:
        raise Refused('committed chosen candidate is ineligible')
    s0, ad, cuts, nominal = spectra(inputs['nominal'], True)
    ps, pg, pcuts, probe = spectra(inputs['probe'], True)
    record_gate(arm, nominal, 'nominal-tangent', choice)
    record_gate(arm, probe, 'probe', choice)
    reference = read_json(Path(inputs['n8_record']) / 'build.json')
    build_gate(arm, nominal['build'], reference, coeffs.EPS_FILL)
    build_gate(arm, probe['build'], reference, coeffs.EPS_FILL)
    samples0 = coefficient_samples(nominal['coefficient_classes'], choice['classes'])
    if samples0 != [row['real'] for row in choice['nominal']]:
        raise Refused('choice and acquired nominal coefficients differ')
    fill = next(i for i, row in enumerate(choice['classes']) if row['fill'])
    signed, steps, evidence = {}, [], {}
    digest = hashlib.sha256(choice_path.read_bytes()).hexdigest()
    for step_choice in chosen['steps']:
        k = step_choice['k']
        pair = {}
        for sign, multiplier in [('+', 1), ('-', -1)]:
            directory = inputs['differences'][str(multiplier * k)]
            s, _, run_cuts, metadata = spectra(directory, False)
            record_gate(arm, metadata, 'diff', choice, k, sign)
            if metadata['spec']['choice_sha256'] != digest:
                raise Refused('difference was acquired with a different choice file')
            build_gate(arm, metadata['build'], reference, metadata['spec']['epsilon'])
            pair[sign] = coefficient_samples(metadata['coefficient_classes'], choice['classes'])
            signed[multiplier * k] = s
            evidence[str(multiplier * k)] = dict(directory=str(directory), cuts=run_cuts,
                                               coefficients=pair[sign], build=metadata['build'])
        step = coeffs.half_steps(samples0[fill][1], pair['+'][fill][1], pair['-'][fill][1], choice['dpdq'])
        if any(step[key] != step_choice[key] for key in ('h_plus', 'h_minus', 'v')):
            raise Refused('realized acquisition half-steps differ from committed choice')
        live = [i for i, row in enumerate(choice['classes']) if not row['held_by_pec']]
        changes = [[pair['+'][i][c] - pair['-'][i][c] for c in range(2)] for i in live]
        if changes != [[term[0] for term in row] for row in step_choice['class_changes']]:
            raise Refused('actual coefficient changes differ from committed M table')
        step.update(k=k, fill_Ca=[pair['-'][fill][0], samples0[fill][0], pair['+'][fill][0]])
        steps.append(step)
    if any(not math.isfinite(s[key]) or s[key] <= 0 for s in steps for key in ('h_plus', 'h_minus', 'v')) or not steps[0]['v'] < steps[1]['v'] < steps[2]['v']:
        raise Refused('C2 invalid realized steps')
    if nominal['build']['coefficient_dtypes'][0][0] == 'float32' and any(len(set(s['fill_Ca'])) != 1 for s in steps[:2]):
        raise DeclaredStop('C4 acquired fill Ca changes')
    old_s, old_g, old_cuts, _ = spectra(inputs['n8_record'], True)
    result = diagnostics(s0, ad, signed, steps, ps, pg)
    if arm == 'B':
        actual_probe = coeffs.probe_error(dict(s1=s0, s11=ps, g_ad=ad), steps)
        if actual_probe != chosen['probe']:
            raise Refused('C6 acquired nominal/probe differs from committed selection terms')
    result.update(arm=arm, verdict=EMPTY_NOTE, alpha_T=CUTS, realized_alpha_T=np.array(cuts) * nominal['dt_s'] * coeffs.ALPHA,
                  cuts=cuts, probe_cuts=pcuts, dt_s=nominal['dt_s'], steps=steps,
                  coefficient_dtype=nominal['build']['coefficient_dtypes'], choice=choice,
                  chosen=chosen, M=chosen['M'], inverse_Qd=chosen['inverse_Qd'], acquisitions=evidence,
                  stored_S=old_s, stored_G=old_g, stored_cuts=old_cuts,
                  probe_label='amplitude-rescaling discrepancy in ' + ('float64' if arm == 'A' else 'float32'),
                  probe_caveat='descriptive; neither an absolute rounding bound nor a noise bound for the difference pairs',
                  inputs=inputs, choice_sha256=digest, r3=r3)
    return result


def safe(value):
    """Encode complex values as [real, imag]; undefined quantities become null."""
    if isinstance(value, dict):
        return {key: safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, (tuple, list)):
        return [safe(item) for item in value]
    if isinstance(value, (complex, np.complexfloating)):
        return [safe(float(value.real)), safe(float(value.imag))]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def write_csv(path, arm):
    'Numerical simulation or post-processing.'
    if arm.get('stop'):
        rows = [dict(stop=arm['stop'], verdict=EMPTY_NOTE)]
    else:
        rows = []
        vectors = ('S_T', 'G_AD', 'R_12', 'R_23', 'delta', 'd1', 'd2', 'd_R', 'epsilon_g_AD',
                   'epsilon_g_FD', 'epsilon_g_FD_k1', 'epsilon_g_FD_k2', 'complex_error_AD',
                   'complex_error_FD', 'complex_bar_difference', 'complex_bar_limit', 'probe_S', 'probe_G',
                   'stored_S', 'stored_G', 'S_probe', 'G_probe')
        for i, x in enumerate(CUTS):
            row = dict(alpha_T=x, realized_alpha_T=arm['realized_alpha_T'][i], steps=arm['cuts'][i],
                       time_s=arm['cuts'][i] * arm['dt_s'], frequency_hz=coeffs.FREQUENCY,
                       M=arm['M'], inverse_Qd=arm['inverse_Qd'], long_met=arm['long_met'],
                       complex_bar_met=arm['met'][i] if i < 7 else None, verdict=EMPTY_NOTE)
            for key in vectors:
                value = arm[key][i]
                if np.iscomplexobj(value):
                    row[key + '_real'], row[key + '_imag'] = value.real, value.imag
                else:
                    row[key] = value
            for rung, step in enumerate(arm['steps']):
                label = 'k' + str(rung + 1)
                row[label] = step['k']
                for key in ('h_plus', 'h_minus', 'v'):
                    row[label + '_' + key] = step[key]
                value = arm['G_k'][rung][i]
                row['G_' + label + '_real'], row['G_' + label + '_imag'] = value.real, value.imag
                for sign, signed_k in [('plus', step['k']), ('minus', -step['k'])]:
                    value = arm['S_signed'][str(signed_k)][i]
                    row['S_' + label + '_' + sign + '_real'] = value.real
                    row['S_' + label + '_' + sign + '_imag'] = value.imag
            rows.append(safe(row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    'Numerical simulation or post-processing.'
    from native_stops.n8_analyse import dft, wire
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.inputs)
    arms = {}
    for arm in ('A', 'B'):
        try:
            arms[arm] = analyse_arm(arm, manifest[arm])
        except DeclaredStop as exc:
            arms[arm] = dict(arm=arm, stop=str(exc), verdict=EMPTY_NOTE, inputs=manifest[arm])
        except (Refused, coeffs.Refused) as exc:
            arms[arm] = dict(arm=arm, stop=str(exc), reader_refusal=True, verdict=EMPTY_NOTE, inputs=manifest[arm])
    report = dict(arms=arms, outcome=outcome(arms), verdict=EMPTY_NOTE,
                  frequency_hz=coeffs.FREQUENCY, alpha_per_s=coeffs.ALPHA,
                  input_manifest=str(args.inputs), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'n13a_analysis.json').write_text(json.dumps(safe(report), indent=2, allow_nan=False) + '\n')
    for arm in ('A', 'B'):
        write_csv(args.out / ('n13a_analysis_' + arm + '.csv'), arms[arm])
    print('N13_ANALYSIS_WRITTEN', args.out, 'verdict:', EMPTY_NOTE)


if __name__ == '__main__':
    main()
