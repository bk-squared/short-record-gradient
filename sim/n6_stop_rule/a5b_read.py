'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import math

import numpy as np

import a5_read as inherited
from a5_common import P2_EVALUATIONS, candidates, match_pole
from a5b_common import memory_request


def step0_read(state):
    'Simulation input or numerical reduction.'
    report = inherited.step0_read(state, scene='round23')
    rows = inherited.rows_by_k(state)
    for design in report['designs']:
        row = rows[design['evaluation']]
        pole, error = match_pole(None, candidates(row))
        design.update(gradient=row['gradient'], candidate_poles=candidates(row), tracked_pole=pole,
                      held_edges=row.get('held_edges'), device_kind=row.get('device_kind'),
                      identification_s=row.get('identification_s'),
                      identification_windows=row.get('identification_windows', []),
                      pole_identity=row.get('pole_identity', error or 'matched'))
    windows = [dict(evaluation=r['evaluation'], run=r['run'], **window)
               for r in state.get('runs', []) for window in r.get('identification_windows', [])]
    report.update(identification_windows=windows,
        resource_request=memory_request(windows) if windows else None,
        prediction=dict(alpha_ratio=.535, band=.003, gates_nothing=True,
                        band_status='original estimate; replaced by the plumbing Ca reading',
                        energy_fraction_formula='0.0706 + 0.9294 * exp(ell)',
                        Q_ratio=1.868, gradient_sign='negative',
                        comparison=report.get('alpha_ratio')))
    return report


def attach_coefficient_prediction(report, receipt):
    """Replace the original estimated band by the realized two-Ca prediction."""
    report['prediction_from_ca_read'] = receipt['predicted_step0_alpha_ratio_from_ca']
    report['deficit_steps_2m24'] = receipt['deficit_steps_2m24']
    report['prediction'].update(alpha_ratio=receipt['predicted_step0_alpha_ratio_from_ca'],
        band=None, band_status='replaced by measured Ca bits; this is not an uncertainty interval')


def last_valid_long(L):
    """Use L's last valid evaluation, including identity, when its end cannot be read."""
    last = None
    for k, row in sorted(inherited.rows_by_k(L).items()):
        if inherited.validate_long(L, k):
            break
        last = row
    rows = inherited.rows_by_k(L)
    change = (100 * (last['alpha_id'] / rows[0]['alpha_id'] - 1)
              if last is not None and 0 in rows else None)
    return dict(evaluation=None if last is None else last['evaluation'], alpha_change_percent=change)


def manuscript_case(report, states):
    """Select Revision 1 item 7 and note N2, retaining overlapping P1/P2 outcomes."""
    measured = last_valid_long(states['L'])
    change = measured['alpha_change_percent']
    value = 'unavailable' if change is None else f'{change:.6g}%'
    path = (f'A path with varying whole-fill loss was run on the single-pole filter; '
            f'the measured alpha change on L was {value} at evaluation {measured["evaluation"]}.')
    arms_ran = any(state.get('evaluations') or state.get('runs') for state in states.values())
    if not report['step0']['passed'] and not arms_ran:
        return dict(cases=['step0_failed_no_arms'], action='keep',
                    text='a path on which it changes more was not run', measured_L=measured)
    p1, p2 = report['P1'], report['P2']
    p1_failed = isinstance(p1, dict) and p1['passed'] is False
    p2_failed = isinstance(p2, dict) and p2['passed'] is False
    p2_unavailable = isinstance(p2, dict) and p2['passed'] == 'unavailable'
    cases, texts = [], [path]
    if p1_failed:
        cases.append('P1_failed')
        conditions = ', '.join(f'{kind}: {count}' for kind, count in p1['counts'].items() if count)
        texts.append(f'The rule failed to stop {len(p1["failures"])} times ({conditions}).')
    if p2_failed:
        cases.append('P2_failed')
        texts.append('P2 departed at evaluation ' + str(p2['first_departure']['evaluation']) +
                     '; find the cause before any manuscript text is changed.')
    if p2_unavailable or not isinstance(p2, dict) or not isinstance(p1, dict):
        cases.append('not_read_after_arms')
        cause = (report['L_validity'] if isinstance(report.get('L_validity'), dict) else
                 dict(cause=p2['cause'], last_evaluation=p2['last_evaluation'],
                      terminating_evaluation=p2['terminating_evaluation']) if p2_unavailable else report['outcome'])
        texts.append('This path could not be read: ' + str(cause) + '.')
    if not cases:
        cases.append('passed')
        texts.append('The rule followed L within the declared component bars; largest component differences: ' +
                     str(p2['largest_per_component']) + '.')
    return dict(cases=cases, action='find_cause_before_text' if p2_failed else 'propose_revision',
                text=' '.join(texts), measured_L=measured,
                approval='')


def predictions(state):
    """Put energy-fraction and per-update predictions beside their measured values."""
    rows = sorted(state.get('evaluations', []), key=lambda r: r['evaluation'])
    alpha0 = rows[0]['alpha_id'] if rows else None
    previous = None
    values = []
    for row in rows:
        alpha = row['alpha_id']
        values.append(dict(evaluation=row['evaluation'], ell=row['params'][-1],
            energy_fraction_alpha_ratio=.0706 + .9294 * math.exp(row['params'][-1]),
            measured_alpha_ratio=alpha / alpha0 if alpha is not None and alpha0 else None,
            measured_alpha_ratio_to_previous=alpha / previous['alpha_id'] if
                previous is not None and previous['alpha_id'] and alpha is not None else None,
            measured_ell_update=None if previous is None else row['params'][-1] - previous['params'][-1],
            measured_alpha_T=None if alpha is None else alpha * row['T_s']))
        previous = row
    return values


def read(step0, R, L, F):
    'Simulation input or numerical reduction.'
    report = inherited.read(step0, R, L, F, scene='round23')
    report['step0'] = step0_read(step0)
    states = dict(R=R, L=L, F=F)
    report['scene'] = 'round23'
    report['parameter_components'] = [f'epsilon_{i}' for i in range(1, 17)] + ['ell']
    for name, state in states.items():
        report['arms'][name]['history'] = [dict(row, **{key: source.get(key) for key in (
            'device_kind', 'held_edges', 'identification_s', 'identification_windows', 'peak_rss_bytes')})
            for row, source in zip(report['arms'][name]['history'], state.get('runs', []), strict=True)]
    report['predictions'] = dict(gates_nothing=True,
        energy_fraction='alpha_k/alpha_0 = 0.0706 + 0.9294 * exp(ell_k)',
        source='frozen alpha_L and N-10 alpha_d=7127940, alpha_ext=541485 per Design',
        max_abs_ell_update=.0158, min_alpha_ratio_per_update=.984,
        predicted_R_alpha_floor_reruns_after_zero=0, predicted_min_R_alpha_T=6.86,
        measured_R_alpha_floor_reruns_after_zero=sum(r['evaluation'] > 0 and r['cause'] == 'alpha below floor'
                                                     for r in R.get('runs', [])),
        predicted_L_reruns_after_zero=0, predicted_min_L_alpha_T=15.7,
        measured_L_reruns_after_zero=sum(r['evaluation'] > 0 and r['cause'] == 'long alpha corrective rerun'
                                         for r in L.get('runs', [])),
        second_candidate='A second passive candidate in the frozen window fails L uniqueness; not read.',
        paths={name: predictions(state) for name, state in states.items()})
    report['manuscript'] = manuscript_case(report, states)
    return report


def figure(R, L, F, output):
    """Show seventeen component paths with P2 bars and measured/predicted alpha ratios."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(6, 3, figsize=(15, 19), layout='constrained')
    axes = axes.ravel()
    reference = inherited.rows_by_k(L)
    bars = (np.maximum(.02 * np.abs(np.asarray(reference[80]['params']) - reference[0]['params']), 1e-4)
            if 0 in reference and 80 in reference else None)
    for name, state in (('R', R), ('L', L), ('F', F)):
        rows = sorted(state.get('evaluations', []), key=lambda r: r['evaluation'])
        ks = [r['evaluation'] for r in rows]
        for c in range(17):
            axes[c].plot(ks, [r['params'][c] for r in rows], label=name)
        predicted = predictions(state)
        line, = axes[-1].plot(ks, [np.nan if p['measured_alpha_ratio'] is None else p['measured_alpha_ratio']
                                  for p in predicted], label=name + ' measured')
        axes[-1].plot(ks, [p['energy_fraction_alpha_ratio'] for p in predicted], '--',
                      color=line.get_color(), label=name + ' prediction')
    if bars is not None:
        ks = [k for k in P2_EVALUATIONS if k in reference]
        for c in range(17):
            axes[c].errorbar(ks, [reference[k]['params'][c] for k in ks], yerr=bars[c],
                             fmt='none', color='black', capsize=3)
        rrows = inherited.rows_by_k(R)
        differences = [(abs(rrows[k]['params'][c] - reference[k]['params'][c]), k, c)
                       for k in P2_EVALUATIONS if k in rrows for c in range(17)]
        if differences:
            delta, k, c = max(differences)
            axes[c].plot([k, k], [reference[k]['params'][c], rrows[k]['params'][c]], 'ko-', fillstyle='none')
            axes[c].set_title(f'largest |R-L|={delta:.6g} at {k}')
    for c, ax in enumerate(axes):
        ax.set_ylabel(f'epsilon_{c + 1}' if c < 16 else 'ell' if c == 16 else 'alpha / alpha_0')
        ax.set_xlabel('evaluation')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(output, dpi=160)
    plt.close(fig)
