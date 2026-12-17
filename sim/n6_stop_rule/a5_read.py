'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from a5_common import P2_EVALUATIONS, candidates, long_decision, match_pole, r_failure_kinds


def rows_by_k(state):
    """Index final runs by evaluated design, never by optimizer update count."""
    return {r['evaluation']: r for r in state.get('evaluations', [])}


def incomplete(state, last=80):
    """Name the last completed design and the pending or terminating evaluation."""
    rows = rows_by_k(state)
    if set(range(last + 1)).issubset(rows) and not state.get('stopped'):
        return None
    terminal = state.get('terminal') or {}
    return dict(last_evaluation=max(rows, default=None),
        terminating_evaluation=terminal.get('evaluation', state.get('evaluation', 0)),
        cause=terminal.get('cause') or state.get('stopped') or
              (state.get('guard') or {}).get('message') or
              (state.get('pending') or {}).get('error') or 'incomplete output')


def validate_long(state, last):
    """Recheck every long run and final witness, then track the final-run poles."""
    previous = None
    rows = rows_by_k(state)
    for k in range(last + 1):
        runs = [r for r in state.get('runs', []) if r['evaluation'] == k]
        if k not in rows or not runs:
            return dict(evaluation=k, condition='incomplete long arm', detail=incomplete(state, last))
        if len(runs) > 2:
            return dict(evaluation=k, condition='more than one long corrective rerun')
        for index, run in enumerate(runs):
            _, outcome = long_decision(run, index > 0)
            if outcome not in (None, 'accepted'):
                return dict(evaluation=k, condition=outcome, run=run['run'])
            if index < len(runs) - 1 and outcome == 'accepted':
                return dict(evaluation=k, condition='rerun after accepted long run')
        if long_decision(runs[-1], len(runs) > 1)[1] != 'accepted':
            return dict(evaluation=k, condition='final long run below alpha T 14')
        pole, error = match_pole(previous, candidates(rows[k]))
        if error:
            return dict(evaluation=k, condition='pole identity: ' + error)
        previous = pole
    return None


def step0_read(state, scene='round28'):
    """Read final-run alpha,f,Q and dJ/dell before permitting any arm.

    The original step-0 alpha-ratio test is inclusive at 0.9; revision 1
    additionally requires Q_half/Q_zero > 1.10. L's later alpha test is strict.
    """
    failure = validate_long(state, 1)
    rows = rows_by_k(state)
    report = dict(passed=False, validity=failure,
        designs=[dict(evaluation=k, params=r['params'], alpha_id=r['alpha_id'],
                      f_id=r['f_id'], Q=r['Q'], dJ_dell=r['gradient'][-1]) for k, r in sorted(rows.items())])
    if failure:
        report['outcome'] = 'precondition failed; no arm runs under this declaration'
        return report
    report.update(alpha_ratio=rows[1]['alpha_id'] / rows[0]['alpha_id'], Q_ratio=rows[1]['Q'] / rows[0]['Q'])
    report['passed'] = (scene == 'round23' or report['alpha_ratio'] <= .9) and report['Q_ratio'] > 1.10
    report['outcome'] = ('step 0 permits arms' if report['passed'] else
                         'precondition failed; no arm runs under this declaration; a changed design requires a new predeclaration')
    return report


def history(state):
    """Export the full per-run evidence, including discarded runs and refusals."""
    return [dict(evaluation=r['evaluation'], run=r['run'], n=r['n'], T_s=r['T_s'],
        params=r['params'], J=r['J'], gradient=r['gradient'], alpha_id=r['alpha_id'],
        f_id=r['f_id'], Q=r['Q'], candidate_poles=candidates(r),
        witness=r.get('check'), accepted=r['accepted'], cause=r['cause'],
        run_kind=r['run_kind'], outcome=r.get('outcome'), memory_refusals=r.get('memory_refusals', []),
        memory_bound_bytes=r.get('memory_bound_bytes'), attempts=r.get('attempts', 1))
        for r in state.get('runs', [])]


def arm_summary(state):
    'Simulation input or numerical reduction.'
    rows = rows_by_k(state)
    change = (rows[80]['alpha_id'] / rows[0]['alpha_id'] - 1 if 80 in rows and 0 in rows and
              rows[80]['alpha_id'] is not None and rows[0]['alpha_id'] is not None else 'unavailable')
    return dict(total_steps=sum(r['n'] for r in state.get('runs', [])), alpha_change=change,
                alpha_change_percent=100 * change if isinstance(change, float) else 'unavailable',
                incomplete=incomplete(state), history=history(state),
                operational_retries=state.get('operational_retries', []),
                pole_identity_reports=[dict(evaluation=r['evaluation'], condition=r.get('pole_identity'))
                                       for r in state.get('evaluations', []) if r.get('pole_identity')])


def p1_read(R):
    'Simulation input or numerical reduction.'
    failures = [dict(evaluation=r['evaluation'], kinds=r_failure_kinds(r),
                     condition=r.get('outcome'), memory_refusals=r.get('memory_refusals', []))
                for r in R.get('evaluations', []) if r_failure_kinds(r)]
    counts = Counter(kind for f in failures for kind in f['kinds'])
    return dict(passed=False if failures else 'unavailable' if incomplete(R) else True,
                counts={kind: counts[kind] for kind in ('witness', 'alpha', 'no candidate', 'identification memory')},
                failures=failures)


def compare_parameters(A, L, bars):
    'Simulation input or numerical reduction.'
    a, ref = rows_by_k(A), rows_by_k(L)
    differences, mismatch = [], []
    for k in P2_EVALUATIONS:
        if k not in a or k not in ref:
            return dict(passed='unavailable', incomplete=incomplete(A))
        delta = np.abs(np.asarray(a[k]['params']) - ref[k]['params'])
        differences.append(dict(evaluation=k, absolute=delta.tolist(), within=(delta <= bars).tolist()))
        pole, error = match_pole(None, candidates(ref[k]))
        if error is None:
            _, error = match_pole(pole, candidates(a[k]))
        if error:
            mismatch.append(dict(evaluation=k, condition=error))
    maximum = np.max([d['absolute'] for d in differences], axis=0)
    departure = next((d for d in differences if not all(d['within'])), None)
    first = None if departure is None else departure['evaluation']
    return dict(passed=departure is None, bars=bars.tolist(), differences=differences,
                largest_per_component=maximum.tolist(), first_departure=departure,
                pole_mismatches=mismatch,
                run_length_history_around_departure=None if first is None else
                    {name: [r for r in history(state) if first - 1 <= r['evaluation'] <= first + 1]
                     for name, state in (('R', A), ('L', L))})


def read(step0, R, L, F, scene='round28'):
    """Gate step 0, L validity/identity and precondition before reading P1 and P2."""
    summaries = {name: arm_summary(state) for name, state in (('R', R), ('L', L), ('F', F))}
    runsR = R.get('runs', [])
    counts = Counter(r['run_kind'] for r in runsR)
    report = dict(step0=step0_read(step0, scene), arms=summaries, P1='not read', P2='not read',
        R_reruns=dict(evaluation0_checks=sum(r['evaluation'] == 0 and r['run_kind'] == 'check' for r in runsR),
                     corrective_reruns=counts['corrective rerun'], operational_retries=len(R.get('operational_retries', []))),
        cost_ratios={f'R_over_{name}': summaries['R']['total_steps'] / summaries[name]['total_steps']
                     if summaries[name]['total_steps'] and not summaries[name]['incomplete'] and not summaries['R']['incomplete']
                     else 'unavailable' for name in ('L', 'F')},
        reading_limit='L is a longer-record comparator at alpha_id*T >= 14 with a passing witness; gradient accuracy, including dJ/dell, is not checked independently; P2 samples eight evaluations.')
    report['R_reruns']['evaluation0_check_repeats'] = max(0, report['R_reruns']['evaluation0_checks'] - 1)
    frows = rows_by_k(F)
    f_incomplete = incomplete(F)
    undefined = any(r['alpha_id'] is None for r in frows.values())
    report['F'] = dict(incomplete=f_incomplete, comparisons='unavailable' if f_incomplete else 'pending',
        largest_shortfall='unavailable' if f_incomplete or undefined else
            max((max(0., 6.64 - r['alpha_id'] * r['T_s']) for r in frows.values()), default='unavailable'))
    if not report['step0']['passed']:
        report['outcome'] = report['step0']['outcome']
        return report
    invalidL = validate_long(L, 80)
    report['L_validity'] = invalidL or 'valid'
    if invalidL:
        report['outcome'] = 'not read: arm L invalid or pole identity out of scope'
        return report
    lrows = rows_by_k(L)
    alpha_ratio, q_ratio = lrows[80]['alpha_id'] / lrows[0]['alpha_id'], lrows[80]['Q'] / lrows[0]['Q']
    report['precondition'] = dict(alpha_ratio=alpha_ratio, Q_ratio=q_ratio, passed=alpha_ratio < .9 and q_ratio > 1.10)
    bars = np.maximum(.02 * np.abs(np.asarray(lrows[80]['params']) - lrows[0]['params']), 1e-4)
    if not f_incomplete:
        report['F']['comparisons'] = compare_parameters(F, L, bars)
        report['F']['comparisons'].pop('passed', None)
        report['F']['comparisons'].pop('bars', None)
        report['F']['comparisons'].pop('first_departure', None)
        report['F']['comparisons'].pop('run_length_history_around_departure', None)
        for delta in report['F']['comparisons'].get('differences', []):
            delta.pop('within', None)
    if not report['precondition']['passed']:
        report['outcome'] = 'precondition failed: the path does not answer A5; P1 and P2 not read'
        return report
    report['P1'] = p1_read(R)
    if incomplete(R):
        report['P2'] = dict(passed='unavailable', **incomplete(R))
        report['outcome'] = 'not read for P2: arm R incomplete; any declared P1 failure stands'
        return report
    report['P2'] = compare_parameters(R, L, bars)
    outcomes = []
    if report['P1']['passed'] is False:
        outcomes.append('P1 fails: name each failing condition and its count')
    if report['P2']['passed'] is False:
        outcomes.append('P2 fails: report first departure and surrounding run-length history; find the cause before any text')
    report['outcome'] = '; '.join(outcomes) if outcomes else (
        'precondition, P1 and P2 hold: Section VIII and the reply may replace "a path on which it changes more was not run" '
        'with the measured alpha change and largest parameter differences')
    return report


def figure(R, L, F, output):
    """Draw the three parameter paths, P2 bars, largest R-L delta, and alpha paths."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True, layout='constrained')
    reference = rows_by_k(L)
    bars = (np.maximum(.02 * np.abs(np.asarray(reference[80]['params']) - reference[0]['params']), 1e-4)
            if 0 in reference and 80 in reference else None)
    for label, state in (('R', R), ('L', L), ('F', F)):
        rows = sorted(state.get('evaluations', []), key=lambda r: r['evaluation'])
        x = [r['evaluation'] for r in rows]
        for c in range(3):
            axes[c].plot(x, [r['params'][c] for r in rows], label=label)
        axes[3].plot(x, [np.nan if r['alpha_id'] is None else r['alpha_id'] for r in rows], label=label)
    if bars is not None:
        for c in range(3):
            ks = [k for k in P2_EVALUATIONS if k in reference]
            axes[c].errorbar(ks, [reference[k]['params'][c] for k in ks], yerr=bars[c],
                             fmt='none', capsize=4, color='black', label='P2 bar about L')
        rrows = rows_by_k(R)
        comparisons = [(abs(rrows[k]['params'][c] - reference[k]['params'][c]), k, c)
                       for k in P2_EVALUATIONS if k in rrows for c in range(3)]
        if comparisons:
            largest, k, c = max(comparisons)
            axes[c].plot([k, k], [reference[k]['params'][c], rrows[k]['params'][c]], 'ko-', fillstyle='none')
            axes[c].annotate(f'largest |R−L| = {largest:.6g} at {k}',
                (k, rrows[k]['params'][c]), xytext=(8, 15), textcoords='offset points',
                ha='right' if k > 50 else 'left')
    for ax, label in zip(axes, ('t0', 't1', 'ell', 'alpha_id (1/s)'), strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
        ax.legend(loc='best')
    axes[-1].set_xlabel('evaluation')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    """Consume job-independent checkpoint outputs and save JSON, text and figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=['round28', 'round23'], default='round28')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    states = {}
    for name in ('step0', 'R', 'L', 'F'):
        path = args.root / name / 'checkpoint.json'
        states[name] = json.loads(path.read_text()) if path.exists() else dict(evaluations=[], runs=[])
    reader, plot = read, figure
    if args.scene == 'round23':
        from a5b_read import read as reader, figure as plot
    report = reader(states['step0'], states['R'], states['L'], states['F'])
    if args.scene == 'round23':
        coefficients = args.root / 'plumb/plumbing_ii.json'
        if coefficients.exists():
            from a5b_read import attach_coefficient_prediction
            receipt = json.loads(coefficients.read_text())
            attach_coefficient_prediction(report['step0'], receipt)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / 'a5_read.json').write_text(text + '\n')
    (args.out / 'a5_read.txt').write_text(report['outcome'] + '\n\n' + text + '\n')
    plot(states['R'], states['L'], states['F'], args.out / 'a5_paths.png')
    print(report['outcome'])


if __name__ == '__main__':
    main()
