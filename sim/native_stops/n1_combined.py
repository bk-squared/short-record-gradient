"""Assemble stored native stops without replay, fitting, or physics verdicts."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n1-combined-cases45', 'n1-combined-fine', 'n1-combined-w-root'])

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

CASES45 = _public_input('n1-combined-cases45')
FINE = _public_input('n1-combined-fine')
W_ROOT = _public_input('n1-combined-w-root')
DEPTHS = ('d0.5', 'd1.0', 'd1.5', 'd2.0', 'd2.5')
NOT_APPLICABLE = 'not applicable (defined for case 5 only)'
N1 = ''
N8 = ''
RULES = {
    'range': N1 + '',
    'rfx_floor': N8 + '',
    'finite_difference_floor': N1 + '',
    'reference_limit': N1 + '' + NOT_APPLICABLE,
    'n8_comparator': N8 + ':38-41: d0.5 comparator gates the depth variation; read d0.5/comparator.json passed',
    'duplicate': '',
    'common_time': N1 + '',
    'case5_energy': N1 + '',
    'ratio': 'epsilon_g / estimate; use stored ratio where present, otherwise division of stored columns',
}
METADATA = {
    'case1': dict(structure='single-pole cavity filter', solver='rfx', port_type='wire', Q_d=4201.08, Q_d_at='9.5 GHz', metadata_source=N1 + ':17-23'),
    'case2': dict(structure='cavity', solver='openEMS', port_type='lumped', metadata_source=N1 + ':27-29'),
    'case3': dict(structure='2-D cavity', solver='Meep', port_type='point Ez source / field monitor', Q_d=3000, metadata_source=N1 + ':39-44'),
    'case4': dict(structure='cavity', solver='rfx', port_type='wire', Q_d=3048, Q_d_at='TM110 (approximate)', metadata_source=N1 + ':165,184-186'),
    'case5': dict(structure='patch', solver='openEMS', port_type='lumped', metadata_source=N1 + ':170'),
}
COPY_FIELDS = ('time_s', 'alpha_T', 'epsilon_g', 'estimate', 'D', 'D_g', 'floor',
               'status', 'verdict', 'eligible', 'deviation', 'self_epsilon_g',
               'common_epsilon_g', 'delta_T_s', 'native_runs', 'alpha_T_bracket',
               'bracket', 'lower_values', 'departure_from_estimate', 'reference_bound',
               'epsilon_S', 'magnitude_error_db')


def read(path):
    """Read only a named stored JSON source."""
    return json.loads(Path(path).read_text())


def share(row, revised):
    """Retain revised energy shares and original shares for other criteria."""
    criterion = row['criterion']
    if criterion.startswith(('energy', 'EndCriteria')):
        item = revised[criterion]
        return dict(w=item['w'], w_status=item['status'], w_reason=item['reason'])
    value = row.get('w')
    status = value.get('status') if isinstance(value, dict) else (
        'stored' if isinstance(value, (int, float)) else value)
    return dict(w=value, w_status=status, w_reason=None)


def assemble_row(record, source, meta, comparator, revised, fine=None):
    """Simulation input or post-processing routine."""
    row = dict(record=record, criterion=source['criterion'], **meta)
    row.update({key: source[key] for key in COPY_FIELDS if key in source})
    row.update({key: source['P_a_inputs'][key] for key in ('eligible', 'deviation') if key in source.get('P_a_inputs', {})})
    row.update(share(source, revised))
    reached = source.get('time_s') is not None and source.get('alpha_T') is not None
    if record == 'case5':
        reached = source['status'] == 'reached'
    floor_limited = False if reached else None
    reference_limited = None if record == 'case5' else NOT_APPLICABLE
    reasons = []
    if not reached:
        row['alpha_T'] = None
        reasons.append(source.get('status', 'not reached'))
    else:
        if record == 'case5':
            floor_limited = source['floor_limited']
            reference_limited = source['reference_limited']
            reasons.extend(source['exclusion_reasons'])
        elif record in ('case2', 'case3'):
            floor_limited = source['epsilon_g'] < 10 * source['floor']
            if floor_limited:
                reasons.append('not judged (below ten times the floor)')
        if floor_limited and not reasons:
            raise ValueError('floor-limited stop has no exclusion reason')
        if reference_limited is True and not reasons:
            raise ValueError('reference-limited stop has no exclusion reason')
        if not isinstance(source.get('epsilon_g'), (float, int)):
            reasons.append(source.get('status', 'cannot judge'))
    if not comparator['passed']:
        reasons.append(comparator.get('reason', 'comparator check'))
    row.update(floor_limited=floor_limited, reference_limited=reference_limited,
               reference_validated=comparator['passed'], in_range=not reasons,
               exclusion_reason='; '.join(reasons) if reasons else None)
    row['P_a_verdict'] = ('not applied' if record == 'case5' else
                          source.get('P_a_inputs', {}).get('status', source.get('status', source.get('verdict'))))
    row['stored_verdict'] = source.get('verdict')
    row['ratio'] = source.get('ratio')
    if reached and row['ratio'] is None and isinstance(source.get('estimate'), (int, float)):
        row['ratio'] = source['epsilon_g'] / source['estimate'] if source['estimate'] else None
    row['pair'] = 'common-time' if record in ('case2', 'case3') else None
    if fine is not None:
        row['fine_stop'] = fine['stop']
        row['departure_extrema'] = fine['departure_extrema']
    return row


def range_summary(rows):
    """Select stored extrema and retain each witness record and criterion."""
    selected = [row for row in rows if row['in_range']]
    def witness(row):
        return {key: row[key] for key in ('record', 'criterion', 'epsilon_g')}
    return dict(count=len(selected),
                min=witness(min(selected, key=lambda row: row['epsilon_g'])) if selected else None,
                max=witness(max(selected, key=lambda row: row['epsilon_g'])) if selected else None)


def summarize(rows):
    """Keep case 5 separate in every range grouping and verdict count."""
    result = {}
    for name, subset in [('cases1_4_with_n8', [r for r in rows if r['record'] != 'case5']),
                         ('case5', [r for r in rows if r['record'] == 'case5'])]:
        groups = {}
        for key in ('structure', 'port_type', 'Q'):
            groups[key] = {str(value): range_summary([r for r in subset if r[key] == value])
                           for value in dict.fromkeys(r[key] for r in subset)}
        result[name] = dict(overall=range_summary(subset), by=groups,
                            P_a_verdict_counts=dict(Counter(r['P_a_verdict'] for r in subset)))
    return result


def combine(work):
    """Read only stored JSON, applying the shared N-8 comparator once."""
    work = Path(work)
    n1, n8 = work / 'n1-native-stops', work / 'depths'
    rows, sources = [], []
    def load(path):
        sources.append(str(path))
        return read(path)
    cases45 = load(n1 / CASES45 / 'cases45.json')
    windows = {w['criterion']: w for w in load(n1 / FINE / 'fine.json')['windows']}
    shared_comparator = load(n8 / 'd0.5/comparator.json')
    for record in ('case1', 'case2', 'case3', 'case4', 'case5', *DEPTHS):
        revised = {}
        if record != 'case3':
            revised = {r['criterion']: r for r in load(n1 / W_ROOT / record / 'w.json')['rows']}
        if record in ('case1', 'case2', 'case3'):
            data = load(work / ('native-' + record) / 'analysis.json')
            meta_source = load(work / ('native-' + record) / 'meta.json')
            comparator = meta_source['comparator']
            meta = dict(METADATA[record], Q=comparator['Q'], Q_source='meta.json comparator.Q')
        elif record in ('case4', 'case5'):
            data = cases45[record]
            comparator = data['comparator']
            meta = dict(METADATA[record], Q=data['Q'], Q_source='cases45.json ' + record + '.Q')
        else:
            data = load(n8 / record / 'analysis.json')
            ident = data['identification']
            meta = dict(structure='cavity', solver='rfx', port_type='wire',
                        Q=ident['Q_L'], Q_d=ident['Q_d'], Q_ext=ident['Q_ext'],
                        Q_source='analysis.json identification', Q_d_at='TM110', metadata_source=N8 + ':15-23')
            comparator = shared_comparator
        for stop in data['stops']:
            row = assemble_row(record, stop, meta, comparator, revised, windows.get(stop['criterion']) if record == 'case5' else None)
            row['source'] = str(n1 / CASES45 / 'cases45.json' if record in ('case4', 'case5') else
                                (n8 / record if record in DEPTHS else work / ('native-' + record)) / 'analysis.json')
            rows.append(row)
    return dict(rules=RULES, sources=sources, rows=rows, summary=summarize(rows))


def write_outputs(result, out):
    """Refuse replacement and encode nested CSV cells as JSON."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'combined.json').open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    fields = list(dict.fromkeys(key for row in result['rows'] for key in row))
    with (out / 'combined.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in result['rows']:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def main():
    """Assemble into a fresh folder and print one completion line."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to((args.work_root / 'n1-native-stops').resolve()) or not args.out.name.startswith('combined-'):
        raise ValueError('output must be a fresh combined-* folder under n1-native-stops')
    write_outputs(combine(args.work_root), args.out)
    print('COMBINED_COMPLETE')


if __name__ == '__main__':
    main()
