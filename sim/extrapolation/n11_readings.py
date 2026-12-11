"""Simulation input or post-processing routine."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

from n11_study import STEPS, RECORDS, PE_ARMS

DEPTHS = tuple(r for r in RECORDS if r != 'board1')
RANK_RUNGS = STEPS[3:]
FLOOR_RUNGS = STEPS[2:]
CHANNELS = ('P', 'P+F')
TIE_RATIO = 1.10
FIELDS = ('record', 'channels', 'arm', 'steps', 'T_ns', 'outcome', 'reason',
          'reference', 'frozen_gradient', 'frozen_error', 'pencil_gradient',
          'pencil_error', 'pencil_status', 'perturbed', 'e_lin', 'q', 'd_rel',
          'cond_A', 'n_poles', 'dropped_term_abs', 'dropped_term_tm110',
          'pole_sensitivity_full_tm110', 'decomposition', 'two_window',
          'stored_epsilon_tm110', 'pe_check', 'diagnostics')


def finite(value, positive=False):
    """Recognize numeric finite scalars without admitting encoded nonfinite strings."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (not positive or value > 0))


def identified(cell):
    """Apply the cell's explicit identification-failure outcome."""
    return cell['outcome'] != 'identification failed'


def perturbed(cell):
    """Select the judged eta; retain the other eta in the cell evidence."""
    return cell.get('perturbed', {}).get('1e_6', {})


def valid(cell, excluded=()):
    """Apply depth exclusion and positive finite e_lin and q coverage."""
    return (cell['record'] not in excluded and identified(cell)
            and perturbed(cell).get('defined', False)
            and finite(cell.get('e_lin'), True) and finite(cell.get('q'), True))


def unavailable(cell, route):
    """Name the cell-local cause without substituting another route."""
    if not identified(cell):
        return 'identification: ' + str(cell.get('reason'))
    if route == 'perturbed':
        p = perturbed(cell)
        return str(p.get('reason') or p.get('judged_status') or 'perturbed route undefined')
    return str(cell.get('reason') or (cell.get('pencil_status') if route == 'pencil' else None) or route + ' not formed')


def route_error(cell, route):
    """Expose only a formed route's finite error, including exact zero."""
    if not identified(cell):
        return None
    if route == 'pencil' and cell.get('pencil_status') != 'formed':
        return None
    if route == 'perturbed' and not perturbed(cell).get('defined'):
        return None
    value = perturbed(cell).get('raw_error') if route == 'perturbed' else cell.get(route + '_error')
    return value if finite(value) else None


def p_a(cells, excluded):
    """Evaluate port-only ranking and band; report probe quantities without a bar."""
    by_channel = {}
    for channel in CHANNELS:
        rungs, points = [], []
        for n in RANK_RUNGS:
            all_cells = [cells[(d, channel, n)] for d in DEPTHS]
            v = sorted((c for c in all_cells if valid(c, excluded)), key=lambda c: c['q'])
            row = dict(steps=n, cells=[c['cell'] for c in all_cells],
                       valid_cells=[c['cell'] for c in v],
                       excluded_cells=[dict(cell=c['cell'], cause=('N-8 cannot judge' if c['record'] in excluded else
                           unavailable(c, 'perturbed') if not identified(c) or not perturbed(c).get('defined') else
                           'e_lin or q not positive finite')) for c in all_cells if c not in v],
                       points=[dict(cell=c['cell'], q=c['q'], e_lin=c['e_lin'],
                                    ratio=c['e_lin']/c['q']) for c in v])
            if len(v) < 4:
                row.update(judged=False, outcome='not judged (fewer than four depths)')
            elif v[-1]['q']/v[0]['q'] < 3:
                row.update(judged=False, outcome='not tested at this rung', q_span=v[-1]['q']/v[0]['q'])
            else:
                inversions = [dict(cells=[a['cell'], b['cell']],
                                   difference=abs(a['e_lin']-b['e_lin'])/max(a['e_lin'], b['e_lin']))
                              for a, b in itertools.combinations(v, 2)
                              if b['q']/a['q'] > TIE_RATIO and a['e_lin'] > b['e_lin']]
                rank = not inversions or (len(inversions) == 1 and inversions[0]['difference'] < .02)
                row.update(judged=True, rank_holds=rank, inversions=inversions,
                           q_span=v[-1]['q']/v[0]['q'], outcome='holds' if rank else 'fails')
                points.extend(row['points'])
            if channel == 'P+F':
                row['quantities_only'] = True
                row.pop('outcome', None)
            rungs.append(row)
        ratios = [p['ratio'] for p in points]
        band = dict(min=min(ratios), max=max(ratios), spread=max(ratios)/min(ratios)) if ratios else None
        result = dict(rungs=rungs, points=points, band=band,
                      band_extreme_cells=([p['cell'] for p in points if p['ratio'] in (band['min'], band['max'])]
                                          if band else []))
        if channel == 'P':
            judged = [r for r in rungs if r['judged']]
            result['outcome'] = ('not demonstrated' if len(judged) < 4 else
                                 'holds' if all(r['rank_holds'] for r in judged) and band['spread'] <= 9 else 'fails')
        by_channel[channel] = result
    return by_channel


def p_b(cells, excluded):
    """Read each route and depth with failures taking priority over missing pencils."""
    rows = []
    for route in ('pencil', 'perturbed'):
        for d in DEPTHS:
            selected = [cells[(d, 'P', n)] for n in RANK_RUNGS]
            values = [dict(cell=c['cell'], error=route_error(c, route), cause=unavailable(c, route)) for c in selected]
            failed = [v for c, v in zip(selected, values)
                      if not identified(c) or (route == 'perturbed' and not perturbed(c).get('defined'))
                      or (v['error'] is not None and v['error'] > .016)]
            missing = [v for v in values if v['error'] is None]
            if d in excluded:
                outcome = 'not decided (N-8 cannot judge)'
            elif failed:
                outcome = 'fails'
            elif not missing:
                outcome = 'holds'
            else:
                outcome = 'not decided (' + '; '.join(v['cell'] + ': ' + v['cause'] for v in missing) + ')'
            rows.append(dict(route=route, depth=d, outcome=outcome, cells=values, failures=failed))
    summary = {route: dict(at_every_depth=all(r['outcome'] == 'holds' for r in rows if r['route'] == route),
                           holding=[r['depth'] for r in rows if r['route'] == route and r['outcome'] == 'holds'],
                           failing=[r['depth'] for r in rows if r['route'] == route and r['outcome'] == 'fails'],
                           not_decided=[r['depth'] for r in rows if r['route'] == route and r['outcome'].startswith('not decided')])
               for route in ('pencil', 'perturbed')}
    return dict(rows=rows, summary=summary)


def p_c(cells, excluded):
    """Count fully formed depths after checking every admitted frozen error for a miss."""
    rows, failures, counting = [], [], []
    for d in DEPTHS:
        selected = [cells[(d, 'P+F', n)] for n in FLOOR_RUNGS]
        formed = [c for c in selected if d not in excluded and route_error(c, 'frozen') is not None]
        misses = [dict(cell=c['cell'], error=c['frozen_error']) for c in formed if c['frozen_error'] > .026]
        failures.extend(misses)
        if len(formed) == len(FLOOR_RUNGS):
            counting.append(d)
        rows.append(dict(depth=d, counts=d in counting, cells=[c['cell'] for c in selected],
                         values=[dict(cell=c['cell'], frozen_error=route_error(c, 'frozen')) for c in formed],
                         excluded=[dict(cell=c['cell'], cause='N-8 cannot judge' if d in excluded else unavailable(c, 'frozen'))
                                   for c in selected if c not in formed], failures=misses))
    outcome = ('fails' if failures else 'holds at every depth' if len(counting) == 5 else
               'holds on ' + ', '.join(counting) if len(counting) == 4 else 'not demonstrated')
    return dict(outcome=outcome, counting_depths=counting, failures=failures, rows=rows)


def conjunction(terms):
    """Use known false inputs before propagating an unavailable predicate input."""
    if False in terms:
        return False
    return None if None in terms else True


def floor_cell(cell):
    """Evaluate L and B separately with false-dominating missing-input logic."""
    base = dict(cell=cell['cell'], steps=cell['steps'])
    if not identified(cell):
        return dict(base, outcome='not formed (identification)', L=None, B=None,
                    L_outcome='not formed (identification)', B_outcome='not formed (identification)')
    ef, et, en = (route_error(cell, r) for r in ('frozen', 'perturbed', 'pencil'))
    el = cell.get('e_lin') if perturbed(cell).get('defined') and finite(cell.get('e_lin')) else None
    linear = conjunction([None if el is None or ef is None else el >= .5*ef,
                          None if et is None else et < .01, None if en is None else en < .01])
    bias = conjunction([None if et is None or ef is None else et >= max(.01, .5*ef),
                        None if en is None or ef is None else en >= max(.01, .5*ef)])
    missing = [f'{r} not formed at {cell["steps"]}: {unavailable(cell, r)}'
               for r, v in (('frozen', ef), ('perturbed', et), ('pencil', en)) if v is None]
    word = ('L' if linear is True else 'B' if bias is True else 'U' if linear is False and bias is False
            else 'not decided (' + '; '.join(missing) + ')')
    def predicate_word(value):
        """Simulation input or post-processing routine."""
        return 'holds' if value is True else 'fails' if value is False else 'not decided (' + '; '.join(missing) + ')'
    return dict(base, outcome=word, L=linear, B=bias, L_outcome=predicate_word(linear), B_outcome=predicate_word(bias),
                frozen_error=ef, perturbed_error=et, pencil_error=en, e_lin=el)


def quantity(cell, key):
    """Simulation input or post-processing routine."""
    v = cell.get(key)
    if key == 'n_poles':
        return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None
    return v if finite(v, True) else None


def p_d(cells, excluded, pa):
    """Classify seven floor rungs, compare each quantity and check the combined band."""
    output = {}
    for channel in CHANNELS:
        floors = [floor_cell(cells[('board1', channel, n)]) for n in FLOOR_RUNGS]
        words = [r['outcome'] for r in floors]
        u = [r['steps'] for r in floors if r['outcome'] == 'U']
        if all(w == 'L' for w in words):
            word = 'L'
        elif all(w == 'B' for w in words):
            word = 'B'
        elif u:
            word = 'cause not known'
        elif 'L' in words and 'B' in words:
            word = 'cause not known (classes differ across rungs: ' + ', '.join(f'{r["steps"]}: {r["outcome"]}' for r in floors) + ')'
        else:
            word = 'not decided (' + '; '.join(f'{r["steps"]}: {r["outcome"]}' for r in floors if r['outcome'] not in ('L', 'B')) + ')'
        comparisons = {}
        if u:
            for key in ('q', 'd_rel', 'cond_A', 'n_poles'):
                rows = []
                for n in u:
                    v = quantity(cells[('board1', channel, n)], key)
                    ds = [dict(cell=cells[(d, channel, n)]['cell'], value=quantity(cells[(d, channel, n)], key))
                          for d in DEPTHS if quantity(cells[(d, channel, n)], key) is not None]
                    row = dict(steps=n, record_cell=cells[('board1', channel, n)]['cell'], value=v, depths=ds)
                    if len(ds) < 4:
                        row.update(comparison='not formed (fewer than four depths)', outside=None)
                    else:
                        lo, hi = min(x['value'] for x in ds)/3, 3*max(x['value'] for x in ds)
                        row.update(comparison='formed', lower=lo, upper=hi,
                                   outside=None if v is None else v < lo or v > hi)
                    rows.append(row)
                if any(r['outside'] is False for r in rows):
                    outcome = 'does not set apart'
                elif all(r['outside'] is True for r in rows):
                    outcome = 'sets apart'
                else:
                    reasons = []
                    for cause, selected in (("record's quantity not formed", [r['steps'] for r in rows if r['value'] is None]),
                                            ('depth coverage', [r['steps'] for r in rows if r['comparison'] != 'formed'])):
                        if selected:
                            reasons.append(cause + ' at ' + ', '.join(map(str, selected)))
                    outcome = 'not decided (' + '; '.join(reasons) + ')'
                comparisons[key] = dict(outcome=outcome, rows=rows)
        prediction = dict(formed=False, prerequisites=dict(record=word, p_a=pa['P']['outcome']))
        if word == 'L' and pa['P']['outcome'] == 'holds':
            judged = [r['steps'] for r in pa['P']['rungs'] if r['judged']]
            groups = [[cells[(d, channel, n)] for d in DEPTHS if valid(cells[(d, channel, n)], excluded)] for n in judged]
            groups = [g for g in groups if len(g) >= 4]
            board = [cells[('board1', channel, n)] for n in FLOOR_RUNGS]
            missing = [c['steps'] for c in board if not valid(c)]
            if len(groups) < 4:
                prediction['outcome'] = 'not decided (coverage)'
            elif missing:
                prediction['outcome'] = "not decided (record's e_lin/q not formed at " + ', '.join(map(str, missing)) + ')'
            else:
                evidence = [dict(cell=c['cell'], ratio=c['e_lin']/c['q']) for c in [*sum(groups, []), *board]]
                ratios = [e['ratio'] for e in evidence]
                prediction = dict(formed=True, predicts=max(ratios)/min(ratios) <= 9,
                                  min=min(ratios), max=max(ratios), spread=max(ratios)/min(ratios), points=evidence)
        output[channel] = dict(outcome=word, rungs=floors, comparisons=comparisons,
                               named_quantities=[k for k, v in comparisons.items() if v['outcome'] == 'sets apart'],
                               q_prediction=prediction)
    return output


def crossings(cells, excluded):
    """Interpolate every straddling pair of consecutive valid rungs in log space."""
    output = []
    for d in DEPTHS:
        for channel in CHANNELS:
            v = sorted((cells[(d, channel, n)] for n in STEPS if valid(cells[(d, channel, n)], excluded)), key=lambda c: c['T_ns'])
            for a, b in zip(v, v[1:]):
                if (a['e_lin']-.01)*(b['e_lin']-.01) < 0:
                    fraction = math.log(.01/a['e_lin'])/math.log(b['e_lin']/a['e_lin'])
                    q = math.exp(math.log(a['q']) + fraction*math.log(b['q']/a['q']))
                    output.append(dict(depth=d, channels=channel, cells=[a['cell'], b['cell']],
                                       q=q, fraction=fraction, endpoints=[dict(q=c['q'], e_lin=c['e_lin'], T_ns=c['T_ns']) for c in (a, b)]))
    return output


def figure_ranking(cells):
    """Simulation input or post-processing routine."""
    ranked, unranked = [], []
    for d in DEPTHS:
        selected = [cells[(d, 'P', n)] for n in RANK_RUNGS]
        formed = [c for c in selected if route_error(c, 'frozen') is not None]
        missing = [dict(cell=c['cell'], steps=c['steps'], cause=unavailable(c, 'frozen')) for c in selected if c not in formed]
        if formed:
            largest = max(c['frozen_error'] for c in formed)
            ranked.append(dict(depth=d, value=largest, largest_cells=[c['cell'] for c in formed if c['frozen_error'] == largest], not_formed=missing))
        else:
            unranked.append(dict(depth=d, outcome='not drawn', not_formed=missing))
    ranked.sort(key=lambda r: (-r['value'], float(r['depth'][1:])))
    for i, row in enumerate(ranked, 1):
        row['rank'] = i
    chosen = ranked if len(ranked) < 3 else [ranked[0], ranked[math.ceil(len(ranked)/2)-1]]
    return dict(ranked=ranked, unranked=unranked, drawn=[r['depth'] for r in chosen])


def load_inputs(record_dirs, pe_dir, n8_root):
    """Refuse missing inputs by path before creating any output directory."""
    cells, pe, n8 = {}, [], {}
    def read(path):
        """Simulation input or post-processing routine."""
        if not path.is_file():
            raise FileNotFoundError(f'missing cell or input: {path}')
        raw = json.loads(path.read_text())
        row = dict({k: raw[k] for k in FIELDS if k in raw}, cell=str(path.resolve()))
        if 'diagnostics' in row:
            row['diagnostics'] = {k: raw['diagnostics'][k] for k in ('status', 'reason') if k in raw['diagnostics']}
        return row
    for record in RECORDS:
        if record not in record_dirs or not Path(record_dirs[record]).is_dir():
            raise FileNotFoundError(f'missing record directory: {record}={record_dirs.get(record)}')
        for channel in CHANNELS:
            for n in STEPS:
                cells[(record, channel, n)] = read(Path(record_dirs[record])/f'{record}_{channel}_{n}.json')
    if not pe_dir.is_dir():
        raise FileNotFoundError(f'missing P-e directory: {pe_dir}')
    for arm in PE_ARMS:
        for n in STEPS:
            pe.append(read(pe_dir/f'pe_{arm}_{n}.json'))
    for d in DEPTHS:
        path = n8_root/d/'analysis.json'
        difference = json.loads(path.read_text())['identification']['alpha_relative_difference']
        n8[d] = dict(path=str(path.resolve()), alpha_relative_difference=difference, cannot_judge=difference > .0025)
    return cells, pe, n8


def form(cells, pe, n8):
    """Simulation input or post-processing routine."""
    excluded = [d for d, r in n8.items() if r['cannot_judge']]
    pa = p_a(cells, excluded)
    pb = p_b(cells, excluded)
    q1 = .01/pa['P']['band']['max'] if pa['P']['outcome'] == 'holds' else None
    checks = []
    for c in [*cells.values(), *pe]:
        check = c.get('two_window', {})
        checks.append(dict(cell=c['cell'], record=c['record'], channels=c['channels'], steps=c['steps'],
                           name=check.get('check'), formed=check.get('check_formed', False),
                           accepts=check.get('check_accepts'), value=check.get('check_value'),
                           status=check.get('status'), frozen_error=c.get('frozen_error'), details=check))
    return dict(conclusion='', n8=n8, cells=list(cells.values()), pe_cells=pe,
                p_a=pa, p_b=pb, p_c=p_c(cells, excluded), p_d=p_d(cells, excluded, pa),
                p_e=[{k: c.get(k) for k in ('cell', 'arm', 'steps', 'frozen_error', 'stored_epsilon_tm110',
                                          'd_rel', 'q', 'cond_A', 'outcome', 'reason', 'pe_check', 'dropped_term_abs')} for c in pe],
                crossings=crossings(cells, excluded), q_1_percent=q1,
                q_1_percent_cells=[p['cell'] for p in pa['P']['points']] if q1 is not None else [],
                q_1_percent_range=dict(
                    steps=[r['steps'] for r in pa['P']['rungs'] if r['judged']],
                    depths_by_rung={str(r['steps']): [d for d in DEPTHS
                        if cells[(d, 'P', r['steps'])]['cell'] in {p['cell'] for p in r['points']}]
                        for r in pa['P']['rungs'] if r['judged']}) if q1 is not None else None,
                route_inputs=dict(pencil=[r for r in pb['rows'] if r['route'] == 'pencil'],
                                  q_1_percent=q1, measured=[dict(depth=d, channels=channel,
                                      cells=[cells[(d, channel, n)]['cell'] for n in STEPS
                                             if d not in excluded and identified(cells[(d, channel, n)])
                                             and perturbed(cells[(d, channel, n)]).get('defined')
                                             and finite(cells[(d, channel, n)].get('e_lin'))
                                             and cells[(d, channel, n)]['e_lin'] <= .01])
                                      for d in DEPTHS for channel in CHANNELS]),
                self_check=checks, figure_b=figure_ranking(cells))


def write_outputs(out, result):
    """Create one new output folder and strict JSON plus seven CSV evidence tables."""
    out.mkdir(parents=True, exist_ok=False)
    (out/'readings.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tables = dict(p_a=[dict(channels=ch, overall_outcome=v.get('outcome'), band=v['band'],
                           band_extreme_cells=v['band_extreme_cells'], q_1_percent=result['q_1_percent'] if ch == 'P' else None,
                           **row) for ch, v in result['p_a'].items() for row in v['rungs']],
                  p_b=[dict(route_summary=result['p_b']['summary'][r['route']], **r) for r in result['p_b']['rows']], p_c=[dict(outcome=result['p_c']['outcome'], **r) for r in result['p_c']['rows']],
                  p_d=[dict(channels=ch, record_outcome=v['outcome'], comparisons=v['comparisons'],
                            q_prediction=v['q_prediction'], named_quantities=v['named_quantities'], **r)
                       for ch, v in result['p_d'].items() for r in v['rungs']],
                  p_e=result['p_e'], crossings=result['crossings'], self_check=result['self_check'])
    for name, rows in tables.items():
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ['cells', 'q']
        with (out/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def main(argv=None):
    """Simulation input or post-processing routine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-dir', action='append', required=True)
    parser.add_argument('--pe-dir', type=Path, required=True)
    parser.add_argument('--n8-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f'output already exists: {args.out}')
    directories = {}
    for entry in args.record_dir:
        record, path = entry.split('=', 1)
        if record not in RECORDS or record in directories:
            raise ValueError(f'unknown or duplicate record: {record}')
        directories[record] = path
    result = form(*load_inputs(directories, args.pe_dir, args.n8_root))
    write_outputs(args.out, result)
    print(f'{args.out}/readings.json: {len(result["cells"])} record cells, {len(result["pe_cells"])} P-e cells')


if __name__ == '__main__':
    main()
