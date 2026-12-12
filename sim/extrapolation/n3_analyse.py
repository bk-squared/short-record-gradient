'Simulation input or numerical reduction.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

from _paths import inputs as _public_inputs
_public_input = _public_inputs(['comparison-node'])
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
from n3_rung import arm_table, strict_json

RUNGS = (5246, 7868, 10491, 13113, 15736, 20981, 26226, 27578, 55156, 137889)
PA_ARMS = {'default', 'sv_rel_1e-05', 'sv_rel_1e-07', 'pencil_0.25', 'pencil_0.4', 'window_0.4', 'window_0.6'}
LEVELS = ('inf', '80', '60', '40', '30', '20')
FAMILIES = ('channels', 'rank', 'pencil', 'decimation', 'window', 'noise', 'noise_matched')
LEVEL_FIELDS = ('threshold', 'level', 'bounds', 'counts', 'reach', 'P_e')
INF = math.inf
RUNG_FIELDS = ('steps', 'T_ns', 'status', 'epsilon_tm110', 'epsilon_band', 'check_formed', 'check_accepts', 'check_value',
               'n_poles', 'rank', 'node', 'job', 'failure', 'check_failure', 'check_status')


def read_rows(stored, per_rung, nodes, sibling=None, *, arms=None, rungs=RUNGS, files_not_opened=None):
    """Validate the complete Cartesian receipt set; inspect checkpoint names only."""
    stored, per_rung = Path(stored), Path(per_rung)
    arms = arm_table() if arms is None else arms
    known = arm_table()
    skipped = dict(stored=0, per_rung=0)
    if files_not_opened is not None:
        files_not_opened.update(skipped)
    expected = {(arm, step) for arm in arms for step in rungs}
    found = {}
    for folder, is_stored in ((stored, True), (per_rung, False)):
        for path in sorted(folder.glob('*_rung_*.json')):
            filename_arm = path.name.rsplit('_rung_', 1)[0]
            if filename_arm in known and filename_arm not in arms:
                skipped['stored' if is_stored else 'per_rung'] += 1
                if files_not_opened is not None:
                    files_not_opened.update(skipped)
                continue
            try:
                row = strict_json(path)
                key = (row['arm'], row['steps'])
                if type(row['steps']) is not int or path.name != f'{key[0]}_rung_{key[1]}.json':
                    raise ValueError('arm/steps differ from file name')
                if key not in expected:
                    raise ValueError('unexpected arm or rung')
                if key in found:
                    raise ValueError(f'duplicate of {found[key]["file"]}')
                if ('status' in row) == is_stored:
                    raise ValueError('status key in wrong folder')
                status = 'computed' if is_stored else row['status']
                if status not in ('computed', 'not computed (memory)'):
                    raise ValueError('unknown status')
                node = nodes[row['job']]
                if node == _public_input('comparison-node'):
                    gate = strict_json(sibling) if sibling is not None else {}
                    delta = float(gate.get('epsilon_tm110_relative_difference', INF))
                    if not (gate.get('rank_equal') is True and gate.get('n_poles_equal') is True and 0 <= delta <= 1e-6):
                        raise ValueError('sibling gate refused')
                if status == 'computed':
                    epsilon = float(row['epsilon_tm110'])
                    if math.isnan(epsilon) or epsilon < 0 or (math.isinf(epsilon) != ('failure' in row)):
                        raise ValueError('epsilon/failure contradiction')
                    if 'failure' not in row and (not row.get('poles') or row['n_poles'] == 0):
                        raise ValueError('computed identification has no poles')
                if not is_stored and (status == 'not computed (memory)' or row.get('check_status') == 'not formed (memory)'):
                    progress = per_rung / 'progress' / path.stem
                    names = sorted(p.name for p in progress.iterdir()) if progress.is_dir() else []
                    present = ('main.json' in names, 'early-started.json' in names)
                    required = (True, True) if status == 'computed' else (False, False)
                    if present != required:
                        raise ValueError('memory checkpoint names refused')
                    row['progress_files'] = names
                found[key] = dict(row, status=status, node=node, file=str(path), stored=is_stored)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f'{path}: {exc}') from exc
    for arm, step in sorted(expected - found.keys()):
        raise ValueError(f'{stored / f"{arm}_rung_{step}.json"} or {per_rung / f"{arm}_rung_{step}.json"}: missing rung')
    return [found[key] for key in sorted(found)]


def outcome(row, threshold=.01):
    """Classify one rung without scoring a memory omission as infinity."""
    if row.get('status') == 'not computed (memory)':
        return 'nc'
    return 'le' if float(row['epsilon_tm110']) <= threshold else 'gt'


def t_bounds(rows, *, rungs=RUNGS, threshold=.01):
    """Bound the first all-success suffix using integer rung positions."""
    indexed = {r['steps']: r for r in rows}
    states = [outcome(indexed[step], threshold) for step in rungs]
    def first(nc):
        """Return the first successful suffix under one completion of omissions."""
        completed = [nc if state == 'nc' else state for state in states]
        return next((step for i, step in enumerate(rungs) if all(s == 'le' for s in completed[i:])), INF)
    lo = first('le')
    hi = first('gt')
    computed = [step for step, state in zip(rungs, states) if state != 'nc']
    word = None
    if not computed:
        word = 'not computed at any rung'
    elif lo != hi:
        last = computed[-1]
        missing = ', '.join(str(step) for step, state in zip(rungs, states) if state == 'nc')
        word = (f'not within 1 % up to {last}' if outcome(indexed[last], threshold) == 'gt'
                else f'within 1 % from {lo} up to {last}; {missing} not computed')
    return dict(lo=lo, hi=hi, exact=lo == hi, word=word)


def median_bounds(bounds):
    """Take each bound's third order statistic over exactly five seeds."""
    if len(bounds) != 5:
        raise ValueError('five seeds required')
    return dict(lo=sorted(b['lo'] for b in bounds)[2], hi=sorted(b['hi'] for b in bounds)[2])


def p_a(bound, threshold=55156):
    """Apply the one-sided settings bar."""
    return 'holds' if bound['hi'] <= threshold else ('fails' if bound['lo'] > threshold else 'not decided')


def pair_word(a, b):
    """Compare adjacent median sets with extended-real ordering."""
    return 'holds' if a['hi'] <= b['lo'] else ('fails' if a['lo'] > b['hi'] else 'not decided')


def p_c(levels, bounds):
    'Simulation input or numerical reduction.'
    pairs = [dict(higher=a, lower=b, word=pair_word(bounds[a], bounds[b])) for a, b in zip(levels, levels[1:])]
    words = [p['word'] for p in pairs]
    word = 'fails' if 'fails' in words else ('holds' if all(w == 'holds' for w in words) else 'not decided')
    return dict(word=word, pairs=pairs, open_pairs=[p for p in pairs if p['word'] == 'not decided'])


def reach(levels, bounds, threshold=137889):
    """State each reach decision and the lowest decided reaching ratio."""
    words = {level: ('reaches' if bounds[level]['hi'] <= threshold else
                     'does not reach' if bounds[level]['lo'] == INF else 'not decided') for level in levels}
    reaching = [level for level in levels if words[level] == 'reaches']
    lowest = reaching[-1] if reaching else None
    below = levels[levels.index(lowest) + 1:] if lowest is not None else ()
    return dict(words=words, lowest=lowest, not_decided_below=[v for v in below if words[v] == 'not decided'],
                word='no level is decided to reach' if lowest is None else None)


def p_e(m, d, threshold=137889):
    """Apply the ordered matched-threshold decision clauses."""
    if m['hi'] <= d['lo'] and m['hi'] <= threshold:
        return 'holds'
    if m['lo'] == d['lo'] == INF:
        return 'neither reaches within 131 ns'
    return 'fails' if m['lo'] > d['hi'] else 'not decided'


def reference_values(receipt):
    """Require the usable positive finite reference pole."""
    ref = receipt.get('selected', {}).get('reference', {})
    values = [float(ref.get(key, math.nan)) for key in ('alpha_per_s', 'physical_frequency_hz')]
    if receipt.get('P_b_reference_usable') is not True or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('reference_check.json: unusable P-b reference')
    return values


def p_b(rows, receipt):
    """Recompute pole bars and the two gradient/pole disagreement counts."""
    alpha, frequency = reference_values(receipt)
    details = []
    for row in rows:
        if outcome(row) == 'nc' or not row.get('poles'):
            continue
        poles = [complex(float(p['real']), float(p['imag'])) for p in row['poles']]
        distances = [abs(p.imag / (2 * math.pi) - frequency) for p in poles]
        nearest = min(distances)
        if distances.count(nearest) != 1:
            raise ValueError(f'{row.get("file", row["steps"])}: tied nearest poles')
        pole = poles[distances.index(nearest)]
        df = nearest / (alpha / (2 * math.pi))
        da = abs(-pole.real / alpha - 1)
        inside = df <= .1 and da <= .01
        if row.get('stored', False) and 'pole_within_P_b_bars' in row and row['pole_within_P_b_bars'] != inside:
            raise ValueError(f'{row.get("file", row["steps"])}: P-b flag disagrees')
        details.append(dict(steps=row['steps'], df=df, da=da, inside=inside, accurate=outcome(row) == 'le'))
    return dict(rungs=details, accurate_gradient_wrong_pole=sum(r['accurate'] and not r['inside'] for r in details),
                inaccurate_gradient_right_pole=sum(not r['accurate'] and r['inside'] for r in details))


def p_d(rows):
    """Count finite inaccurate formed checks and separately record failures."""
    computed = [r for r in rows if outcome(r) != 'nc']
    ratios = [dict(steps=r['steps'], ratio=float(r['check_value']) / float(r['epsilon_tm110']))
              for r in computed if .01 < float(r['epsilon_tm110']) < INF and r['check_formed']]
    below = [r['steps'] for r in ratios if r['ratio'] < .3]
    return dict(rungs=ratios, count=len(ratios), below_point3=len(below), below_rungs=below,
                minimum=min((r['ratio'] for r in ratios), default=None),
                word=('fails' if below else 'holds') if ratios else 'no rung to judge',
                failed_identifications=[r['steps'] for r in computed if 'failure' in r],
                check_failures=[r['steps'] for r in computed if 'check_failure' in r],
                check_memory=[r['steps'] for r in computed if r.get('check_status') == 'not formed (memory)'])


def analyse(rows, receipt, arms, *, rungs=RUNGS, count_steps=(27578, 55156)):
    """Build arm and threshold-level quantities without interpreting measurements."""
    families = {settings['family'] for settings in arms.values()}
    known = arm_table()
    for family in families:
        expected = {name for name, settings in known.items() if settings['family'] == family}
        actual = {name for name, settings in arms.items() if settings['family'] == family}
        if actual != expected:
            raise ValueError(f'partial family: {family}')
    summaries = []
    for name, settings in arms.items():
        selected = sorted((r for r in rows if r['arm'] == name), key=lambda r: r['steps'])
        bound = t_bounds(selected, rungs=rungs)
        at = next((r for r in selected if bound['exact'] and r['steps'] == bound['lo']), None)
        summaries.append(dict(arm=name, family=settings['family'], bounds=bound,
            P_a=p_a(bound) if name in PA_ARMS else None, P_b=p_b(selected, receipt), P_d=p_d(selected),
            computed=[r['steps'] for r in selected if outcome(r) != 'nc'],
            not_computed=[r['steps'] for r in selected if outcome(r) == 'nc'],
            check_accepted=sum(bool(r.get('check_accepts')) for r in selected if outcome(r) != 'nc'),
            n_poles_at_T=None if at is None else at.get('n_poles'), rank_at_T=None if at is None else at.get('rank'),
            nodes=sorted({r['node'] for r in selected}),
            noise_singular_values=[dict(steps=r['steps'], entries=r['noise_singular_values']) for r in selected if 'noise_singular_values' in r],
            rungs=[{key: r.get(key) for key in RUNG_FIELDS} for r in selected], rows=selected))
    by_name = {a['arm']: a for a in summaries}
    levels, groups = [], {}
    for family, ratios in (('noise', LEVELS), ('noise_matched', LEVELS[1:])):
        if family not in families:
            continue
        bounds = {}
        for level in ratios:
            seeds = [by_name[f'{family}_{level}_seed{seed}'] for seed in range(5)]
            bound = median_bounds([s['bounds'] for s in seeds])
            bounds[level] = bound
            counts = {}
            if family == 'noise_matched':
                for step in count_steps:
                    selected = [next(r for r in s['rows'] if r['steps'] == step) for s in seeds]
                    counts[step] = {key: dict(per_seed=[r.get(key) for r in selected],
                        median=statistics.median([r[key] for r in selected]) if all(key in r for r in selected) else None)
                        for key in ('rank', 'n_poles')}
            levels.append(dict(threshold=family, level=level, bounds=bound, counts=counts))
        groups[family] = dict(bounds=bounds, P_c=p_c(ratios, bounds), reach=reach(ratios, bounds))
    pe = {level: p_e(groups['noise_matched']['bounds'][level], groups['noise']['bounds'][level]) for level in LEVELS[1:]} if {'noise', 'noise_matched'} <= groups.keys() else None
    for level in levels:
        level["reach"] = groups[level["threshold"]]["reach"]["words"][level["level"]]
        level["P_e"] = pe.get(level["level"]) if pe is not None and level["threshold"] == "noise_matched" else None
    return dict(arms=summaries, levels=levels, groups=groups, P_e=pe,
                families_read=[f for f in FAMILIES if f in families],
                families_not_read=[f for f in FAMILIES if f not in families])


def clean(value):
    """Represent extended-real values in strict JSON and CSV cells."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return 'Infinity' if value > 0 else '-Infinity' if value < 0 else 'NaN'
    return value


def parse_families(value):
    """Require a nonempty, unrepeated subset in canonical family order."""
    names = value.split(',')
    if any(name not in FAMILIES for name in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError('families must be a nonempty, unrepeated subset of ' + ','.join(FAMILIES))
    return tuple(f for f in FAMILIES if f in names)


def script_commit(here):
    """Return the script's last commit, or null when git is unavailable or fails."""
    try:
        result = subprocess.run(['git', 'log', '-1', '--format=%H', '--', str(here)], cwd=here.parent,
                                text=True, capture_output=True)
    except OSError:
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def main():
    """Read receipts once, then exclusively create the three requested outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('stored', 'per-rung', 'nodes', 'out'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--sibling', type=Path)
    parser.add_argument('--families', type=parse_families, default=FAMILIES)
    args = parser.parse_args()
    destinations = [args.out / name for name in ('analysis.json', 'arms.csv', 'levels.csv')]
    for path in destinations:
        if path.exists():
            raise FileExistsError(path)
    nodes = strict_json(args.nodes)
    if not isinstance(nodes, dict):
        raise ValueError(f'{args.nodes}: nodes must be an object')
    here = Path(__file__).resolve()
    commit = script_commit(here)
    arms = {name: settings for name, settings in arm_table().items() if settings['family'] in args.families}
    skipped = {}
    rows = read_rows(args.stored, args.per_rung, nodes, args.sibling, arms=arms, files_not_opened=skipped)
    result = analyse(rows, strict_json(args.stored / 'reference_check.json'), arms)
    result.update(input_folders=dict(stored=str(args.stored), per_rung=str(args.per_rung)), nodes=nodes,
                  files_not_opened=skipped, script_git_commit=commit, script_sha256=hashlib.sha256(here.read_bytes()).hexdigest())
    for summary in result['arms']:
        summary.pop('rows')
    result = clean(result)
    args.out.mkdir(parents=True, exist_ok=True)
    with destinations[0].open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    for path, records in zip(destinations[1:], (result['arms'], result['levels'])):
        with path.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else LEVEL_FIELDS)
            writer.writeheader()
            writer.writerows({key: json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, (dict, list)) else value
                             for key, value in record.items()} for record in records)


if __name__ == '__main__':
    main()
