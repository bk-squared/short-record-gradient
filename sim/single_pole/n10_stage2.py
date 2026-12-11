"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from n10_records import digest, write_json

TIMES = ('1tau', '1.5tau', '2tau', '3tau', '4.6tau', '6.6tau', '6.64tau', 'full')
FORMULA = dict(map='x = slope * delta_epsilon + intercept; delta_epsilon = (x - intercept) / slope',
               quadratic='J = a * (x - origin)^2 + b * (x - origin) + c; vertex = origin - b / (2*a)',
               displacement='d_T^(n) = vertex_n(T) - vertex_n(full); u_d = abs(d_5 - d_3)',
               outcome='invalid support/fit: not resolved; u_d > 0.005 or mixed abs(d) <= 0.01: split; both <= 0.01: pass; both > 0.01: fail; split after refinement: not resolved')


def load_tables(paths, mesh, placement, accept_errors=()):
    """Verify manifest coverage and x at 1e-9 relative for serialization roundoff.

    No absolute tolerance is used: a nonzero coordinate cannot round into x=0.
    Readout errors require an explicit label receipt and are excluded from fits.
    """
    rows, seen = [], set()
    for path in paths:
        readout = path.with_name('readout.json') if path.suffix == '.csv' else path
        if not readout.is_file():
            raise ValueError('CSV requires its readout.json')
        payload = json.loads(readout.read_text())
        expected = []
        if not payload.get('manifests'):
            raise ValueError('readout manifests required')
        for receipt in payload['manifests']:
            manifest_path = Path(receipt['path'])
            if digest(manifest_path) != receipt['sha256']:
                raise ValueError('manifest sha256 mismatch')
            manifest = json.loads(manifest_path.read_text())
            if manifest['mesh'] != mesh:
                raise ValueError('manifest mesh differs from requested mesh')
            if manifest['target_hz'] != placement['target_hz']:
                raise ValueError('manifest target_hz differs from placement')
            expected.extend(row['label'] for row in manifest['forward_records'])
        if path.suffix == '.csv':
            with path.open(newline='') as stream:
                table = list(csv.DictReader(stream))
            fields = list(payload['rows'][0]) if payload['rows'] else []
            expected_csv = [{key: '' if row.get(key) is None else str(row[key]) for key in fields}
                            for row in payload['rows']]
            if table != expected_csv:
                raise ValueError('CSV rows differ from readout.json')
        table = payload['rows']
        labels = [row['label'] for row in table]
        if (len(set(expected)) != len(expected) or sorted(labels) != sorted(expected)):
            raise ValueError('every manifest label requires exactly one row; no extra labels')
        for raw in table:
            row = dict(raw)
            if row.get('mesh', mesh) != mesh or row['label'] in seen:
                raise ValueError('matching mesh and unique labels across tables required')
            seen.add(row['label'])
            error = row.get('error')
            if error is not None:
                if row['label'] not in accept_errors:
                    raise ValueError(f"readout error for {row['label']}: {error}")
                row['accepted_error'] = True
                row['window_check'] = False
            elif row['status'] == 'unreadable':
                raise ValueError(f"unreadable row {row['label']}")
            else:
                row['window_check'] = row['window_check'] in (True, 'True', 'true')
            if row['window_check']:
                if row['status'] != 'identified':
                    raise ValueError('passing window requires identified status')
                for key in ('x', 'f_TM110_hz', 'delta_epsilon', *(f'J_{t}' for t in TIMES)):
                    row[key] = float(row[key])
                    if not math.isfinite(row[key]):
                        raise ValueError('finite coordinates, shifts and objectives required')
                realised = (row['f_TM110_hz'] - placement['target_hz']) / placement['half_width_hz']
                if not math.isclose(row['x'], realised, rel_tol=1e-9, abs_tol=0):
                    raise ValueError(f"coordinate differs from placement for {row['label']}")
            rows.append(row)
    return rows


def passing(rows):
    """Return window-passing designs in realised-x order, refusing duplicate x."""
    selected = sorted((row for row in rows if row['window_check']), key=lambda row: row['x'])
    if len({row['x'] for row in selected}) != len(selected):
        raise ValueError('distinct realised x required')
    return selected


def linear_map(rows):
    """Least-squares x(delta_epsilon) on all passing input designs."""
    selected = sorted((row for row in rows if row['window_check']), key=lambda row: row['x'])
    d = np.array([row['delta_epsilon'] for row in selected])
    x = np.array([row['x'] for row in selected])
    if len(d) < 2 or np.ptp(d) == 0:
        raise ValueError('at least two distinct passing shifts required')
    origin = float(np.mean(d))
    slope, offset = np.linalg.lstsq(np.column_stack((d - origin, np.ones(len(d)))), x, rcond=None)[0]
    intercept = offset - slope * origin
    if not math.isfinite(slope) or slope == 0:
        raise ValueError('nonzero finite map slope required')
    residual = x - (slope * d + intercept)
    return dict(slope=float(slope), intercept=float(intercept),
                residuals=[dict(label=row['label'], delta_epsilon=float(a), x=float(b), residual=float(r))
                           for row, a, b, r in zip(selected, d, x, residual)],
                residual_rms=float(np.sqrt(np.mean(residual**2))))


def highest_index(rows, time):
    """Break exact highest-J ties by increasing realised x."""
    return max(range(len(rows)), key=lambda i: rows[i][f'J_{time}'])


def support_separation():
    """Simulation input or post-processing routine."""
    return 0.025


MIN_SUPPORT_SEPARATION = support_separation()


def select_support(rows, time):
    """Walk by realised distance from the highest, skipping any accepted neighbour within s."""
    if not rows:
        return [], [], None
    peak = highest_index(rows, time)
    walk = [peak] + sorted((i for i in range(len(rows)) if i != peak),
                           key=lambda i: (abs(rows[i]['x'] - rows[peak]['x']), rows[i]['x']))
    accepted, skipped = [], []
    for i in walk:
        if any(abs(rows[i]['x'] - rows[j]['x']) < MIN_SUPPORT_SEPARATION for j in accepted):
            skipped.append(rows[i]['label'])
        else:
            accepted.append(i)
    return accepted, skipped, peak


def two_sided_support(rows, time):
    """Require two accepted neighbours on each side of the highest."""
    accepted, _, peak = select_support(rows, time)
    return peak is not None and sum(i < peak for i in accepted) >= 2 and sum(i > peak for i in accepted) >= 2


def quadratic(rows, time, count):
    """Use one separation walk for three-point and five-point fits, reporting skips."""
    accepted, skipped, peak = select_support(rows, time)
    if peak is None:
        return dict(valid=False, reason='no passing designs', vertex=None, skipped_labels=skipped)
    if count == 3:
        left = next((i for i in accepted if i < peak), None)
        right = next((i for i in accepted if i > peak), None)
        indices = [] if left is None or right is None else [left, peak, right]
    else:
        indices = accepted[:5]
    if len(indices) != count:
        return dict(valid=False, reason='insufficient accepted support', vertex=None, skipped_labels=skipped)
    support = [rows[i] for i in sorted(indices)]
    x = np.array([row['x'] for row in support])
    y = np.array([row[f'J_{time}'] for row in support])
    origin = float(rows[peak]['x'])
    a, b, c = np.linalg.lstsq(np.column_stack(((x - origin)**2, x - origin, np.ones(count))), y,
                            rcond=None)[0]
    vertex = float(origin - b / (2 * a)) if a != 0 else None
    concave = bool(a < 0)
    inside = vertex is not None and math.isfinite(vertex) and float(x[0]) <= vertex <= float(x[-1])
    residual = y - (a * (x - origin)**2 + b * (x - origin) + c)
    return dict(valid=concave and inside, concave=concave, vertex_inside=inside,
                vertex=vertex if vertex is not None and math.isfinite(vertex) else None,
                origin=origin, coefficients=[float(a), float(b), float(c)],
                support=[dict(label=row['label'], x=row['x'], J=row[f'J_{time}']) for row in support],
                skipped_labels=skipped,
                residuals=residual.tolist(), residual_rms=float(np.sqrt(np.mean(residual**2))))


def design_list(positions, mapping, prefix, existing):
    """Create deterministic unused labels and invert the fitted map at intended x."""
    labels = {row['label'] for row in existing}
    designs, index = [], 0
    for x in sorted(set(positions)):
        while f'{prefix}_{index:02d}' in labels:
            index += 1
        label = f'{prefix}_{index:02d}'
        labels.add(label)
        designs.append(dict(label=label, intended_x=float(x),
                            delta_epsilon=float((x - mapping['intercept']) / mapping['slope'])))
    return designs


def extension_positions(rows, bounds):
    """Supply missing support at quarter-half-width steps within stage-1 realised range."""
    positions, needs = [], []
    for time in TIMES:
        peak = highest_index(rows, time) if rows else None
        if peak is None:
            needs.append(dict(T=time, reason='no passing designs'))
            continue
        for side, missing, edge, sign in (('left', max(0, 2 - peak), rows[0]['x'], -1),
                                         ('right', max(0, 2 - (len(rows) - 1 - peak)), rows[-1]['x'], 1)):
            if missing:
                candidates = [edge + sign * .25 * k for k in range(1, missing + 1)]
                allowed = [x for x in candidates if bounds[0] <= x <= bounds[1]]
                positions.extend(allowed)
                needs.append(dict(T=time, side=side, missing=missing, requested_x=candidates,
                                  allowed_x=allowed, blocked_by_stage1_range=len(allowed) != missing))
    return sorted(set(positions)), needs


def refinement_time(row):
    """Recognize only the deterministic per-T refinement label namespace."""
    if not row['label'].startswith('s2_ref_'):
        return None
    match = re.fullmatch(r's2_ref_(.+)_([0-9]{2,})', row['label'])
    time = match[1].replace('p', '.') if match else None
    if time not in TIMES:
        raise ValueError(f"invalid refinement label {row['label']}")
    return time


def refined_times(plans, all_rows, mesh, missing_members=()):
    """Require planned pairs, with a row or explicit failed-rerun receipt per label."""
    by_label = {row['label']: row for row in all_rows}
    refinement_rows = {row['label']: row for row in all_rows if refinement_time(row) is not None}
    missing = set(missing_members)
    if (refinement_rows or missing) and not plans:
        raise ValueError('refinement plan required for refinement rows or missing members')
    declared, planned = set(), set()
    for plan in plans:
        if plan['mesh'] != mesh or plan['placement_mode'] != 'refine' or len(plan['designs']) != 2:
            raise ValueError('matching-mesh two-design refinement placement required')
        time = plan['refinement_T']
        labels = {design['label'] for design in plan['designs']}
        if time not in TIMES or time in declared or len(labels) != 2:
            raise ValueError('one two-design refinement plan per named T required')
        if any(refinement_time(design) != time for design in plan['designs']):
            raise ValueError('refinement plan labels differ from named T')
        for design in plan['designs']:
            label = design['label']
            if label in by_label and float(by_label[label]['delta_epsilon']) != design['delta_epsilon']:
                raise ValueError('refinement designs must already be read at their planned shifts')
        declared.add(time)
        planned.update(labels)
    if set(refinement_rows) - planned:
        raise ValueError('refinement row label not in refinement plan')
    if missing - planned:
        raise ValueError('missing member label not in refinement plan')
    if missing & set(by_label):
        raise ValueError('missing member already has a row')
    if planned - set(refinement_rows) - missing:
        raise ValueError('refinement designs must already be read or named with --missing-member')
    return declared


def displacement_outcome(d3, d5, refined):
    """Apply the fixed 0.01 and 0.005 bars directly to the two displacements."""
    ud = abs(d5 - d3)
    split = ud > .005 or ((abs(d3) <= .01) != (abs(d5) <= .01))
    return (('not resolved' if refined else 'split') if split else
            ('pass' if abs(d3) <= .01 and abs(d5) <= .01 else 'fail'))


def fit_tables(rows, mapping, bounds, used=None):
    """Refit complete pairs only; an incomplete pair reports base fits and unused survivors."""
    inferred = {time for row in rows if (time := refinement_time(row)) is not None}
    if used is not None and not inferred <= used:
        raise ValueError('refinement flags must cover rows')
    used = inferred if used is None else used
    base = passing([row for row in rows if refinement_time(row) is None])
    base_full = {str(n): quadratic(base, 'full', n) for n in (3, 5)}
    results = []
    for time in TIMES:
        pair = [row for row in rows if refinement_time(row) == time]
        incomplete = time in used and (len(pair) != 2 or any(
            row['status'] == 'cannot judge' or row.get('accepted_error') for row in pair))
        survivors = [dict(label=row['label'], x=row['x'], J=row[f'J_{time}'], J_full=row['J_full'])
                     for row in pair if row['window_check']] if incomplete else []
        selected = base if incomplete else passing([row for row in rows if refinement_time(row) in (None, time)])
        fits = {str(n): quadratic(selected, time, n) for n in (3, 5)}
        full = {str(n): quadratic(selected, 'full', n) for n in (3, 5)}
        support = two_sided_support(selected, time)
        full_support = two_sided_support(selected, 'full')
        valid = support and full_support and all(fit['valid'] for fit in [*fits.values(), *full.values()])
        d3 = fits['3']['vertex'] - full['3']['vertex'] if valid else None
        d5 = fits['5']['vertex'] - full['5']['vertex'] if valid else None
        ud = abs(d5 - d3) if valid else None
        outcome = displacement_outcome(d3, d5, time in used) if valid else 'not resolved'
        if incomplete:
            outcome = 'not resolved'
        vertex = quadratic(base, time, 3)['vertex']
        distance = min(abs(vertex - row['x']) for row in base) if vertex is not None and base else None
        ineffective = time in used and distance is not None and distance > .125 - MIN_SUPPORT_SEPARATION
        results.append(dict(T=time, fits=fits, full_fits=full, two_neighbours_each_side=support,
                            full_two_neighbours_each_side=full_support, d_3=d3, d_5=d5, u_d=ud,
                            outcome=outcome, refinement_used=time in used,
                            refinement_pair_note='not resolved: refinement pair incomplete' if incomplete else None,
                            refinement_survivors=survivors,
                            refinement_note='refinement not effective: pair within s of base designs' if ineffective else None))
    positions, needs = extension_positions(base, bounds)
    full_support = two_sided_support(base, 'full')
    full = base_full
    return dict(results=results, base_full_fits=base_full,
                x_star_infinity={n: full[n]['vertex'] if full[n]['valid'] and full_support else None for n in ('3', '5')},
                x_star_2tau={n: results[2]['fits'][n]['vertex'] if results[2]['fits'][n]['valid'] and
                results[2]['two_neighbours_each_side'] else None for n in ('3', '5')},
                delta_epsilon_star={n: float((full[n]['vertex'] - mapping['intercept']) / mapping['slope'])
                if full[n]['valid'] and full_support else None for n in ('3', '5')},
                extension_needs=needs, extension_designs=design_list(positions, mapping, 's2_ext', rows))


def run(args):
    """Read only explicitly supplied tables/plans and write new finite JSON/CSV."""
    placement = json.loads(args.placement.read_text())
    if placement['mesh'] != args.mesh:
        raise ValueError('placement mesh mismatch')
    for key in ('target_hz', 'half_width_hz', 'tau_s'):
        if not math.isfinite(placement[key]) or placement[key] <= 0:
            raise ValueError('positive finite mesh constants required')
    stage1 = load_tables(args.stage1_table, args.mesh, placement, args.accept_error)
    stage2 = load_tables(args.table, args.mesh, placement, args.accept_error)
    if {row['label'] for row in stage1} & {row['label'] for row in stage2}:
        raise ValueError('stage-1 and stage-2 design labels must be disjoint')
    if any(refinement_time(row) is not None for row in stage1):
        raise ValueError('refinement rows require stage-2 tables')
    base2 = [row for row in stage2 if refinement_time(row) is None]
    mapping = linear_map(stage1 + base2)
    scan = passing(stage1)
    if len(scan) < 3:
        raise ValueError('three passing stage-1 designs required')
    bounds = [scan[0]['x'], scan[-1]['x']]
    plans = [json.loads(path.read_text()) for path in args.refinement]
    used = refined_times(plans, stage2, args.mesh, args.missing_member)
    if placement.get('placement_mode') == 'refine' and placement not in plans:
        raise ValueError('refinement placement requires its refinement plan')
    if used:
        base_outcomes = {row['T']: row['outcome'] for row in fit_tables(base2, mapping, bounds)['results']}
        if any(base_outcomes[time] != 'split' for time in used):
            raise ValueError('refinement requires a split base T')
    inputs = [args.placement, *args.stage1_table, *args.table, *args.refinement]
    output = dict(mesh=args.mesh, **{key: placement[key] for key in ('target_hz', 'half_width_hz', 'tau_s')},
                  formulas=FORMULA, sources=[dict(path=str(path), sha256=digest(path)) for path in inputs],
                  map=mapping, stage1_scanned_x=bounds,
                  excluded_labels=[row['label'] for row in stage1 + stage2 if not row['window_check']],
                  accepted_error_labels=[row['label'] for row in stage1 + stage2 if row.get('accepted_error')],
                  missing_member_labels=sorted(set(args.missing_member)))
    if args.command == 'fit':
        if not stage2:
            raise ValueError('stage-2 tables required')
        output.update(fit_tables(stage2, mapping, bounds, used))
    else:
        mode = args.mode
        output['placement_mode'] = mode
        if mode == 'initial':
            peak = highest_index(scan, 'full')
            centre = quadratic(scan, 'full', 3)
            output['stage1_full_fit'] = centre
            if peak in (0, len(scan) - 1):
                sign = -1 if peak == 0 else 1
                edge = scan[peak]['x']
                output.update(status='stage1 extension required', x_c=None,
                              designs=design_list([edge + sign * 2, edge + sign * 4], mapping, 's1_ext', stage1))
            elif not centre['valid']:
                output.update(status='not resolved', x_c=None, designs=[])
            else:
                xc = centre['vertex']
                output.update(status='placed', x_c=xc,
                              designs=design_list([xc + i / 4 for i in range(-4, 5)], mapping, 's2', []))
        else:
            if not stage2:
                raise ValueError('stage-2 tables required')
            fitted = fit_tables(stage2, mapping, bounds, used)
            if mode == 'extend':
                output.update(status='extension listed', designs=fitted['extension_designs'],
                              extension_needs=fitted['extension_needs'])
            else:
                row = next(row for row in fitted['results'] if row['T'] == args.T)
                if row['outcome'] != 'split' or row['refinement_used']:
                    raise ValueError('refinement requires a not-yet-refined split T')
                vertex = row['fits']['3']['vertex']
                output.update(status='refinement listed', refinement_T=args.T, refinement_vertex_fit='3',
                              refinement_vertex=vertex, designs=design_list([vertex - .125, vertex + .125],
                              mapping, 's2_ref_' + args.T.replace('.', 'p'), stage2))
    args.out.mkdir(parents=True, exist_ok=False)
    destination = args.out / ('fit.json' if args.command == 'fit' else f'placement_{args.mesh}.json')
    write_json(destination, output)
    if args.command == 'fit':
        fields = ['T', 'vertex_3', 'vertex_5', 'd_3', 'd_5', 'u_d', 'outcome', 'refinement_used',
                  'two_neighbours_each_side', 'full_two_neighbours_each_side',
                  'concave_3', 'concave_5', 'inside_3', 'inside_5', 'full_vertex_3', 'full_vertex_5',
                  'refinement_note', 'refinement_pair_note', 'refinement_survivors', 'skipped_3', 'skipped_5']
        with (args.out / 'fit.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in output['results']:
                values = {key: row[key] for key in fields if key in row}
                values['refinement_survivors'] = json.dumps(row['refinement_survivors'])
                for n in ('3', '5'):
                    values.update({f'vertex_{n}': row['fits'][n]['vertex'],
                                   f'concave_{n}': row['fits'][n].get('concave'),
                                   f'inside_{n}': row['fits'][n].get('vertex_inside'),
                                   f'full_vertex_{n}': row['full_fits'][n]['vertex'],
                                   f'skipped_{n}': json.dumps(row['fits'][n]['skipped_labels'])})
                writer.writerow(values)
    print(f'N10_STAGE2_COMPLETE {args.command} {destination}', flush=True)


def main():
    """Simulation input or post-processing routine."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('place', 'fit'):
        command = commands.add_parser(name)
        command.add_argument('--mesh', choices=('0p5', '0p25', '0p167'), required=True)
        command.add_argument('--placement', type=Path, required=True)
        command.add_argument('--stage1-table', nargs='+', type=Path, required=True)
        command.add_argument('--table', nargs='+', type=Path, default=[])
        command.add_argument('--refinement', nargs='+', type=Path, default=[])
        command.add_argument('--accept-error', action='append', default=[])
        command.add_argument('--missing-member', action='append', default=[],
                             help='planned label with no row after its one rerun also failed')
        command.add_argument('--out', type=Path, required=True)
        if name == 'place':
            command.add_argument('--mode', choices=('initial', 'extend', 'refine'), default='initial')
            command.add_argument('--T', choices=TIMES)
    args = parser.parse_args()
    if args.command == 'place' and args.mode == 'refine' and args.T is None:
        parser.error('--T is required for refinement')
    run(args)


if __name__ == '__main__':
    main()
