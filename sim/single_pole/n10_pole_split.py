"""Split the N-10 stored fitted displacements using the fixed TM110 numerator."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from n10_diagnosis import pole_raw, result
from n10_records import digest, verify_record, write_json
from n10_stage2 import TIMES, load_tables, passing


def fixed_fit(rows, time, stored, count):
    """Fit only the stored labels at the stored origin, refusing invalid vertices."""
    support = stored['support']
    labels = [entry['label'] for entry in support]
    if len(labels) != count or len(set(labels)) != count:
        raise ValueError('stored support must have the requested distinct labels')
    selected = {row['label']: row for row in rows}
    if any(label not in selected for label in labels):
        raise ValueError('stored support label missing from stage 2')
    if any(entry['x'] != selected[entry['label']]['x'] for entry in support):
        raise ValueError('stored support coordinates differ from stage 2')
    x = np.asarray([selected[label]['x'] for label in labels])
    y = np.asarray([selected[label][f'J_{time}'] for label in labels])
    origin = stored['origin']
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(origin):
        return result(reason='nonfinite support or origin')
    a, b, c = np.linalg.lstsq(np.column_stack(((x - origin)**2, x - origin, np.ones(count))),
                            y, rcond=None)[0]
    if a >= 0:
        return result(reason='non-concave quadratic')
    vertex = float(origin - b / (2 * a))
    if not np.isfinite(vertex) or not min(x) <= vertex <= max(x):
        return result(reason='vertex outside stored support or nonfinite')
    return dict(**result(vertex), origin=origin, coefficients=[float(a), float(b), float(c)],
                support_labels=labels)


def self_check(rows, fit):
    """Stop before pole fits unless every stored vertex is reproduced to 1e-12."""
    errors = []
    for fitted in fit['results']:
        for family, time in (('fits', fitted['T']), ('full_fits', 'full')):
            for n in ('3', '5'):
                stored = fitted[family][n]
                for entry in stored['support']:
                    actual = next((row for row in rows if row['label'] == entry['label']), None)
                    if actual is None or actual[f'J_{time}'] != entry['J']:
                        raise ValueError('self-check: stored support label/objective differs from table')
                refit = fixed_fit(rows, time, stored, int(n))
                if refit['status'] != 'formed' or stored['vertex'] is None:
                    raise ValueError('self-check: stored vertex cannot be reproduced')
                error = abs(refit['value'] - stored['vertex'])
                if error > 1e-12:
                    raise ValueError('self-check: stored vertex differs by more than 1e-12')
                errors.append(error)
    print('N10_POLE_SPLIT_SELF_CHECK_PASSED', len(errors), max(errors), flush=True)
    return dict(status='passed', tolerance=1e-12, vertices_checked=len(errors), max_absolute_error=max(errors))


def record_objectives(detail, scene, keep_before_source_end=False):
    """Reuse the diagnosis record checks and unchanged pole/DFT/objective functions."""
    from n10_prelim import port_signals
    from r23_dl1 import s21_record, power_objective
    verify_record(Path(detail['record']), detail['record_sha256'])
    with np.load(detail['record'], allow_pickle=False) as saved:
        raw, dt, channels = saved['raw'], float(saved['dt']), saved['channels']
        source_end_s = float(saved['source_end_s'])
    if dt != scene[1]['dt_s'] or dt != detail['objectives']['dt_s']:
        raise ValueError('saved, objective and scene clocks differ')
    if channels.shape != (len(raw), 4):
        raise ValueError('identification channels are not V1/I1/V2/I2')
    for low in range(0, len(raw), 16384):
        high = min(len(raw), low + 16384)
        if not np.array_equal(channels[low:high], port_signals(raw[low:high], scene)):
            raise ValueError('identification channels differ from native V1/I1/V2/I2 map')
    replacement = pole_raw(raw, scene, detail['windows']['primary'], detail['windows']['window_steps'][0][0])
    if keep_before_source_end:
        n_e = int(np.ceil(source_end_s / dt))
        if not 0 < n_e < len(raw):
            raise ValueError('source end outside saved record')
        replacement[:n_e] = raw[:n_e]
    output = {}
    for row in detail['objectives']['values']:
        step = row['truncation_step']
        if not 0 < step <= len(raw):
            raise ValueError('truncation outside saved record')
        spectrum = s21_record(replacement[:step], scene, detail['objectives']['bins_hz'])
        output[row['label']] = power_objective(spectrum)
    if set(output) != set(TIMES):
        raise ValueError('each declared T and full required exactly once')
    if len(detail['objectives']['values']) != len(TIMES):
        raise ValueError('duplicate objective labels')
    return output


def split_rows(fit, pole_rows, diagnosis=None):
    """Report stored vertices/displacements and fixed-support pole counterparts."""
    output = []
    for fitted in fit['results']:
        time = fitted['T']
        for n in ('3', '5'):
            stored, full = fitted['fits'][n], fitted['full_fits'][n]
            vertex = fixed_fit(pole_rows, time, stored, int(n))
            reference = fixed_fit(pole_rows, 'full', full, int(n))
            displacement = (result(vertex['value'] - reference['value'])
                            if vertex['status'] == reference['status'] == 'formed' else
                            result(reason=f"T: {vertex['reason']}; full: {reference['reason']}"))
            actual_d = result(fitted[f'd_{n}'])
            difference = (result(actual_d['value'] - displacement['value'])
                          if actual_d['status'] == displacement['status'] == 'formed' else
                          result(reason=displacement['reason'] or actual_d['reason']))
            row = dict(T=time, count=int(n), support_labels=[entry['label'] for entry in stored['support']],
                       full_support_labels=[entry['label'] for entry in full['support']])
            for key, value in (('vertex', result(stored['vertex'])), ('full_vertex', result(full['vertex'])),
                               ('d_T', actual_d), ('pole_vertex', vertex), ('pole_full_vertex', reference),
                               ('pole_d_T', displacement), ('d_T_minus_pole_d_T', difference)):
                row.update({key: value['value'], key + '_status': value['status'], key + '_reason': value['reason']})
            output.append(row)
    if diagnosis is not None:
        add_diagnosis(output, fit, diagnosis)
    return output


def add_diagnosis(rows, fit, diagnosis):
    """Simulation input or post-processing routine."""
    for row in rows:
        fitted = next(entry for entry in fit['results'] if entry['T'] == row['T'])
        share = next(entry for entry in diagnosis['rows'] if entry['T'] == row['T'])
        a, b, c = fitted['fits'][str(row['count'])]['coefficients']
        curvature = result(-a / c) if c != 0 else result(reason='zero curvature denominator c')
        if curvature['status'] == 'formed' and curvature['value'] <= 0:
            curvature = result(reason='k_T must be positive')
        delta = (result(share['delta']) if share['delta_status'] == 'formed' else
                 result(reason=share.get('delta_reason') or 'delta_T not formed'))
        reason = curvature['reason'] or delta['reason']
        scale = (result(delta['value'] / curvature['value']) if reason is None else
                 result(reason=reason))
        if scale['status'] != 'formed':
            ratio = result(reason=scale['reason'])
        elif scale['value'] == 0:
            ratio = result(reason='zero S_T')
        elif row['d_T_minus_pole_d_T_status'] != 'formed':
            ratio = result(reason=row['d_T_minus_pole_d_T_reason'])
        else:
            ratio = result(abs(row['d_T_minus_pole_d_T']) / scale['value'])
        for key, value in (('k_T', curvature), ('delta_T', delta), ('S_T', scale), ('r_T', ratio)):
            row.update({key: value['value'], key + '_status': value['status'],
                        key + '_reason': value['reason']})


def run(args):
    """Validate the base inputs, self-check, then load nine records one at a time."""
    diagnosis = json.loads(args.diagnosis.read_text()) if args.diagnosis else None
    if diagnosis is not None and diagnosis['mesh'] != args.mesh:
        raise ValueError('diagnosis mesh differs from --mesh')
    fit = json.loads(args.fit.read_text())
    if fit['mesh'] != args.mesh or fit['extension_needs'] or any(row['refinement_used'] for row in fit['results']):
        raise ValueError('matching base fit without extension/refinement required')
    if [row['T'] for row in fit['results']] != list(TIMES):
        raise ValueError('base fit must contain each declared T and full in order')
    sources = {entry['path']: entry['sha256'] for entry in fit['sources']}
    if sources.get(str(args.table)) != digest(args.table):
        raise ValueError('table does not match base fit provenance')
    stage2 = passing(load_tables([args.table], args.mesh, fit))
    if len(stage2) != 9 or {row['label'] for row in stage2} != {f's2_{n:02d}' for n in range(9)}:
        raise ValueError('nine passing base stage-2 designs required')
    checked = self_check(stage2, fit)
    from n10_scene import build
    scene = build(args.mesh)
    poles, records, details = [], [], []
    for row in stage2:
        path = args.table.parent / row['label'] / 'readout.json'
        detail = json.loads(path.read_text())
        if (detail['mesh'] != args.mesh or detail['label'] != row['label'] or detail['x'] != row['x']
                or not detail['windows']['passed']):
            raise ValueError('per-design readout differs from passing table')
        for objective in detail['objectives']['values']:
            time = objective['label']
            if objective['J'] != row[f'J_{time}'] or objective['truncation_step'] != row[f'step_{time}']:
                raise ValueError('per-design objectives differ from table')
        values = record_objectives(detail, scene, args.keep_before_source_end)
        poles.append(dict(label=row['label'], x=row['x'], **{f'J_{t}': values[t] for t in TIMES}))
        records.append(dict(path=detail['record'], sha256=detail['record_sha256']))
        details.append(dict(path=str(path), sha256=digest(path)))
        print('N10_POLE_SPLIT_DESIGN_COMPLETE', row['label'], flush=True)
    rows = split_rows(fit, poles, diagnosis)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / 'pole_split.json', dict(mesh=args.mesh, rows=rows, self_check=checked,
        pole_objectives=poles, records=records, details=details,
        sources=[dict(path=str(path), sha256=digest(path)) for path in (args.table, args.fit, *([args.diagnosis] if args.diagnosis else []))],
        keep_before_source_end=bool(args.keep_before_source_end),
        formulas=dict(pole_objective='power_objective(s21_record(pole_raw[:truncation_step], scene, bins_hz)); record input denominator',
                      vertex='origin - b/(2*a); lstsq [(x-origin)^2, x-origin, 1]; stored support labels and origin',
                      pole_d_T='pole_vertex(T) - pole_vertex(full); each uses its own stored support',
                      difference='stored d_T - pole_d_T',
                      k_T='-a/c from stored fits coefficients [a,b,c]',
                      S_T='delta_T/k_T', r_T='abs(d_T-pole_d_T)/S_T'), conclusion=''))
    with (args.out / 'pole_split.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([{**row, 'support_labels': json.dumps(row['support_labels']),
                          'full_support_labels': json.dumps(row['full_support_labels'])} for row in rows])
    print('N10_POLE_SPLIT_COMPLETE', args.mesh, args.out, flush=True)


def main():
    """Expose the mesh, stage-2 table, base fit and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', choices=('0p5', '0p25', '0p167'), required=True)
    parser.add_argument('--table', type=Path, required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--diagnosis', type=Path)
    parser.add_argument('--keep-before-source-end', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
