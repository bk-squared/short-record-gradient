"""Implement the fixed N-10 item-8 diagnostics without assigning a cause."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from n10_records import digest, verify_record, write_json
from n10_stage2 import TIMES, load_tables, passing


def result(value=None, reason=None):
    """Return a finite scalar or an explicit reason why it was not formed."""
    if reason is None and (value is None or not np.isfinite(value)):
        reason = 'nonfinite or missing value'
    return dict(value=None if reason else float(value), status='not formed' if reason else 'formed', reason=reason)


def asymmetry(rows, time, vertex):
    """Evaluate the not-a-knot spline through all passing stage-1/2 designs."""
    selected = passing(rows)
    if vertex is None or len(selected) < 4:
        return result(reason='valid full-run vertex and four passing designs required')
    x = np.array([row['x'] for row in selected])
    if vertex - 1 < x[0] or vertex + 1 > x[-1]:
        return result(reason='side outside realised x range; no extrapolation')
    spline = CubicSpline(x, [row[f'J_{time}'] for row in selected], bc_type='not-a-knot', extrapolate=False)
    centre = float(spline(vertex))
    if centre == 0:
        return result(reason='zero objective at full-run vertex')
    return result((spline(vertex + 1) - spline(vertex - 1)) / centre)


def alpha_slope(rows, vertex):
    """Fit alpha against all nine stage-2 x and divide by nearest-design alpha."""
    selected = passing(rows)
    if vertex is None or len(rows) != 9 or len(selected) != 9:
        return result(reason='nine passing stage-2 designs and valid five-point vertex required')
    nearest = min(selected, key=lambda row: abs(row['x'] - vertex))
    x = np.array([row['x'] for row in selected])
    alpha = np.array([float(row['alpha_per_s']) for row in selected])
    if not np.isfinite(alpha).all() or np.any(alpha <= 0):
        return result(reason='positive finite alpha required')
    slope = np.linalg.lstsq(np.column_stack((x - x.mean(), np.ones(len(x)))), alpha, rcond=None)[0][0]
    return dict(**result(slope / float(nearest['alpha_per_s'])), nearest_label=nearest['label'],
                nearest_x=nearest['x'], alpha_at_nearest=float(nearest['alpha_per_s']),
                slope_per_s=float(slope), units='per half-width')


def complex_values(values):
    """Decode n10_records.write_json's explicit real/imaginary representation."""
    return np.asarray([complex(value['re'], value['im']) for value in values])


def pole_raw(raw, scene, primary, n_ref):
    """Keep input wires unchanged; replace output wires by the real TM110 pair."""
    residues = complex_values(primary['residues'])
    if residues.shape != (4,) or not np.isfinite(residues).all():
        raise ValueError('identification channels are not four finite V1/I1/V2/I2 residues')
    if len(scene[4]) != 2 or not 0 <= n_ref < len(raw):
        raise ValueError('two wire ports and a primary-window reference required')
    dt = scene[1]['dt_s']
    pole = -primary['alpha_per_s'] + 2j * np.pi * primary['f_hz']
    if not np.isfinite(pole) or pole.real >= 0 or pole.imag <= 0:
        raise ValueError('passive positive-frequency TM110 required')
    grid = scene[0]._build_nonuniform_grid()
    start, stop, names = scene[4][1]
    nc = len(names) - 4
    if nc < 1 or stop - start != len(names):
        raise ValueError('native output wire map required')
    replacement = np.array(raw, dtype=float, copy=True)
    for low in range(0, len(raw), 16384):
        high = min(len(raw), low + 16384)
        exponential = np.exp(pole * ((np.arange(low, high) - n_ref) * dt))
        vi = 2 * np.real(exponential[:, None] * residues[None, 2:])
        replacement[low:high, start:stop] = 0
        replacement[low:high, start] = -vi[:, 0] / float(grid.dz[0])
        replacement[low:high, start + nc] = vi[:, 1] / float(grid.dy_arr[0])
    return replacement


def direct_shares(raw, scene, primary, n_ref, objectives):
    """Use the original input wires and the frozen DFT for the pole numerator."""
    from r23_dl1 import s21_record
    try:
        replacement = pole_raw(raw, scene, primary, n_ref)
    except (ValueError, KeyError, TypeError) as error:
        return {row['label']: result(reason=str(error)) for row in objectives['values']}
    target = objectives['bins_hz'][1]
    output = {}
    for row in objectives['values']:
        step = row['truncation_step']
        if not 0 < step <= len(raw):
            raise ValueError('truncation outside saved record')
        actual = complex_values(row['S21'])[1]
        if abs(actual) == 0:
            output[row['label']] = result(reason='zero stored S21 at target')
            continue
        predicted = s21_record(replacement[:step], scene, [target])[0]
        output[row['label']] = result(abs(actual - predicted) / abs(actual))
    return output


def record_shares(detail, scene):
    """Verify the saved record, channel order and window clock before pole use."""
    from n10_prelim import port_signals
    verify_record(Path(detail['record']), detail['record_sha256'])
    values = detail['objectives']['values']
    try:
        with np.load(detail['record'], allow_pickle=False) as saved:
            raw = saved['raw']
            dt = float(saved['dt'])
            channels = saved['channels']
        if dt != scene[1]['dt_s'] or dt != detail['objectives']['dt_s']:
            raise ValueError('saved, objective and scene clocks differ')
        if channels.shape != (len(raw), 4):
            raise ValueError('identification channels are not V1/I1/V2/I2')
        for low in range(0, len(raw), 16384):
            high = min(len(raw), low + 16384)
            if not np.array_equal(channels[low:high], port_signals(raw[low:high], scene)):
                raise ValueError('identification channels differ from native V1/I1/V2/I2 map')
        n_ref = detail['windows']['window_steps'][0][0]
        return direct_shares(raw, scene, detail['windows']['primary'], n_ref, detail['objectives'])
    except (KeyError, ValueError, TypeError) as error:
        return {row['label']: result(reason=str(error)) for row in values}


def run(args):
    """Simulation input or post-processing routine."""
    fit = json.loads(args.fit.read_text())
    if fit['mesh'] != args.mesh or fit['extension_needs']:
        raise ValueError('matching base fit with no extension needs required')
    tables = [*args.stage1_table, *args.table]
    sources = {entry['path']: entry['sha256'] for entry in fit['sources']}
    for path in tables:
        if sources.get(str(path)) != digest(path):
            raise ValueError('table does not match base fit provenance')
    stage1 = load_tables(args.stage1_table, args.mesh, fit)
    stage2 = load_tables(args.table, args.mesh, fit)
    vertices = fit['x_star_infinity']
    if any(row['refinement_used'] for row in fit['results']):
        raise ValueError('base fit required; refinement results refused')
    slope = alpha_slope(stage2, vertices['5'])
    delta = {time: result(reason='valid nearest stage-2 design required') for time in TIMES}
    nearest = None
    if slope['status'] == 'formed':
        from n10_scene import build
        nearest = slope['nearest_label']
        for path in args.table:
            detail_path = path.parent / nearest / 'readout.json'
            if detail_path.is_file():
                detail = json.loads(detail_path.read_text())
                table_row = next(row for row in stage2 if row['label'] == nearest)
                if detail['mesh'] != args.mesh or detail['x'] != table_row['x'] or not detail['windows']['passed']:
                    raise ValueError('nearest design detail differs from passing table')
                for row in detail['objectives']['values']:
                    if row['J'] != table_row[f"J_{row['label']}"] or row['truncation_step'] != table_row[f"step_{row['label']}"]:
                        raise ValueError('nearest objectives differ from table')
                delta = record_shares(detail, build(args.mesh))
                break
        else:
            raise ValueError('nearest per-design readout missing')
    rows = []
    for fitted in fit['results']:
        time = fitted['T']
        row = dict(T=time)
        for n in ('3', '5'):
            row[f'd_{n}'] = fitted[f'd_{n}']
            row[f'd_{n}_status'] = 'formed' if fitted[f'd_{n}'] is not None else 'not formed'
            row[f'x_infinity_{n}'] = vertices[n]
            a = asymmetry(stage1 + stage2, time, vertices[n])
            row.update({f'a_{n}': a['value'], f'a_{n}_status': a['status'], f'a_{n}_reason': a['reason']})
        share = delta[time]
        row.update(delta=share['value'], delta_status=share['status'], delta_reason=share['reason'])
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / 'diagnosis.json', dict(mesh=args.mesh, smoke=args.smoke, rows=rows,
        dalpha_dx=slope, direct_design=nearest,
        formulas=dict(a='[J_T(x_infinity+1)-J_T(x_infinity-1)]/J_T(x_infinity); not-a-knot, all passing stage 1+2',
                      delta='abs(S21_T-S21p_T)/abs(S21_T); record input denominator; real TM110 conjugate pair',
                      dalpha_dx='OLS slope(alpha,x)/alpha(nearest x_infinity_5)'),
        sources=[dict(path=str(path), sha256=digest(path)) for path in [*tables, args.fit]],
        conclusion=''))
    with (args.out / 'diagnosis.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('N10_DIAGNOSIS_COMPLETE', args.mesh, args.out, flush=True)


def main():
    """Expose the mesh, both readout tables, base fit, output and one-record smoke."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', choices=('0p5', '0p25', '0p167'), required=True)
    parser.add_argument('--stage1-table', type=Path, nargs='+', required=True)
    parser.add_argument('--table', type=Path, nargs='+', required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='one record: the nearest stage-2 design required by item 8')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
