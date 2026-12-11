"""N-10 stage-1 placement, saved forwards, and per-record stage-2 clocks."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
from copy import copy
import csv
import json
import math
from pathlib import Path
import re

from n10_records import digest, record_source_end, verify_record, write_json
from n10_scene import MESHES

T_TAU = (1., 1.5, 2., 3., 4.6, 6.6, 6.64)
X_STAGE1 = (-4., -2., 0., 2., 4.)


def objective_bins(target_hz, half_width_hz):
    """Return the ordered host-float64 bins with weights (1/2, 1, 1/2)."""
    if not all(math.isfinite(v) and v > 0 for v in (target_hz, half_width_hz)):
        raise ValueError('positive finite target and half-width required')
    if half_width_hz >= target_hz:
        raise ValueError('objective bins must be positive')
    return [target_hz - half_width_hz, target_hz, target_hz + half_width_hz]


def coordinate(f_hz, target_hz, half_width_hz):
    """Express an identified frequency relative to the fixed mesh half-width."""
    objective_bins(target_hz, half_width_hz)
    if not math.isfinite(f_hz):
        raise ValueError('finite identified frequency required')
    return (f_hz - target_hz) / half_width_hz


def truncations(peak_s, dt_s, tau_s, steps):
    """Count samples from time zero to peak + T tau; full means every sample."""
    if (not all(math.isfinite(v) for v in (peak_s, dt_s, tau_s))
            or peak_s < 0 or min(dt_s, tau_s, steps) <= 0):
        raise ValueError('invalid saved clock')
    rows = [dict(T_tau=t, label=f'{t:g}tau', requested_end_s=peak_s + t * tau_s,
                 truncation_step=round((peak_s + t * tau_s) / dt_s)) for t in T_TAU]
    if any(not 0 < row['truncation_step'] <= steps for row in rows):
        raise ValueError('requested T exceeds saved record')
    rows.append(dict(T_tau=None, label='full', requested_end_s=steps * dt_s,
                     truncation_step=steps))
    for row in rows:
        row['realized_end_s'] = row['truncation_step'] * dt_s
    return rows


def design_theta(theta_b, delta_epsilon):
    """Imitate round-39: add in host precision, then cast all 16 blocks to f32."""
    import numpy as np
    base = np.asarray(theta_b)
    if base.shape != (16,) or not np.isfinite(base).all() or not math.isfinite(delta_epsilon):
        raise ValueError('finite 16-block base and shift required')
    return np.asarray(base + delta_epsilon, np.float32)


def placement(scan_rows, preliminaries, target_hz, base_frequency_hz):
    """Simulation input or post-processing routine."""
    import numpy as np
    d = np.asarray([float(row['d_k']) for row in scan_rows], dtype=float)
    f = np.asarray([float(row['f110_hz']) for row in scan_rows], dtype=float)
    if len(d) < 2 or not np.isfinite(d).all() or not np.isfinite(f).all() or np.ptp(d) == 0:
        raise ValueError('finite scan rows with distinct shifts required')
    slope, intercept_offset = np.linalg.lstsq(np.column_stack([d, np.ones(len(d))]),
                                               f - target_hz, rcond=None)[0]
    if not math.isfinite(slope) or slope == 0:
        raise ValueError('nonzero finite frequency slope required')
    residual = f - (target_hz + intercept_offset + slope * d)
    fit = dict(slope_hz_per_delta_epsilon=float(slope), intercept_hz=float(target_hz + intercept_offset),
               residuals_hz=residual.tolist(), residual_rms_hz=float(np.sqrt(np.mean(residual**2))),
               residual_max_abs_hz=float(np.max(abs(residual))), scan_rows=[dict(d_k=float(a), f110_hz=float(b))
                                                                        for a, b in zip(d, f)])
    coarse = preliminaries['0p5']
    result = {}
    for mesh, prelim in preliminaries.items():
        hw = float(prelim['half_width_hz'])
        objective_bins(target_hz, hw)
        intercept = fit['intercept_hz'] if mesh == '0p5' else (
            base_frequency_hz + prelim['f_hz'] - coarse['f_hz'])
        centre = (target_hz - intercept) / slope
        result[mesh] = dict(mesh=mesh, target_hz=target_hz, half_width_hz=hw, tau_s=prelim['tau_s'],
            preliminary_f_hz=prelim['f_hz'], base_frequency_0p5_hz=base_frequency_hz,
            base_frequency_used_hz=intercept, base_frequency_is_estimate=mesh != '0p5',
            slope_x_per_delta_epsilon=float(slope / hw),
            slope_x_rescaling_formula='slope_x(mesh) = slope_x(0p5) * half_width(0p5) / half_width(mesh)',
            formula='delta_epsilon(x) = (target_hz - base_frequency_used_hz + x * half_width_hz) / slope_hz_per_delta_epsilon',
            base_frequency_formula=('least-squares intercept of round-39 f110_hz against d_k' if mesh == '0p5'
                                    else 'f_B(0p5) + f_0(mesh) - f_0(0p5); estimate'),
            centre_delta_epsilon=float(centre), fit=fit,
            designs=[dict(label=f's1_{i:02d}', delta_epsilon=float(centre + x * hw / slope), intended_x=x)
                     for i, x in enumerate(X_STAGE1)])
    return result


def load_prelim(path, mesh):
    """Require the passing preliminary of the requested mesh and its fixed clocks."""
    row = json.loads(path.read_text())
    if not row['passed'] or row['mesh'] != mesh:
        raise ValueError('passing matching-mesh preliminary required')
    if not all(math.isfinite(row[key]) and row[key] > 0
               for key in ('f_hz', 'half_width_hz', 'tau_s')):
        raise ValueError('invalid preliminary constants')
    return row


def place_job(args):
    """Write one placement JSON per mesh, naming and hashing every source input."""
    paths = {mesh: getattr(args, f'prelim_{mesh}') for mesh in MESHES}
    prelims = {mesh: load_prelim(path, mesh) for mesh, path in paths.items()}
    frozen = json.loads((args.inputs / 'frozen.json').read_text())
    comparator = json.loads(args.comparator.read_text())
    if not comparator['passed']:
        raise ValueError('passing comparator required before stage 1')
    base_f = next(row['f_hz'] for row in comparator['c'] if row['label'] == 'B_final')
    scan = args.inputs / 'onepole_scan_round39.csv'
    with scan.open() as stream:
        rows = list(csv.DictReader(stream))
    results = placement(rows, prelims, frozen['target_hz'], base_f)
    args.out.mkdir(parents=True, exist_ok=False)
    sources = dict(preliminaries={mesh: dict(path=str(path), sha256=digest(path)) for mesh, path in paths.items()},
                   scan=dict(path=str(scan), sha256=digest(scan)),
                   frozen=dict(path=str(args.inputs / 'frozen.json'), sha256=digest(args.inputs / 'frozen.json')),
                   comparator=dict(path=str(args.comparator), sha256=digest(args.comparator)))
    for mesh, row in results.items():
        row['sources'] = sources
        write_json(args.out / f'placement_{mesh}.json', row)
        print('N10_STAGE1_PLACEMENT', mesh, json.dumps(row['designs']), flush=True)


def checked_designs(rows):
    """Require unique labels and a finite placed shift or an indexed arm vector."""
    labels = set()
    for row in rows:
        label = row['label']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', label) or label in labels:
            raise ValueError('unique simple design labels required')
        if 'delta_epsilon' in row:
            if not math.isfinite(float(row['delta_epsilon'])):
                raise ValueError('finite design shift required')
        else:
            theta = row.get('theta')
            if not isinstance(theta, list) or len(theta) != 16 or not all(
                    isinstance(v, (int, float)) and math.isfinite(v) for v in theta):
                raise ValueError('16 finite theta values required')
            iteration = row.get('iteration')
            if not ((type(iteration) is int and 0 <= iteration <= 79) or iteration == 'end'):
                raise ValueError('checkpoint iteration must be an integer 0..79 or end')
        labels.add(label)
    if not rows:
        raise ValueError('at least one design required')
    return rows


def forward_job(args):
    """Acquire route A records and receipts before each design's pilot; refuse reuse."""
    from n10_comparator import acquire
    from n10_scene import build, environment, realized
    prelim = load_prelim(args.prelim, args.mesh)
    plan = json.loads(args.placement.read_text())
    if (plan['mesh'] != args.mesh or plan['half_width_hz'] != prelim['half_width_hz']
            or plan['tau_s'] != prelim['tau_s']):
        raise ValueError('placement and preliminary differ')
    designs = plan['designs'] if not args.design else [dict(label=label, delta_epsilon=float(delta))
                                                       for label, delta in args.design]
    if args.label:
        designs = [row for row in designs if row['label'] == args.label]
    checked_designs(designs)
    arms_path = args.inputs / 'arms.json'
    theta_b = json.loads(arms_path.read_text())['B']['theta']
    args.out.mkdir(parents=True, exist_ok=False)
    env = environment(True)
    scene = build(args.mesh)
    bins = objective_bins(plan['target_hz'], prelim['half_width_hz'])
    manifest = dict(mesh=args.mesh, environment=env, scene=scene[1], realized_grid=realized(scene),
        target_hz=plan['target_hz'], bins_hz=bins, half_width_hz=prelim['half_width_hz'], tau_s=prelim['tau_s'],
        duration_s=16 * prelim['tau_s'], preliminary=str(args.prelim), preliminary_sha256=digest(args.prelim),
        placement=str(args.placement), placement_sha256=digest(args.placement),
        arms=dict(path=str(arms_path), sha256=digest(arms_path), theta_B=theta_b),
        requested_designs=designs, forward_records=[], complete=False)
    destination = args.out / 'stage1_forward.json'
    write_json(destination, manifest)
    for row in designs:
        def saved(record):
            manifest['forward_records'].append(dict(record, **{key: value for key, value in row.items() if key != 'label'}))
            write_json(destination, manifest)
        acquire(scene, args.out, row['label'], design_theta(theta_b, float(row['delta_epsilon'])),
                manifest['duration_s'], bins, prelim, forward_only=True, on_forward=saved)
    manifest['complete'] = True
    write_json(destination, manifest)


def identified_windows(rows):
    """Apply the unchanged 0.25 percent alpha check and retain the basis witness."""
    if rows[0]['basis'] != rows[1]['basis']:
        raise ValueError('declared windows comparison basis mismatch')
    first, second = (row['tm110'] for row in rows)
    for mode in (first, second):
        if not all(math.isfinite(mode[key]) and mode[key] > 0 for key in ('f_hz', 'Q', 'alpha_per_s')):
            raise ValueError('invalid identified TM110')
    error = abs(second['alpha_per_s'] / first['alpha_per_s'] - 1)
    return dict(primary=first, check=second, alpha_relative=error, passed=error <= .0025,
                basis=rows[0]['basis'], window_steps=[row['window_steps'] for row in rows],
                realized_bounds_s=[row['realized_bounds_s'] for row in rows])


def record_objectives(record, scene, target_hz, half_width_hz, tau_s):
    """Use the comparator's s21_record and power_objective on each saved prefix."""
    import numpy as np
    from r23_dl1 import s21_record, power_objective
    bins = objective_bins(target_hz, half_width_hz)
    with np.load(record, allow_pickle=False) as saved:
        raw, dt, steps, peak = saved['raw'], float(saved['dt']), int(saved['steps']), float(saved['source_peak_s'])
    if dt != scene[1]['dt_s'] or len(raw) != steps:
        raise ValueError('saved record and rebuilt scene clocks differ')
    rows = truncations(peak, dt, tau_s, steps)
    for row in rows:
        spectrum = s21_record(raw[:row['truncation_step']], scene, bins)
        row.update(J=power_objective(spectrum), S21=spectrum)
    return dict(bins_hz=bins, weights=[.5, 1., .5], source_peak_s=peak, dt_s=dt, values=rows)


def readout_job(args):
    """Verify every manifest record first; identify every row and write JSON/CSV."""
    from n10_cpu import run_route
    from n10_scene import build
    from n10_identify import COMPARISON_PATHS
    prelim = load_prelim(args.prelim, args.mesh)
    if args.comparison != COMPARISON_PATHS[args.mesh]:
        raise ValueError('matching-mesh named equivalence comparison required')
    gate = json.loads(args.comparison.read_text())
    basis_prelim = json.loads(args.basis_prelim.read_text())
    if (gate['verdict'] != 'equivalent' or basis_prelim['mesh'] != args.mesh
            or gate['record_sha256'] != basis_prelim['record_sha256']):
        raise ValueError('equivalent comparison on matching-mesh preliminary required')
    comparison = dict(path=str(args.comparison), sha256=digest(args.comparison), verdict=gate['verdict'])
    records, labels = [], set()
    manifests = []
    for path in args.manifest:
        manifest = json.loads(path.read_text())
        if (not manifest['complete'] or manifest['mesh'] != args.mesh
                or manifest['half_width_hz'] != prelim['half_width_hz'] or manifest['tau_s'] != prelim['tau_s']):
            raise ValueError('complete matching-mesh manifest required')
        checked_designs(manifest['forward_records'])
        if manifest['requested_designs'] != [{key: row[key] for key in requested}
                                            for requested, row in zip(manifest['requested_designs'], manifest['forward_records'])]:
            raise ValueError('requested designs and saved records differ')
        if len(manifest['requested_designs']) != len(manifest['forward_records']):
            raise ValueError('manifest record count differs')
        for row in manifest['forward_records']:
            if row['label'] in labels:
                raise ValueError('duplicate label across manifests')
            labels.add(row['label'])
            record = path.parent / f"{row['label']}.npz"
            error = None
            try:
                receipt = json.loads(record.with_suffix('.receipt.json').read_text())
                if receipt['sha256'] != row['sha256']:
                    raise ValueError('manifest and receipt sha256 mismatch')
                verify_record(record, row['sha256'])
            except (OSError, ValueError, KeyError) as failure:
                error = f'{type(failure).__name__}: {failure}'
            records.append((record, row, manifest, path, error))
        manifests.append(dict(path=str(path), sha256=digest(path)))
    args.out.mkdir(parents=True, exist_ok=False)
    scene, table = build(args.mesh), []
    unreadable = False
    for record, row, manifest, manifest_path, input_error in records:
        local = copy(args)
        local.record, local.sha256 = record, row['sha256']
        local.target_hz = manifest['target_hz']
        local.out = args.out / row['label']
        local.out.mkdir()
        objectives, identified, primary, passed = None, None, None, False
        error = input_error
        if error is None:
            try:
                local.source_end_s = record_source_end(record)
                pilot = json.loads(record.with_suffix('.pilot.json').read_text())
                if pilot != row['pilot']:
                    raise ValueError('manifest and saved pilot differ')
                local.alpha, local.frequency = pilot['alpha_per_s'], pilot['f_hz']
                objectives = record_objectives(record, scene, manifest['target_hz'], prelim['half_width_hz'], prelim['tau_s'])
            except (OSError, ValueError, KeyError) as failure:
                input_error = error = f'{type(failure).__name__}: {failure}'
        if error is None:
            try:
                windows = [run_route(local, 'B', f'declared{i}', comparison=args.comparison,
                                     basis_prelim=args.basis_prelim) for i in (1, 2)]
                identified = identified_windows(windows)
                primary, passed = identified['primary'], identified['passed']
            except Exception as failure:
                error = f'{type(failure).__name__}: {failure}'
        unreadable = unreadable or input_error is not None
        output = dict(label=row['label'], delta_epsilon=row.get('delta_epsilon'), mesh=args.mesh,
            record=str(record), record_sha256=row['sha256'], manifest=str(manifest_path),
            preliminary=str(args.prelim), preliminary_sha256=digest(args.prelim), comparison=comparison,
            status='unreadable' if input_error else ('identified' if passed else 'cannot judge'),
            error=error, windows=identified,
            f_TM110_hz=primary['f_hz'] if passed else None, Q_L=primary['Q'] if passed else None,
            alpha_per_s=primary['alpha_per_s'] if passed else None,
            x=coordinate(primary['f_hz'], manifest['target_hz'], prelim['half_width_hz']) if passed else None,
            objectives=objectives)
        if 'delta_epsilon' not in row:
            output.update(iteration=row['iteration'], theta=row['theta'])
        write_json(local.out / 'readout.json', output)
        table_row = {key: output[key] for key in ('label', 'delta_epsilon', 'f_TM110_hz', 'Q_L', 'alpha_per_s', 'x', 'status', 'error')}
        if 'delta_epsilon' not in row:
            table_row.update(iteration=row['iteration'], theta=row['theta'])
        table_row.update(window_check=passed, window_alpha_relative=identified['alpha_relative'] if identified else None,
                         manifest=str(manifest_path))
        for label in [f'{t:g}tau' for t in T_TAU] + ['full']:
            table_row[f'J_{label}'] = None
            table_row[f'step_{label}'] = None
        if objectives:
            for value in objectives['values']:
                table_row[f"J_{value['label']}"] = value['J']
                table_row[f"step_{value['label']}"] = value['truncation_step']
        table.append(table_row)
        with (args.out / 'readout.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for item in table for key in item)))
            writer.writeheader()
            writer.writerows(table)
        write_json(args.out / 'readout.json', dict(manifests=manifests, rows=table,
            complete=len(table) == len(records) and not unreadable))
    if unreadable or any(row['error'] for row in table):
        raise RuntimeError('one or more records unreadable or with an identification error; see per-record errors')


def main():
    """Place stage 1, run a design list, or read one or more forward manifests."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='mode', required=True)
    place = commands.add_parser('place')
    place.add_argument('--inputs', type=Path, required=True)
    place.add_argument('--comparator', type=Path, required=True)
    for mesh in MESHES:
        place.add_argument(f'--prelim-{mesh}', type=Path, required=True)
    place.add_argument('--out', type=Path, required=True)
    forward = commands.add_parser('forward')
    forward.add_argument('--inputs', type=Path, required=True)
    forward.add_argument('--placement', type=Path, required=True)
    forward.add_argument('--design', nargs=2, action='append', metavar=('LABEL', 'DELTA_EPSILON'))
    forward.add_argument('--label')
    readout = commands.add_parser('readout')
    readout.add_argument('--manifest', nargs='+', type=Path, required=True)
    readout.add_argument('--comparison', type=Path, required=True)
    readout.add_argument('--basis-prelim', type=Path, required=True)
    readout.add_argument('--old-tree', type=Path, required=True)
    readout.add_argument('--new-tree', type=Path, required=True)
    readout.add_argument('--cpus', type=int, required=True)
    for command in (forward, readout):
        command.add_argument('--mesh', choices=MESHES, required=True)
        command.add_argument('--prelim', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dict(place=place_job, forward=forward_job, readout=readout_job)[args.mode](args)


if __name__ == '__main__':
    main()
