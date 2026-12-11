"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from n10_records import record_source_end, save_record, verify_record, write_json


def run_route(args, route, label, *, times=None, comparison=None, basis_prelim=None):
    """Each route gets a fresh interpreter and exactly one rfx source tree."""
    root = args.old_tree if route == 'A' else args.new_tree
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), str(Path(__file__).parent),
                  str(Path(__file__).parent.parent)]), JAX_PLATFORMS='cpu')
    threads = str(args.cpus)
    env.update(OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
               BLIS_NUM_THREADS=threads, VECLIB_MAXIMUM_THREADS=threads)
    destination = args.out / f'{label}_{route}.json'
    command = [sys.executable, str(Path(__file__).with_name('n10_identify.py')), str(args.record),
               '--expected-sha256', args.sha256, '--route', route, '--alpha', str(args.alpha),
               '--frequency', str(args.frequency), '--target-hz', str(args.target_hz),
               '--source-end-s', str(args.source_end_s), '--out', str(destination)]
    if times is None:
        command += ['--window', label]
    else:
        command += ['--times', *map(str, times)]
    if comparison is None and route == 'B' and times is not None:
        comparison = args.comparison
    if comparison is not None:
        command += ['--comparison', str(comparison)]
    if basis_prelim is not None:
        command += ['--basis-prelim', str(basis_prelim)]
    subprocess.run(command, env=env, check=True)
    return json.loads(destination.read_text())


def declared_result(args, rows):
    """Return the existing identify_windows schema and bounded extension decision."""
    from n10_scene import extension_duration, scales
    modes = []
    for row in rows:
        mode = row['tm110']
        modes.append(dict(f_hz=mode['f_hz'], alpha_per_s=mode['alpha_per_s'], Q=mode['Q'],
                          **scales(mode['f_hz'], mode['Q']),
                          bounds_s=row['realized_bounds_s'], window_steps=row['window_steps'],
                          realized_bounds_s=row['realized_bounds_s'], tracking=mode['tracking'],
                          poles=row['model']['s']))
    relative = abs(modes[1]['alpha_per_s']/modes[0]['alpha_per_s']-1)
    windows = dict(primary=modes[0], check=modes[1], alpha_relative=relative,
                   passed=relative <= .0025, alpha_seed_per_s=args.alpha)
    import numpy as np
    with np.load(args.record, allow_pickle=False) as saved:
        duration = float(saved['dt']) * int(saved['steps'])
    decision = extension_duration(duration, modes[0]['alpha_per_s'], modes[0]['Q'],
                                  q_extended=args.q_extended, window_extended=args.window_extended,
                                  window_ok=windows['passed'])
    return dict(windows=windows, **modes[0], passed=windows['passed'] and decision[0] <= duration,
                duration_s=duration,
                extension=dict(duration_s=decision[0], q_extended=decision[1],
                               window_extended=decision[2], required=decision[0] > duration),
                mesh=args.mesh, record_sha256=args.sha256)


def comparison_job(args):
    """Persist the A/B verdict before recording nonfatal attribution outcomes."""
    for i in (1, 2):
        for route in 'AB':
            run_route(args, route, f'compare{i}')
    subprocess.run([sys.executable, str(Path(__file__).with_name('n10_compare.py')),
                    '--directory', str(args.out), '--out', str(args.out/'comparison.json')], check=True)
    summary = dict(runs=[], comparison='comparison.json')
    rows = {route: [] for route in 'ABC'}
    for i in (1, 2):
        for route in 'ABC':
            label = f'attribution{i}'
            try:
                rows[route].append(run_route(args, route, label))
                status = dict(window=label, route=route, status='completed')
            except Exception as error:
                status = dict(window=label, route=route, status='failed',
                              error_type=type(error).__name__, error=str(error))
                write_json(args.out/f'{label}_{route}.json', status)
            summary['runs'].append(status)
            write_json(args.out/'attribution_summary.json', summary)
    if all(row['status'] == 'completed' for row in summary['runs']):
        from n10_compare import compare
        try:
            report = compare(rows['A'], rows['B'], rows['C'])
            report.pop('verdict')
            report.pop('misses')
            write_json(args.out/'attribution.json', report)
            summary['report_status'] = 'completed'
        except Exception as error:
            summary.update(report_status='failed', error_type=type(error).__name__, error=str(error))
        write_json(args.out/'attribution_summary.json', summary)


def declared_job(args):
    """Simulation input or post-processing routine."""
    rows = [run_route(args, 'B', f'declared{i}', comparison=args.comparison) for i in (1, 2)]
    try:
        result = declared_result(args, rows)
    except RuntimeError as error:
        write_json(args.out/'stopped.json', dict(reason=str(error), mesh=args.mesh,
                   record_sha256=args.sha256, windows=rows, q_extended=args.q_extended,
                   window_extended=args.window_extended))
        raise
    write_json(args.out/'preliminary.json', result)


def comparator_job(args):
    """Verify all six saved acquisitions, then stop at the first comparator miss."""
    from copy import copy
    import numpy as np
    from n10_comparator import start_rule, objective_rule, arm_rule
    from n10_scene import START_HZ, build
    from r23_dl1 import s21_record, power_objective
    manifest = json.loads((args.forward_dir / 'comparator_forward.json').read_text())
    prelim = json.loads(args.prelim.read_text())
    if not prelim['passed'] or prelim['mesh'] != '0p5':
        raise RuntimeError('passing 0.5 mm preliminary required')
    records = manifest['forward_records']
    expected = ['start'] + [f"scan_{int(r['k']):02d}" for r in manifest['scan_rows']] + ['A_final', 'B_final']
    if [r['label'] for r in records] != expected:
        raise ValueError('six comparator records in declared order required')
    for row in records:
        path = args.forward_dir / f"{row['label']}.npz"
        receipt = json.loads(path.with_suffix('.receipt.json').read_text())
        verify_record(path, receipt['sha256'])
        if row['sha256'] != receipt['sha256']:
            raise ValueError('manifest and receipt sha256 mismatch')
    report = dict(environment=manifest.get('environment'), inputs=manifest.get('inputs'),
                  scene=manifest.get('scene'), realized_grid=manifest.get('realized_grid'),
                  a=None, b=[], c=[], scan_selection=manifest['scan_selection'],
                  preliminary=str(args.prelim), forward_directory=str(args.forward_dir),
                  comparison=str(args.comparison),
                  comparison_sha256=hashlib.sha256(args.comparison.read_bytes()).hexdigest(),
                  declared_preliminaries={}, passed=False)

    def save():
        write_json(args.out / 'comparator.json', report)

    save()
    scene = None
    for index, row in enumerate(records):
        label = row['label']
        local = copy(args)
        local.record = args.forward_dir / f'{label}.npz'
        local.sha256 = row['sha256']
        local.source_end_s = record_source_end(local.record)
        pilot = json.loads((args.forward_dir / f'{label}.pilot.json').read_text())
        local.alpha, local.frequency = pilot['alpha_per_s'], pilot['f_hz']
        local.mesh, local.q_extended, local.window_extended = '0p5', False, False
        local.out = args.out / label
        local.out.mkdir(parents=True, exist_ok=True)
        rows = [run_route(local, 'B', f'declared{i}', comparison=args.comparison,
                          basis_prelim=args.prelim) for i in (1, 2)]
        if rows[0]['basis'] != rows[1]['basis']:
            raise ValueError('declared windows comparison basis mismatch')
        declared = declared_result(local, rows)
        declared['basis'] = rows[0]['basis']
        write_json(local.out / 'preliminary.json', declared)
        report['declared_preliminaries'][label] = declared
        if not declared['passed']:
            check = dict(label=label, status='cannot judge', passed=False)
        elif index == 0:
            check = start_rule(declared['f_hz'], declared['Q'], START_HZ, 2492.1997,
                               prelim['half_width_hz'])
        elif index < 4:
            if scene is None:
                scene = build('0p5')
            frozen_row = manifest['scan_rows'][index - 1]
            with np.load(local.record, allow_pickle=False) as saved:
                raw, dt = saved['raw'], float(saved['dt'])
            bins = manifest['frozen']['bins_hz']
            n2 = round(2 * 1.3038788e-7 / dt)
            j2 = power_objective(s21_record(raw[:n2], scene, bins))
            full = power_objective(s21_record(raw, scene, bins))
            check = objective_rule(j2, full, float(frozen_row['J_T_2.0']),
                                   float(frozen_row['J_host_full']))
            check.update(k=int(frozen_row['k']), d_k=float(frozen_row['d_k']))
        else:
            check = arm_rule(declared['f_hz'], float(manifest['finals'][label]['f_hz']),
                             manifest['frozen']['target_hz'], prelim['half_width_hz'])
            check['label'] = label
        section = 'a' if index == 0 else 'b' if index < 4 else 'c'
        if section == 'a':
            report['a'] = check
        else:
            report[section].append(check)
        save()
        if not check['passed']:
            raise RuntimeError(f'comparator ({section}) {label} {check.get("status", "failed")}; N-10 stopped')
    report['passed'] = True
    save()


def main():
    """Drive one CPU job; smoke uses only the authorized synthetic two-mode record."""
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('compare', 'declared', 'smoke', 'comparator'), required=True)
    p.add_argument('--old-tree', type=Path, required=True)
    p.add_argument('--new-tree', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--forward-dir', type=Path)
    p.add_argument('--prelim', type=Path)
    p.add_argument('--record', type=Path)
    p.add_argument('--sha256')
    p.add_argument('--pilot', type=Path)
    p.add_argument('--target-hz', type=float, default=6091415157.384745)
    p.add_argument('--source-end-s', type=float)
    p.add_argument('--comparison', type=Path)
    p.add_argument('--mesh')
    p.add_argument('--q-extended', action='store_true')
    p.add_argument('--window-extended', action='store_true')
    p.add_argument('--cpus', type=int, default=int(os.environ.get('N10_CPUS', '1')))
    args = p.parse_args()
    if args.cpus < 1:
        p.error('positive CPU count required')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'comparator':
        if args.forward_dir is None or args.prelim is None or args.comparison is None:
            p.error('forward-dir, prelim and comparison are required')
        comparator_job(args)
        return
    if args.mode == 'smoke':
        import numpy as np
        args.alpha = math.pi * 6.08e9 / 100
        args.frequency = args.target_hz = 6.08e9
        args.source_end_s = 0.
        dt = 9.532874347654823e-13
        t = np.arange(40000)*dt
        s = np.array([-args.alpha+2j*np.pi*6.08e9, -math.pi*6.5e9/80+2j*np.pi*6.5e9])
        residues = np.array([[1, 2j, .5+.3j, -.7j], [.3j, .2, -.4j, .6]])
        channels = np.exp(t[:, None]*s) @ residues
        args.record = args.out / 'synthetic.npz'
        receipt = save_record(args.record, dict(raw=channels, S=np.zeros((1, 2, 2)), steps=40000),
                              np.zeros(16), dt, source_end_s=0., channels=channels)
        args.sha256 = receipt['sha256']
        rows = {route: [run_route(args, route, f'compare{i}', times=(n/args.alpha, n/args.alpha+10e-9))
                         for i, n in ((1, 2), (2, 3))] for route in 'ABC'}
        from n10_compare import compare
        report = compare(rows['A'], rows['B'], rows['C'])
        write_json(args.out / 'comparison.json', report)
        from n10_identify import maximum_samples, plan
        from rfx.ringdown._pencil import _check_identification_memory
        reference_alpha = math.pi * 6084091396.610092 / 2492.1997
        planning = []
        for mesh, divisor in (('0p5', 1), ('0p25', 2), ('0p167', 3)):
            mesh_dt = dt / divisor
            for cap in (32, 4):
                n = maximum_samples(mesh_dt, cap*2**30)
                charge = plan(n, mesh_dt)
                _check_identification_memory(n, (charge['Nd'], 4), bound=cap*2**30, pencil_parameter=.33)
                planning.append(dict(mesh=mesh, cap_gib=cap, dt_s=mesh_dt, samples=n,
                                     seconds=n*mesh_dt, alpha_duration=n*mesh_dt*reference_alpha,
                                     **charge))
        write_json(args.out/'window_planning.json', dict(
            status='prospective; reference Q=2492.1997 and f=6084091396.610092 Hz; actual jobs use saved dt and pilot alpha',
            rows=planning))
        print('N10_WINDOW_PLANNING', (args.out/'window_planning.json').read_text(), flush=True)
        print('N10_SMOKE_Q1_Q6', json.dumps(json.loads((args.out/'comparison.json').read_text())), flush=True)
        return
    if args.record is None or args.sha256 is None or args.pilot is None:
        p.error('record, sha256 and pilot are required')
    pilot = json.loads(args.pilot.read_text())
    args.alpha, args.frequency = pilot['alpha_per_s'], pilot['f_hz']
    verify_record(args.record, args.sha256)
    args.source_end_s = record_source_end(args.record, args.source_end_s)
    if args.mode == 'compare':
        comparison_job(args)
    else:
        declared_job(args)


if __name__ == '__main__':
    main()
