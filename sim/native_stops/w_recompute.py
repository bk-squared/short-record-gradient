'Simulation input or numerical reduction.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import n1_analyse as n1
import n1_cases45 as cases45
from w_least_squares import case2_item4, recovered_maximum

DEPTHS = ('d0.5', 'd1.0', 'd1.0-QL2607', 'd1.5', 'd2.0', 'd2.5')
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['cases45-root'])
CASES45 = _public_input('cases45-root')
CASE2_DT = 1.42824e-12


def read(path):
    """Read stored JSON without changing it."""
    return json.loads(Path(path).read_text())


def write(path, value):
    """Stream finite JSON into a new output file, refusing replacement."""
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def energy_rows(record):
    """Select stored energy criteria, including native EndCriteria rows."""
    return [row for row in record['stops']
            if row['criterion'].startswith(('energy', 'EndCriteria'))]


def output_case(out, label, t, energy, alpha, te, stops, sources,
                *, reference=None, window_samples=None, clock=None):
    """Share one fit across criterion rows while retaining each own reference."""
    references = [reference if reference is not None else (row.get('event') or {}).get('reference')
                  for row in stops]
    fit_reference = next((value for value in references if value is not None), 1.)
    fit = n1.energy_share_least_squares(t, energy, alpha, te, fit_reference,
                                      window_samples=window_samples)
    rows = []
    summary = []
    for row, level in zip(stops, references):
        status = fit['status'] if level is not None else 'cannot judge'
        share = fit['C'] / level if status == 'fit' else 'cannot judge'
        stored_stop_status = row.get('status')
        stop_fields = {key: row[key] for key in
                       ('event', 'bracket', 'time_s', 'alpha_T', 'alpha_T_bracket', 'lower_values')
                       if key in row}
        rows.append(dict(stored_stop_status=stored_stop_status, stop_fields=stop_fields,
                         criterion=row['criterion'], reference=level, w=share, status=status,
                         reason=None if level is not None else 'stored event has no reference'))
        summary.append(dict(stored_stop_status=stored_stop_status,
                            stop_fields=json.dumps(stop_fields), case=label, criterion=row['criterion'], w=share, status=status,
                            first_window=json.dumps(fit['window_s']),
                            C_range=json.dumps(fit['C_range']), floor_alpha_T=fit['floor']['alpha_T']))
    common = {key: value for key, value in fit.items() if key not in ('inputs', 'w', 'status')}
    common['inputs'] = {key: value for key, value in fit['inputs'].items() if key != 'reference'}
    common['status'] = fit['status']
    folder = out / label
    folder.mkdir()
    write(folder / 'w.json', dict(case=label, sources=[str(path) for path in sources],
                                 fit=common, rows=rows, clock=clock,
                                 scope='w only; stored stops and other quantities unchanged'))
    print('W_RECOMPUTE_COMPLETE ' + label, flush=True)
    return fit, summary


def recompute(work, out):
    """Reuse the analyses' NPZ/log loaders without replaying or re-identifying."""
    work, out = Path(work).resolve(), Path(out).resolve()
    n1_root, n8_root = work / 'n1-native-stops', work / 'depths'
    patch = work / 'residue/openems'
    protected = [work / 'native-case1', work / 'native-case2', n1_root / CASES45] + [n8_root, patch]
    if any(out.is_relative_to(path) for path in protected):
        raise ValueError('output must be outside stored input folders')
    out.mkdir(parents=True, exist_ok=False)
    summary = []
    for case in ('case1', 'case2'):
        root = work / ('native-' + case)
        analysis, meta = read(root / 'analysis.json'), read(root / 'meta.json')
        alpha = analysis['identification']['windows'][0]['alpha_per_s']
        te = meta['source_end_s']
        sources = [root / 'analysis.json', root / 'meta.json']
        maximum = None
        if case == 'case1':
            sources.append(root / 'reference.npz')
            with np.load(sources[-1]) as data:
                t, energy = data['energy_t'], data['energy']
        else:
            sources.append(root / 'nominal/_openems_stdout.log')
            native = n1.openems_energy(sources[-1].read_text())
            for row in native:
                row['time_s'] = row['step'] * CASE2_DT
            t = np.array([row['time_s'] for row in native])
            energy = np.array([row['energy'] for row in native])
            maximum = recovered_maximum(native, te)
        fit, rows = output_case(out, case, t, energy, alpha, te, energy_rows(analysis), sources,
                                reference=maximum)
        summary.extend(rows)
        if case == 'case2':
            nominal_log = root / 'end_1e-05_nominal/_openems_stdout.log'
            native = n1.openems_energy(nominal_log.read_text())
            for row in native:
                row['time_s'] = row['step'] * CASE2_DT
            diagnostic = case2_item4(fit, maximum, recovered_maximum(native, te), alpha, te)
            diagnostic['sources'] = [str(path) for path in [*sources, nominal_log]]
            write(out / 'case2_item4.json', diagnostic)
    results_path = n1_root / CASES45 / 'cases45.json'
    results = read(results_path)
    for label in ('case4', *DEPTHS):
        root = n8_root / ('d1.0-QL2607' if label == 'case4' else label)
        analysis = results['case4'] if label == 'case4' else read(root / 'analysis.json')
        alpha = analysis['alpha_per_s'] if label == 'case4' else analysis['identification']['alpha_per_s'][0]
        te = read(root / 'pulse.json')['source_end_s']
        with np.load(root / 'reference.npz') as data:
            t, energy = data['energy_time_s'], data['energy'][:, 0]
        _, rows = output_case(out, label, t, energy, alpha, te, energy_rows(analysis),
                               [results_path if label == 'case4' else root / 'analysis.json',
                                root / 'pulse.json', root / 'reference.npz'])
        summary.extend(rows)
    analysis = results['case5']
    alpha = analysis['alpha_per_s']
    te = read(patch / 'meta.json')['source_end_s']
    native = read(patch / 'nominal/record.json')
    with np.load(patch / 'nominal/port_record.npz') as data:
        port_spacing = float(np.median(np.diff(data['u_time'])))
    dt, stride = cases45.energy_clock(port_spacing, native['solver']['dt_s'])
    log = patch / 'nominal/_openems_stdout.log'
    log_text = log.read_text()
    all_energy = cases45.parse_energy(log_text, dt, float('inf'))
    energy = cases45.parse_energy(log_text, dt, analysis['reference']['T_c_s'])
    t = np.array([row['time_s'] for row in energy])
    values = np.array([row['energy'] for row in energy])
    _, rows = output_case(out, 'case5', t, values, alpha, te, energy_rows(analysis),
                           [results_path, patch / 'meta.json', patch / 'nominal/record.json',
                            patch / 'nominal/port_record.npz', log],
                           reference=recovered_maximum(all_energy, te), window_samples=5,
                           clock=dict(energy_step_dt_s=dt, port_sample_steps=stride,
                                      source='n1_cases45.energy_clock and parse_energy'))
    summary.extend(rows)
    with (out / 'summary.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['case', 'criterion', 'w', 'status',
                                                    'stored_stop_status', 'stop_fields',
                                                    'first_window', 'C_range', 'floor_alpha_T'])
        writer.writeheader()
        writer.writerows(summary)


def main():
    """Require an explicit fresh output path; defaults name only stored inputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    recompute(args.work_root, args.out)


if __name__ == '__main__':
    main()
