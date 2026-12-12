'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n2-cause-check-stored-reference', 'n2-cause-check-input-2'])
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = _public_sim


def load_spectra():
    """Execute unchanged source definitions with their original NumPy namespace."""
    namespace = {'np': np}
    sources = {}
    for filename, name in [('round5_common.py', 'dft'), ('o2_openems.py', 'spectra')]:
        path = _public_sim / ('common' if filename == 'round5_common.py' else 'openems') / filename
        source = path.read_text()
        tree = ast.parse(source, filename=str(path))
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(nodes) != 1:
            raise RuntimeError(f'expected one {name} definition in {path}')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        sources[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             definition=ast.get_source_segment(source, nodes[0]))
    return namespace['spectra'], sources


def db_difference(spectrum, stored):
    """Return every signed 20 log10 magnitude difference, refusing nonfinite bins."""
    values = 20 * np.log10(np.abs(spectrum)) - 20 * np.log10(np.abs(stored))
    if not np.isfinite(values).all():
        raise RuntimeError('nonfinite magnitude difference')
    return values


def grid_minimum(frequencies, spectrum):
    """Return the first minimum on the supplied grid without refinement."""
    index = int(np.argmin(np.abs(spectrum)))
    magnitude = float(abs(spectrum[index]))
    return dict(minimum_index=index, minimum_frequency_hz=float(frequencies[index]),
                minimum_magnitude=magnitude, minimum_depth_db=float(20 * np.log10(magnitude)))


def confirm_cut(times, target):
    """Require a sample within 1e-18 s; report neighbours on refusal."""
    times = np.asarray(times)
    nearest = int(np.argmin(abs(times - target)))
    if abs(times[nearest] - target) > 1e-18:
        left = times[times <= target]
        right = times[times >= target]
        raise RuntimeError(f'cut {target:.17g}: nearest below={left[-1] if len(left) else None}, '
                           f'above={right[0] if len(right) else None}')
    return dict(nearest_s=float(times[nearest]), difference_s=float(times[nearest] - target),
                kept_samples=int(np.count_nonzero(times <= target)))


def step_cut(times, step, dt):
    """Choose the last recorded voltage sample at or below step times solver dt."""
    eligible = np.asarray(times)[np.asarray(times) <= step * dt]
    if not len(eligible):
        raise RuntimeError(f'no sample at or below step {step}')
    return float(eligible[-1])


def count_cut(record, count):
    """Keep the first count samples independently in each staggered channel."""
    if count < 2 or any(len(record[key]) < count for key in ('u_time', 'i_time', 'voltage', 'current')):
        raise ValueError('count must retain at least two samples and fit both channels')
    return {key: np.asarray(record[key])[:count] for key in ('u_time', 'i_time', 'voltage', 'current')}


def main():
    """Write five cut summaries and all per-bin complex spectra and differences."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--record', type=Path, default=Path(_public_input('n2-cause-check-input-2')))
    parser.add_argument('--sample-count', type=int)
    args = parser.parse_args()
    stored_folder = Path(_public_input('n2-cause-check-stored-reference'))
    stored_meta = json.loads((stored_folder / 'tutorial_record.json').read_text())
    rerun_meta = json.loads((args.record / 'record.json').read_text())
    with np.load(args.record / 'port_record.npz') as data:
        record = {name: data[name] for name in ('u_time', 'i_time', 'voltage', 'current')}
    target = stored_meta['record_end_s']
    alignment = {'u_time': confirm_cut(record['u_time'], target)}
    print('stored-cut alignment', json.dumps(alignment), flush=True)
    stored_data = np.genfromtxt(stored_folder / 'comparator_spectrum.csv', delimiter=',', names=True)
    frequencies = np.linspace(1e9, 3e9, 401)
    np.testing.assert_array_equal(stored_data['f_hz'], frequencies)
    stored = stored_data['S_re'] + 1j * stored_data['S_im']
    spectra, sources = load_spectra()
    if args.sample_count is not None:
        rows, traces = [], []
        for count in (args.sample_count - 1, args.sample_count, args.sample_count + 1):
            kept = count_cut(record, count)
            spectrum = spectra(kept, frequencies)
            difference = db_difference(spectrum, stored)
            maximum = int(np.argmax(abs(difference)))
            row = dict(sample_count=count, voltage_samples=len(kept['voltage']),
                       current_samples=len(kept['current']),
                       last_voltage_time_s=float(kept['u_time'][-1]),
                       last_current_time_s=float(kept['i_time'][-1]),
                       max_abs_difference_db=float(max(abs(difference))),
                       max_difference_frequency_hz=float(frequencies[maximum]),
                       **grid_minimum(frequencies, spectrum))
            row['depth_difference_db'] = row['minimum_depth_db'] - (-26.880693)
            rows.append(row)
            traces.append(dict(sample_count=count, S_re=spectrum.real.tolist(), S_im=spectrum.imag.tolist(),
                               difference_db=difference.tolist()))
            print(json.dumps(row), flush=True)
        result = dict(record=str(args.record), stored=str(stored_folder),
                      cut_rule='first N samples independently in each channel; unchanged spectra routine',
                      depth_reference_db=-26.880693, frequency_hz=frequencies.tolist(),
                      stored_S_re=stored.real.tolist(), stored_S_im=stored.imag.tolist(),
                      sources=sources, summaries=rows, traces=traces, conclusion='')
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / 'cause_check_count.json').open('x') as stream:
            stream.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        print(f'wrote {args.out}/cause_check_count.json', flush=True)
        return
    dt = float(rerun_meta['solver']['dt_s'])
    cuts = [(f'step_{step}', step_cut(record['u_time'], step, dt)) for step in (9158, 9804, 10412)]
    cuts += [('stored_end', target), ('uncut_11096', None)]
    rows = []
    traces = []
    for label, cut in cuts:
        spectrum = spectra(record, frequencies, T=cut)
        difference = db_difference(spectrum, stored)
        maximum = int(np.argmax(abs(difference)))
        row = dict(cut=label, T_s=cut if cut is not None else float(record['u_time'][-1]),
                   voltage_samples=int(np.count_nonzero(record['u_time'] <= cut)) if cut is not None else len(record['u_time']),
                   current_samples=int(np.count_nonzero(record['i_time'] <= cut)) if cut is not None else len(record['i_time']),
                   max_abs_difference_db=float(max(abs(difference))),
                   max_difference_frequency_hz=float(frequencies[maximum]),
                   **grid_minimum(frequencies, spectrum))
        rows.append(row)
        traces.append(dict(cut=label, S_re=spectrum.real.tolist(), S_im=spectrum.imag.tolist(),
                           difference_db=difference.tolist()))
        print(json.dumps(row), flush=True)
    result = dict(record=str(args.record), stored=str(stored_folder), stored_cut_s=target,
                  solver_dt_s=dt, rerun_timesteps=rerun_meta['solver']['timesteps'], alignment=alignment,
                  cut_rule='independently keep u_time <= T and i_time <= T; original full-grid median dt',
                  frequency_hz=frequencies.tolist(), stored_S_re=stored.real.tolist(), stored_S_im=stored.imag.tolist(),
                  sources=sources, summaries=rows, traces=traces, conclusion='')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'cause_check.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    with (args.out / 'cause_check.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {args.out}/cause_check.json and cause_check.csv', flush=True)


if __name__ == '__main__':
    main()
