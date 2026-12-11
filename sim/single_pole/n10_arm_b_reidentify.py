"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from n10_arm import atomic_json
import n10_arm_pd as pd

ITERATIONS = tuple(range(10, 80, 10))


def run_child(command, env, log):
    """Wait for one isolated child and clean it up on interruption."""
    with log.open('w') as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            return process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def identify_records(arm, out, prelim, old_tree, new_tree, iterations=ITERATIONS):
    """Resume parseable results and publish a durable boundary after every record."""
    out.mkdir(parents=True, exist_ok=True)
    excluded = (str(old_tree), str(new_tree))
    paths = [str(new_tree)] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                              if p and p not in excluded]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), JAX_PLATFORMS='cpu')
    rows = []
    for k in iterations:
        result = out / f'identify_B_{k:03d}.json'
        log = result.with_suffix('.log')
        try:
            identified = json.loads(result.read_text())
            status = 0
        except (OSError, ValueError):
            command = [sys.executable, '-u', str(Path(__file__).with_name('n10_arm.py')),
                       '--identify-record', str(arm / f'gradient_B_{k:03d}.npz'),
                       '--identify-result', str(result), '--prelim', str(prelim), '--alpha-route', 'B']
            status = run_child(command, env, log)
            if status == 0:
                try:
                    identified = json.loads(result.read_text())
                except (OSError, ValueError) as exc:
                    identified = None
                    error = str(exc)
        if status != 0:
            lines = log.read_text().splitlines()
            error = next((line for line in reversed(lines) if line.strip()), f'child exit {status}')
            identified = None
        rows.append(dict(iteration=k, status='identified', **identified) if identified is not None else
                    dict(iteration=k, status='not identified', identification_error=error))
        atomic_json(out / 'summary.json', dict(rows=rows))
        t = int(time.time())
        if 'CHECKPOINT_MARK' in os.environ:
            mark = Path(os.environ['CHECKPOINT_MARK'])
            mark.parent.mkdir(parents=True, exist_ok=True)
            temporary = mark.with_suffix('.tmp')
            temporary.write_text(str(t))
            os.replace(temporary, mark)
    return rows


def form_reidentified(readout, state, clocks, identified):
    """Simulation input or post-processing routine."""
    state = deepcopy(state)
    replacements = {row['iteration']: row for row in identified}
    for row in state['rows']:
        if row['iteration'] in ITERATIONS:
            replacement = replacements.get(row['iteration'], {})
            row['alpha_win'] = replacement.get('alpha_win') if replacement.get('status') == 'identified' else None
    return pd.form_table(readout, state, clocks)


def main():
    """Load the readout's saved clocks exactly as P-d does and write its forms."""
    parser = argparse.ArgumentParser()
    for name in ('arm', 'out', 'prelim', 'old-tree', 'new-tree', 'readout'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--iterations', type=int, nargs='+', choices=ITERATIONS, default=ITERATIONS)
    args = parser.parse_args()
    rows = identify_records(args.arm, args.out, args.prelim, args.old_tree, args.new_tree, args.iterations)
    readout = json.loads(args.readout.read_text())
    state = json.loads((args.arm / 'state.json').read_text())
    clocks = {}
    for row in readout['rows']:
        detail = json.loads((args.readout.parent / row['label'] / 'readout.json').read_text())
        if not Path(detail['record']).is_file():
            continue
        with np.load(detail['record'], allow_pickle=False) as saved:
            clocks[row['label']] = (float(saved['dt']), float(saved['source_peak_s']))
    result = form_reidentified(readout, state, clocks, rows)
    atomic_json(args.out / 'pd_reidentified.json', result)
    flat = []
    for row in result['rows']:
        item = {key: value for key, value in row.items() if key not in ('path', 'window')}
        for name in ('path', 'window'):
            for key in ('delta', 'absolute', 'relative', 'first_order', 'first_order_relative', 'first_order_label', 'r'):
                item[f'{name}_{key}'] = row[name][key] if row[name] != pd.NOT_FORMED else pd.NOT_FORMED
        flat.append(item)
    with (args.out / 'pd_reidentified.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print('complete', json.dumps(result['complete']), flush=True)
    for name, condition in result['conditions'].items():
        print(name, json.dumps(dict(condition, complete=result['complete']), allow_nan=False), flush=True)
    print('not formed', json.dumps(dict(result['not_formed'], complete=result['complete'])), flush=True)


if __name__ == '__main__':
    main()
