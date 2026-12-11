"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
from pathlib import Path

import numpy as np

NOT_FORMED = 'not formed'


def epsilon_g(a, duration):
    """Evaluate (1 + aT) exp(-aT) in host float64."""
    z = np.float64(a) * np.float64(duration)
    return float((np.float64(1) + z) * np.exp(-z))


def difference(test, reference, duration):
    """Simulation input or post-processing routine."""
    test, reference, duration = map(np.float64, (test, reference, duration))
    baseline = epsilon_g(reference, duration)
    delta = epsilon_g(test, duration) - baseline
    z = reference * duration
    first_order = float(z**2 / (1 + z) * ((test - reference) / reference))
    return dict(delta=delta, absolute=abs(delta), relative=delta / baseline,
                first_order=first_order, first_order_relative=-first_order,
                first_order_label='first order', r=float(abs((test - reference) / reference)))


def form_table(readout, state, clocks):
    """Use the final state entry at each iteration and checkpoint zero as reference."""
    iterations = {row['iteration']: row for row in state['rows']}
    rows = readout['rows']
    zero = next((row for row in rows if row['iteration'] == 0), None)
    if zero is None:
        raise ValueError('missing checkpoint 0')
    reference = zero['alpha_per_s'] if zero['status'] == 'identified' else None
    table = []
    for row in rows:
        k = row['iteration']
        end = k == 'end'
        saved = iterations[79 if end else k]
        expected_theta = state['theta'] if end else saved['theta']
        if row['theta'] != expected_theta:
            raise ValueError(f"checkpoint {k} theta differs from state")
        dt = peak = duration = NOT_FORMED
        if row['label'] in clocks:
            dt, peak = map(np.float64, clocks[row['label']])
            duration = float(np.float64(saved['n']) * dt - peak)
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError('positive finite realized T required')
        identified = row['status'] == 'identified'
        alpha = row['alpha_per_s'] if identified else None
        window = saved['alpha_win'] if not end else None
        if alpha is not None and (not np.isfinite(alpha) or alpha <= 0):
            raise ValueError('positive finite identified alpha required')
        if window is not None and (not np.isfinite(window) or window <= 0):
            window = None
        path = difference(alpha, reference, duration) if alpha is not None and reference is not None and duration != NOT_FORMED else NOT_FORMED
        win = difference(window, alpha, duration) if window is not None and alpha is not None and duration != NOT_FORMED else NOT_FORMED
        table.append(dict(label='end' if end else row['label'], iteration=k, status=row['status'],
            alpha_16tau=alpha if identified else NOT_FORMED, x_16tau=row['x'] if identified else NOT_FORMED,
            alpha_win=window if window is not None else NOT_FORMED,
            alpha_used=saved['alpha_used'], n=saved['n'], fallback=saved['fallback'],
            alpha_used_label='iteration 79' if end else f'iteration {k}',
            fallback_label='iteration 79' if end else f'iteration {k}',
            dt_s=float(dt) if dt != NOT_FORMED else NOT_FORMED,
            source_peak_s=float(peak) if peak != NOT_FORMED else NOT_FORMED, T_s=duration, path=path, window=win))
    path_values = [row['path']['r'] for row in table if row['path'] != NOT_FORMED]
    win_values = [row['window']['r'] for row in table if row['window'] != NOT_FORMED]
    max_path = max(path_values) if path_values else NOT_FORMED
    max_win = max(win_values) if win_values else NOT_FORMED
    present = {row['iteration'] for row in rows}
    missing = [k for k in (*range(0, 80, 10), 'end') if k not in present]
    return dict(complete=readout['complete'], rows=table, conditions=dict(
        C1=dict(expression='max_k r_win(k) <= 0.10', max_r_win=max_win,
                holds=max_win <= .10 if win_values else NOT_FORMED),
        C2=dict(expression='max_k r_win(k) < max_k r_path(k)', max_r_win=max_win, max_r_path=max_path,
                holds=max_win < max_path if win_values and path_values else NOT_FORMED)),
        not_formed=dict(missing_checkpoints=missing, path=[row['iteration'] for row in table if row['path'] == NOT_FORMED],
                        window=[row['iteration'] for row in table if row['window'] == NOT_FORMED]))


def main():
    """Read saved clocks only, then write the JSON and flattened CSV table."""
    parser = argparse.ArgumentParser()
    for name in ('readout', 'state', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    readout = json.loads(args.readout.read_text())
    state = json.loads(args.state.read_text())
    clocks = {}
    for row in readout['rows']:
        detail = json.loads((args.readout.parent / row['label'] / 'readout.json').read_text())
        if not Path(detail['record']).is_file():
            continue
        with np.load(detail['record'], allow_pickle=False) as saved:
            clocks[row['label']] = (float(saved['dt']), float(saved['source_peak_s']))
    result = form_table(readout, state, clocks)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'pd.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    flat = []
    for row in result['rows']:
        item = {key: value for key, value in row.items() if key not in ('path', 'window')}
        for name in ('path', 'window'):
            for key in ('delta', 'absolute', 'relative', 'first_order', 'first_order_relative', 'first_order_label', 'r'):
                item[f'{name}_{key}'] = row[name][key] if row[name] != NOT_FORMED else NOT_FORMED
        flat.append(item)
    with (args.out / 'pd.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print('complete', json.dumps(result['complete']), flush=True)
    for name, condition in result['conditions'].items():
        print(name, json.dumps(dict(condition, complete=result['complete']), allow_nan=False), flush=True)
    print('not formed', json.dumps(dict(result['not_formed'], complete=result['complete'])), flush=True)


if __name__ == '__main__':
    main()
