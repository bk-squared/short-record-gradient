"""Compare overlapping times with the earlier runs, retaining every discrepancy."""
import argparse
import csv
import json
import re
from pathlib import Path


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def compare(runs, folder):
    stored = {(r['record'], r['channels'], r['route'], int(r['steps'])): float(r['relative_error'])
              for r in read(runs / 'reduced/data/coupling/n11_cells.csv') if r['relative_error']}
    for row in read(folder / 'cells.csv'):
        for route in ('frozen', 'pencil'):
            if route == 'pencil' and row['channels'] != 'P':
                continue
            key = row['record'], row['channels'], route, int(row['steps'])
            if key[-1] in (13113, 15736, 20981, 26226, 27578, 55156):
                yield str(key), float(row[route + '_error']), stored[key]
    restored = {r['steps']: r for r in read(runs / 'restored_term.csv')}
    for row in read(folder / 'restored_term_dense.csv'):
        if row['steps'] in restored:
            yield 'both terms ' + row['steps'], float(row['error_both_terms']), float(restored[row['steps']]['error_both_terms'])
    for row in read(folder / 'settings_dense.csv'):
        if row['steps'] in ('27578', '55156'):
            stem = row['setting'] + '_rung_' + row['steps']
            ref = json.loads((runs / 'robustness' / (stem + '.json')).read_text())
            yield stem, float(row['sensitivity_error_tm110']), ref['epsilon_tm110']
    for n in (2177, 4353):
        row = json.loads((folder / 'patch/patch' / f'patch_g2_{n}.json').read_text())
        yield f'patch {n}', row['gradient_error'][2], row['stored_gradient_error'][2]


def noise_control(folder, settings):
    csv.field_size_limit(10 ** 9)
    new = {(r['channels'], r['snr'], r['seed'], r['steps']): r for i in range(4) for r in json.loads((folder / f'b_noise_{i}.json').read_text())}
    n, worst = 0, (0, None)
    for row in read(settings):
        m = re.fullmatch(r'noise_matched_(\d+)_seed(\d+)', row['arm'])
        key = (5, int(m[1]), int(m[2])) if m else {'default': (5, None, 0), 'channels_2': (2, None, 0)}.get(row['arm'])
        if key is None:
            continue
        for q in json.loads(row['pole_accuracy'])['rungs']:
            r = new.get((*key, q['steps']))
            if r is None or q.get('da') is None:
                raise ValueError((row['arm'], q['steps']))
            n += 1
            d = abs(r['decay_error'] - q['da'])
            worst = max(worst, (d, f"{row['arm']} {q['steps']} new {r['decay_error']:.4g} stored {q['da']:.4g}"))
    print('pairs', n, 'largest absolute difference in decay error', worst)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--folder', type=Path, default=Path('runs/extrapolation_dense'))
    parser.add_argument('--settings', type=Path, default=Path('data/extrapolation/settings.csv'))
    args = parser.parse_args()
    noise_control(args.folder, args.settings)
    rows = []
    for name, value, old in compare(args.runs, args.folder):
        ok = abs(value - old) <= max(1e-3 * old, 1e-5)
        rows.append(dict(case=name, error=value, stored=old, reproduced=ok))
        if not ok:
            print('Outside control tolerance', name, value, old)
    (args.folder / 'controls.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
