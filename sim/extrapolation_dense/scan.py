"""Re-evaluate the extrapolated sensitivity at additional simulation times."""
import argparse
import csv
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / 'extrapolation')]
from _paths import source_checkout

SCANS = ('cavity_q2607', 'cavity_q5025', 'cavity_fine', 'settings_dense', 'cells', 'cells_fine', 'patch')
DEPTHS = ('d0.5', 'd1.0', 'd1.5', 'd2.0', 'd2.5')
SETTINGS = ('pencil_0.2', 'pencil_0.25', 'pencil_0.4', 'pencil_0.5', 'sv_rel_0.0001',
            'sv_rel_1e-05', 'sv_rel_1e-07', 'sv_rel_1e-08', 'window_0.25', 'window_0.4', 'window_0.6')


def grid(a, b, count):
    return np.round(np.linspace(a, b, count)).astype(int).tolist()


def points(scan):
    control = [13113, 15736, 20981, 26226, 27578, 55156]
    late = grid(27578, 137889, 45)[1:]
    if scan == 'cavity_q2607':
        yield from ((1, 'default', n) for n in sorted(set([13113, 20981, 27578, 55156] + late)))
    elif scan == 'cavity_q5025':
        for arm in ('default', 'channels_2'):
            yield from ((2, arm, n) for n in sorted(set(control + late + grid(13113, 27578, 22)[1:-1])))
    elif scan == 'cavity_fine':
        fine = sorted(set(grid(27578, 40113, 49) + [28619]))
        for board in (2, 1):
            yield from ((board, 'default', n) for n in fine)
            if board == 2:
                yield from ((2, 'default', n) for n in grid(40113, 57663, 68)[1:])
    elif scan == 'settings_dense':
        for arm in SETTINGS:
            yield from ((2, arm, n) for n in sorted(set(grid(27578, 68900, 54) + [55156])))
        yield from ((2, 'sv_rel_1e-08', n) for n in grid(69680, 96500, 35))
    elif scan == 'cells':
        steps = sorted(set(control + grid(13113, 27578, 24) + grid(27578, 55156, 12)))
        yield from ((rec, c, n) for rec in DEPTHS for c in ('P', 'P+F') for n in steps)
    elif scan == 'cells_fine':
        times = [*np.arange(26.5, 36.01, .25), *np.arange(36.5, 52.51, .5)]
        yield from (('d0.5', 'P', n) for n in sorted({round(t * 1e-9 / 9.532874347654823e-13) for t in times}))
    elif scan == 'patch':
        yield from (('patch', 'g2', n) for n in grid(2177, 4353, 12)[:-1] + grid(4353, 17411, 45))


def cavity(runs, board):
    import n3_arms as n3
    plan, y, dy, f, tm = n3.read_input(runs / 'cavity' / f'board_{board}')
    dt = plan['dt']
    _, gr = n3.plain(y, dy, dt, f)
    y, dy = y[:137889].copy(), dy[:137889].copy()
    arms = {a['name']: a for a in n3.arms()}

    def measure(name, n):
        c = arms[name]['channels']
        row = n3.measure_rung(y[:n, :c], dy[:n, :c], dt, f, gr, tm, n, arms[name], plan, True, w2='record')
        if row.get('failure') or row.get('check_failure'):
            raise ValueError(row.get('failure') or row.get('check_failure'))
        keys = ('steps', 'T_ns', 'epsilon_tm110', 'epsilon_band', 'check_value', 'check_accepts', 'n_poles', 'rank')
        return dict(channels=c, **{k: row[k] for k in keys})
    return measure


def port(runs, name):
    import n11_study as ns
    import n11_routes as nr
    import jax
    jax.config.update('jax_enable_x64', True)
    n3, x36 = nr.historical()
    board2 = n3.read_input(runs / 'cavity/board_2')
    args = SimpleNamespace(root=runs, command='record')
    plan, y, dy, f, reference = ns.read_record(name, args, n3, board2)
    chosen = plan['identification']['selected']

    def measure(c, n):
        k = 2 if c == 'P' else 5
        yy, dd = np.asarray(y[:n, :k], np.float64), np.asarray(dy[:n, :k], np.float64)
        if c == 'P':
            row = ns.measure_cell(yy, dd, plan['dt'], f, reference, chosen['f_hz'], chosen['decay_per_s'], plan, n3, x36)
        else:
            tm = int(np.argmin(abs(f - chosen['f_hz'])))
            arm = dict(n3.DEFAULT, name='default', channels=5)
            frozen = nr.frozen_step(yy, dd, plan['dt'], f, reference, tm, arm, plan, n3, study=True)
            row = dict(steps=n, T_ns=n * plan['dt'] * 1e9, frozen_error=frozen['row'].get('epsilon_tm110'),
                       n_poles=frozen['row'].get('n_poles'))
        row.update(record=name, channels=c)
        if row['frozen_error'] is None or (c == 'P' and row.get('pencil_error') is None):
            raise ValueError(f'Incomplete fit at {name} {c} {n}')
        jax.clear_caches()
        gc.collect()
        return ns.clean(row)
    return measure


def patch(runs, out):
    script = SIM / 'patch_notch_rfx/g8_run.py'
    source, marker, _ = script.read_text().partition('\nstart=time.monotonic()')
    if not marker:
        raise ValueError('Cannot isolate g8_run.acquire')
    scope = dict(__file__=str(script))
    argv = sys.argv
    sys.argv = [str(script), '--kind', 'g2', '--main', str(source_checkout()), '--out', str(out / 'signals')]
    try:
        exec(compile(source, str(script), 'exec'), scope)
    finally:
        sys.argv = argv
    folder = runs / 'patch'
    ref = np.load(folder / 'reference.npz')
    freqs, Sr, gr = ref['freqs_hz'], ref['S'], ref['g']
    stored = {2177: 1, 4353: 2}

    def measure(arm, n):
        Sc, gc_, y, dt_, se, facts = scope['acquire'](f'c{n}', n, freqs, completion=True)
        row = dict(steps=n, T_ns=n * dt_ * 1e9, gradient_error=(abs(gc_ - gr) / abs(gr)).tolist(),
                   db_error=abs(20 * np.log10(abs(Sc) / abs(Sr))).tolist())
        if n in stored:
            old = np.load(folder / f'completed_{stored[n]}.npz')
            row['stored_gradient_error'] = (abs(old['g'] - gr) / abs(gr)).tolist()
        return row
    return measure


def reduced(scan, record, arm, row):
    base = dict(steps=row['steps'], T_ns=row['T_ns'])
    if scan == 'patch':
        fields = ('error_minus3', 'error_minus1', 'error_centre', 'error_plus1', 'error_plus3')
        return dict(**base, **dict(zip(fields, row['gradient_error'])), S11_error_db_centre=row['db_error'][2], failure='')
    if scan.startswith('cells'):
        values = dict(**base, pencil_error=row.get('pencil_error'), frozen_error=row['frozen_error'], n_poles=row['n_poles'])
        if scan == 'cells_fine':
            return dict(**values, same_pole_count=str(row['perturbed']['1e_6']['same_count']).lower())
        return dict(record=record, channels=arm, **values)
    accepted = str(row['check_accepts']).lower()
    if scan == 'settings_dense':
        return dict(setting=arm, **base, sensitivity_error_tm110=row['epsilon_tm110'],
                    two_window_check_accepts=accepted, poles=row['n_poles'], rank=row['rank'])
    extra = {}
    if scan == 'cavity_fine':
        extra['cavity_QL'] = {1: 2607, 2: 5025}[record]
    if scan == 'cavity_q5025':
        extra['channels'] = row['channels']
    return dict(**extra, **base, error_tm110=row['epsilon_tm110'], error_band=row['epsilon_band'],
                two_window_check=row['check_value'], check_accepts=accepted, n_poles=row['n_poles'], failure='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', choices=SCANS)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path, default=Path('runs/extrapolation_dense'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--collect', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard < args.count:
        parser.error('require 0 <= shard < count')
    scan = args.scan
    previous, measure = None, None
    rows = []
    for i, (record, arm, n) in enumerate(points(scan)):
        path = args.out / scan / str(record) / f'{record}_{arm}_{n}.json'
        if args.collect:
            rows.append(reduced(scan, record, arm, json.loads(path.read_text())))
            continue
        if i % args.count != args.shard or path.exists():
            continue
        if record != previous:
            measure = None
            if scan == 'patch':
                measure = patch(args.runs, args.out)
            elif scan.startswith('cells'):
                measure = port(args.runs, record)
            else:
                measure = cavity(args.runs, record)
            previous = record
        row = measure(arm, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(row, allow_nan=False, default=lambda v: v.item()))
        temp.replace(path)
        print(scan, record, arm, n, row['T_ns'], flush=True)
    if args.collect:
        destination = args.out / (scan + '.csv')
        temporary = destination.with_suffix('.tmp')
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination)
    elif args.count == 1:
        (args.out / scan / 'complete').write_text(scan + '\n')


if __name__ == '__main__':
    main()
