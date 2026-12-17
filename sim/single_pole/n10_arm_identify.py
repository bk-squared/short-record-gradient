"""Measure the pinned arm-window identifications in separate rfx processes."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n10-arm-identify-input-1', 'n10-arm-identify-input-2'])
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from n10_records import digest, write_json

PAIR_DIR = Path(_public_input('n10-arm-identify-input-1'))
PRELIM = Path(_public_input('n10-arm-identify-input-2'))
EXPECTED_N = {'A': 583166, 'B': 1936109}


def window_bounds(n):
    """Return [ceil(n/2), n) on the time-zero sample clock."""
    if n < 2:
        raise ValueError('at least two samples required')
    return (n + 1) // 2, n


def quantities(a, b):
    """Form q1-q3 with the same pairing and thresholds as window_quantities."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from n10_compare import checked, complex_array
    ma, mb = a['model'], b['model']
    ta, tb = a['tm110'], b['tm110']
    sa, sb = complex_array(ma['s']), complex_array(mb['s'])
    rows, columns = linear_sum_assignment(abs(sa[:, None] - sb[None, :]))
    rank = checked(ma['rank'], mb['rank'], abs(mb['rank'] - ma['rank']), 0)
    counts = [int(sum((s.imag > 0) & (s.imag < 2*np.pi*12e9))) for s in (sa, sb)]
    count = checked(*counts, abs(counts[1] - counts[0]), 0)
    return dict(q1=dict(rank=rank, kept_in_band=count,
        paired_poles=[dict(A_index=int(i), B_index=int(j), distance_per_s=float(abs(sa[i]-sb[j])))
                      for i, j in zip(rows, columns)],
        selected_indices=[ta['index'], tb['index']],
        selection='same preliminary seed through comparator.track_poles; q2/q3 judge f/alpha',
        passed=rank['passed'] and count['passed']),
        q2=checked(ta['f_hz'], tb['f_hz'], abs(tb['f_hz']-ta['f_hz']), 1e-3*ta['f_hz']/(2*ta['Q'])),
        q3=checked(ta['alpha_per_s'], tb['alpha_per_s'], abs(tb['alpha_per_s']/ta['alpha_per_s']-1), 1e-4))


def comparisons(rows):
    """Include each comparison only once its input identifications exist."""
    result = {}
    for arm in 'AB':
        available = {(r['record_kind'], r['route']): r for r in rows
                     if r['arm'] == arm and 'tm110' in r}
        entry = dict(n=EXPECTED_N[arm], B_against_A={}, gradient_against_plain={})
        for kind in ('gradient', 'plain'):
            if all((kind, route) in available for route in 'AB'):
                entry['B_against_A'][kind] = quantities(available[kind, 'A'], available[kind, 'B'])
        for route in 'AB':
            if all((kind, route) in available for kind in ('gradient', 'plain')):
                g, p = (available[kind, route]['tm110']['alpha_per_s'] for kind in ('gradient', 'plain'))
                entry['gradient_against_plain'][route] = dict(alpha_gradient_per_s=g,
                    alpha_plain_per_s=p, relative_difference=abs(g/p-1), tolerance=1e-5)
        result[arm] = entry
    return result


def child(args):
    """Convert raw probes and call exactly one pinned route on one window."""
    import numpy as np
    import rfx
    import rfx.ringdown as rd
    from comparator import track_poles
    from n10_identify import PINNED, CURRENT, FREQ_MAX, require_partial, partial_only
    from n10_prelim import port_signals
    from n10_scene import build
    started = time.monotonic()
    import subprocess
    checkout = Path(rfx.__file__).resolve().parent.parent
    commit = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    if not commit.startswith(PINNED if args.route == 'A' else CURRENT):
        raise ValueError(f'wrong rfx tree: {commit}')
    record = args.pairs / f'records_{args.arm}_1024.npz'
    receipt = json.loads((args.pairs / f'{args.arm}_1024.json').read_text())
    with np.load(record, allow_pickle=False) as saved:
        n, dt, block = int(saved['n']), float(saved['dt']), int(saved['block'])
        raw = saved[f'{args.kind}_record']
    if (n != EXPECTED_N[args.arm] or n != receipt['steps'] or block != 1024
            or dt != receipt['dt_s'] or dt != 4.766437173827411e-13
            or raw.dtype != np.float32 or raw.ndim != 2 or len(raw) != n or not np.isfinite(raw).all()):
        raise ValueError('saved pair differs from the acquisition parameters')
    scene = build('0p25')
    if dt != scene[1]['dt_s']:
        raise ValueError('saved and built clocks differ')
    y = port_signals(raw, scene)
    if y.shape != (n, 4):
        raise ValueError('four port channels required')
    del raw, scene
    low, high = window_bounds(n)
    seed = json.loads(args.prelim.read_text())['windows']['primary']
    if args.route == 'B':
        _, nd = rd._identification_plan(high-low, dt, FREQ_MAX, 4)
        require_partial((nd, 4), high-low)
        with partial_only():
            model = rd._identify(y, dt, low, high, freq_max=FREQ_MAX, svd='partial')
    else:
        model = rd.identify(y, dt, low, high, freq_max=FREQ_MAX)
    indices, tracking = track_poles(np.array([-seed['alpha_per_s'] + 2j*np.pi*seed['f_hz']]), model.s)
    index = int(indices[0])
    pole = complex(model.s[index])
    frequency, alpha = pole.imag/(2*np.pi), -pole.real
    if not 5e9 < frequency < 7.5e9 or alpha <= 0:
        raise RuntimeError('no passive TM110 near anchor')
    write_json(args.result, dict(arm=args.arm, record_kind=args.kind, route=args.route,
        n=n, dt_s=dt, block=block, record=str(record), record_sha256=digest(record),
        acquisition_receipt_sha256=digest(args.pairs/f'{args.arm}_1024.json'),
        theta=receipt['theta'], bins_hz=receipt['bins_hz'], tau_s=receipt['tau_s'],
        seed=dict(alpha_per_s=seed['alpha_per_s'], f_hz=seed['f_hz']),
        prelim=str(args.prelim), prelim_sha256=digest(args.prelim), rfx_commit=commit,
        source_tree=str(checkout), window_steps=[low, high], realized_bounds_s=[low*dt, high*dt],
        tm110=dict(index=index, f_hz=frequency, alpha_per_s=alpha, Q=np.pi*frequency/alpha, tracking=tracking),
        model=dict(rank=model.rank, s=model.s, kept_in_band=int(sum((model.s.imag > 0) & (model.s.imag < 2*np.pi*FREQ_MAX)))),
        wall_s=time.monotonic()-started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def run(args):
    """Wait for each isolated child and persist its numbers before the next call."""
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(measurements=[], comparisons={})
    destination = args.out/'arm_identify.json'
    write_json(destination, report)
    for arm in args.arms:
        for kind in args.kinds:
            for route in args.routes:
                result = args.out/f'{arm}_{kind}_{route}.json'
                tree = args.old_tree if route == 'A' else args.new_tree
                inherited = os.environ.get('PYTHONPATH', '').split(os.pathsep)
                paths = [str(tree)] + [p for p in inherited if p and p not in (str(args.old_tree), str(args.new_tree))]
                env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), JAX_PLATFORMS='cpu')
                command = [sys.executable, '-u', str(Path(__file__).resolve()), '--arm', arm,
                    '--kind', kind, '--route', route, '--pairs', str(args.pairs), '--prelim', str(args.prelim),
                    '--result', str(result), '--out', str(args.out)]
                start = time.monotonic()
                with (args.out/f'{arm}_{kind}_{route}.log').open('w') as log:
                    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        _, status, usage = os.wait4(process.pid, 0)
                        process.returncode = os.waitstatus_to_exitcode(status)
                    finally:
                        if process.returncode is None:
                            process.terminate()
                            process.wait()
                row = json.loads(result.read_text()) if result.exists() else dict(arm=arm, record_kind=kind, route=route)
                row.update(exit_code=process.returncode, process_wall_s=time.monotonic()-start,
                    process_peak_rss_bytes=usage.ru_maxrss*1024, cpu_h=(usage.ru_utime+usage.ru_stime)/3600)
                report['measurements'].append(row)
                report['comparisons'] = comparisons(report['measurements'])
                write_json(destination, report)
                print(json.dumps(row), flush=True)
                if process.returncode:
                    raise RuntimeError(f'identification exited {process.returncode}: {arm} {kind} {route}; see child log')


def main():
    """Select the coordinator or one fresh interpreter for a single window."""
    p = argparse.ArgumentParser()
    p.add_argument('--pairs', type=Path, default=PAIR_DIR)
    p.add_argument('--prelim', type=Path, default=PRELIM)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--old-tree', type=Path)
    p.add_argument('--new-tree', type=Path)
    p.add_argument('--arms', nargs='+', choices=('A', 'B'), default=list('AB'))
    p.add_argument('--kinds', nargs='+', choices=('gradient', 'plain'), default=['gradient', 'plain'])
    p.add_argument('--routes', nargs='+', choices=('A', 'B'), default=list('AB'))
    p.add_argument('--arm', choices=('A', 'B'))
    p.add_argument('--kind', choices=('gradient', 'plain'))
    p.add_argument('--route', choices=('A', 'B'))
    p.add_argument('--result', type=Path)
    args = p.parse_args()
    child(args) if args.arm else run(args)


if __name__ == '__main__':
    main()
