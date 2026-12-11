"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from n5_arm import ROUND28, atomic_json, mean_end


def evaluate(params, out, record_tau=16.):
    """Keep the round-28 scene, native objective and three-probe pole identification."""
    import jax
    jax.config.update('jax_enable_x64', False)
    from r28_tp2_common import write
    from r28_tp2_scene import build
    from r28_tp2_solve import Solves
    from r28_tp2_measure import poles
    assert jax.__version__ == '0.10.2' and jax.default_backend() == 'gpu'
    frozen = json.loads((ROUND28 / 'frozen_r27.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    scene = build()
    dt = scene[1]['dt_s']
    assert dt == frozen['dt_s']
    write(out / 'scene.json', scene[1])
    n = math.ceil(record_tau * frozen['tau_q_s'] / dt)
    result = Solves(scene, frozen['bins_float32_hz'], out).run(params, n, gradient=False)
    p, identification, md = poles(result['raw'], dt)
    row = dict(s=float(params[0]), u=float(params[1]), record_tau=record_tau, steps=n, T_s=n*dt,
               **md, centre_halfwidths=(md['centre_hz']-frozen['fc_hz'])/frozen['HWHM_q_hz'],
               split_frozen_alpha=md['delta_per_s']/frozen['alpha_q_per_s'],
               J=result['J'], solve_s=result['solve_s'], identification=identification,
               memory=jax.devices()[0].memory_stats())
    np.savez(out / 'record.npz', raw=result['raw'], params=np.asarray(params, np.float32), dt=dt,
             S21=result['S21'], terms=result['terms'], bins_hz=frozen['bins_float32_hz'])
    write(out / 'evaluation.json', row)
    return row


def comparator(out):
    """Simulation input or post-processing routine."""
    values = {}
    for arm in ['A1', 'B']:
        rows = list(csv.DictReader((ROUND28 / f'iterations_{arm}.csv').open()))
        params = mean_end(rows)
        values[arm] = evaluate(np.asarray(params, np.float32), out / arm)
        values[arm]['mean_params_float64'] = params.tolist()
        values[arm]['mean_iterations'] = [int(r['iteration']) for r in rows[-10:]]
    shift = values['A1']['delta_over_alpha'] - values['B']['delta_over_alpha']
    check = dict(arms=values, shift=shift, shift_minus_1p238=shift-1.238,
                 centres_pass=all(abs(v['centre_halfwidths'])<=.008 for v in values.values()),
                 shift_pass=abs(shift-1.238)<=.02)
    check['passed'] = check['centres_pass'] and check['shift_pass']
    from r28_tp2_common import clean
    atomic_json(out / 'comparator.json', clean(check))
    print('N5_COMPARATOR', json.dumps({k:v for k,v in check.items() if k!='arms'}), flush=True)
    if not check['passed']:
        raise SystemExit('comparator failed; submit no arms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--comparator', action='store_true')
    parser.add_argument('--s', type=float)
    parser.add_argument('--u', type=float)
    parser.add_argument('--record-tau', type=float, default=16.)
    args = parser.parse_args()
    if args.comparator:
        comparator(args.out)
    else:
        if args.s is None or args.u is None:
            parser.error('--s and --u are required for a single design')
        evaluate(np.array([args.s,args.u], np.float32), args.out, args.record_tau)
