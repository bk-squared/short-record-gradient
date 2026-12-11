"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n5-ends-input-1', 'n5-ends-input-2'])
import argparse
from contextlib import redirect_stdout
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from n5_arm import ROUND28, atomic_json, mean_end
from n5_eval import evaluate

ARMS = tuple((f'{kind}_{start}', record, factor)
             for kind, record in [('a1', 'A1'), ('b', 'B')]
             for start, factor in [('over', .4), ('under', .4), ('half', .2), ('double', .8)])


def last_ten(rows):
    """Require ten logged designs and return exactly the final ten, terminal included."""
    if len(rows) < 10:
        raise ValueError('ten designs are required')
    return rows[-10:]


def drifts(rows):
    """Return ten times each least-squares slope against the logged iteration."""
    tail = last_ten(rows)
    x = np.array([float(r['iteration']) for r in tail], dtype=np.float64)
    y = np.array([[2 * float(r['centre_minus_fc_linewidths']),
                   float(r['delta_over_alpha'])] for r in tail], dtype=np.float64)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(np.diff(x) <= 0):
        raise ValueError('finite values and increasing iterations are required')
    x -= x.mean()
    return 10 * (x @ (y - y.mean(axis=0))) / (x @ x)


def gradient_norms(start, end):
    """Return Euclidean start and end norms and their ratio; refuse an undefined ratio."""
    vectors = np.asarray([start, end], dtype=np.float64)
    if vectors.shape != (2, 2) or not np.all(np.isfinite(vectors)):
        raise ValueError('two finite two-parameter gradients are required')
    initial, final = (math.hypot(*v) for v in vectors)
    if initial == 0:
        raise ValueError('zero start gradient makes the ratio undefined')
    return initial, final, final / initial


def tolerances(record, factor):
    """Simulation input or post-processing routine."""
    if record not in ('A1', 'B') or factor not in (.2, .4, .8):
        raise ValueError('unknown arm kind or step-limit factor')
    scale = max(1., factor / .4)
    return .05 * scale, (.05 if record == 'A1' else .02) * scale


def converged(centre_drift, split_drift, ratio, centre_tolerance, split_tolerance):
    """Simulation input or post-processing routine."""
    return bool(abs(centre_drift) < centre_tolerance / 2 and
                abs(split_drift) < split_tolerance / 2 and ratio < 1e-2)


def end_gradient(params, record, logged_steps, out):
    """Call the arm's Solves.run(params, n) reverse objective at its frozen record length."""
    import jax
    jax.config.update('jax_enable_x64', False)
    from r28_tp2_scene import build
    from r28_tp2_solve import Solves
    assert jax.__version__ == '0.10.2' and jax.default_backend() == 'gpu'
    frozen = json.loads((ROUND28 / 'frozen_r27.json').read_text())
    scene = build()
    dt = scene[1]['dt_s']
    assert dt == frozen['dt_s']
    n = math.ceil(frozen['tau_q_s'] / dt) if record == 'A1' else frozen['steps']['B']
    if logged_steps != n:
        raise ValueError('logged record differs from the arm frozen record')
    out.mkdir()
    result = Solves(scene, frozen['bins_float32_hz'], out).run(params, n)
    atomic_json(out / 'gradient.json', dict(J_T=result['J'], gradient=result['g'].tolist(),
                params_float32=params.tolist(), steps=n, T_s=n * dt, solve_s=result['solve_s']))
    np.savez(out / 'record.npz', raw=result['raw'], params=params, dt=dt,
             S21=result['S21'], terms=result['terms'], gradient=result['g'],
             bins_hz=frozen['bins_float32_hz'])
    return result['g']


def summarize_arm(arm, record, factor, rows, out, last_iteration=80):
    """Use one CSV and one mean end for both the long evaluation and convergence inputs."""
    if last_iteration not in (80, 120):
        raise ValueError('last iteration must be 80 or 120')
    if [int(r['iteration']) for r in rows] != list(range(last_iteration + 1)):
        raise ValueError(f'finished arm must contain iterations 0 through {last_iteration}')
    tail = last_ten(rows)
    params = np.asarray(mean_end(tail), dtype=np.float64)
    params32 = params.astype(np.float32)
    if not np.all(np.isfinite(params)):
        raise ValueError('nonfinite mean design')
    steps = {int(r['steps']) for r in rows}
    if len(steps) != 1:
        raise ValueError('arm record length changed')
    out.mkdir()
    with (out / 'evaluation.log').open('w') as log, redirect_stdout(log):
        evaluation = evaluate(params32, out, record_tau=16.)
        gradient = end_gradient(params32, record, steps.pop(), out / 'gradient')
    centre_drift, split_drift = map(float, drifts(rows))
    start = next(r for r in rows if int(r['iteration']) == 0)
    initial, final, ratio = gradient_norms([float(start['dJ_ds']), float(start['dJ_du'])], gradient)
    centre_tolerance, split_tolerance = tolerances(record, factor)
    return dict(arm=arm, f=factor, s=float(params[0]), u=float(params[1]),
                s_float32=float(params32[0]), u_float32=float(params32[1]),
                centre_halfwidths=float(evaluation['centre_halfwidths']),
                delta_over_alpha=float(evaluation['delta_over_alpha']),
                centre_drift_halfwidths=centre_drift, split_drift_over_alpha=split_drift,
                gradient_norm_start=initial, gradient_norm_end=final, gradient_norm_ratio=ratio,
                centre_tolerance_halfwidths=centre_tolerance, split_tolerance_over_alpha=split_tolerance,
                converged=converged(centre_drift, split_drift, ratio, centre_tolerance, split_tolerance))


def run(arms, out, last_iteration=80, arm_list=None):
    """Refuse an existing destination and write selected rows, with only completion lines on stdout."""
    selected = ARMS if arm_list is None else tuple(
        (name, record, factor) for name, record, factor in ARMS if name in arm_list)
    if not selected or (arm_list is not None and (len(set(arm_list)) != len(arm_list) or
                         set(arm_list) != {a for a, _, _ in selected})):
        raise ValueError('arm list must contain unique known arm names')
    if last_iteration not in (80, 120):
        raise ValueError('last iteration must be 80 or 120')
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for arm, record, factor in selected:
        folder = arms / arm
        if last_iteration == 120 and not folder.exists():
            matches = [p for p in arms.glob(arm + '-*') if p.is_dir()]
            if len(matches) != 1:
                raise ValueError(f'exactly one continued folder required for {arm}')
            folder = matches[0]
        with (folder / f'arm_{record}.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        results.append(summarize_arm(arm, record, factor, rows, out / arm, last_iteration))
        print(f'N5_END_COMPLETE {arm}', flush=True)
    atomic_json(out / 'ends.json', results)
    with (out / 'ends.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', type=Path, default=Path(_public_input('n5-ends-input-1')))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--last-iteration', type=int, choices=[80, 120], default=80)
    parser.add_argument('--arm-list', nargs='+', choices=[a for a, _, _ in ARMS])
    args = parser.parse_args()
    destination = args.out or Path(_public_input('n5-ends-input-2')) / ('ends-' + os.environ['JOB_ID'])
    run(args.arms, destination, args.last_iteration, args.arm_list)
