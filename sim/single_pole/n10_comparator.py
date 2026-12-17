"""N-10 comparator first; frozen scan clocks and frozen final frequencies."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
import math
from pathlib import Path

from n10_scene import START_HZ, ROUND23_HWHM_HZ, build, environment, pulse_times, realized


def acquire(scene, out, label, theta, duration, bins, prelim, *, forward_only=False,
            duration_s=None, on_forward=None, on_stopped=None):
    """Simulation input or post-processing routine."""
    from n10_prelim import forward, identify_windows, port_signals, environment_sha
    from n10_records import save_record
    from r23_dl1_common import identify_mode, write
    if duration_s is not None:
        if not forward_only:
            raise ValueError('--duration-s requires --forward-only')
        duration = duration_s
    result = forward(scene, theta, duration, bins)
    receipt = save_record(out / f'{label}.npz', result, theta, scene[1]['dt_s'],
                          source_peak_s=pulse_times()[0], source_end_s=pulse_times()[1],
                          channels=port_signals(result['raw'], scene), bins_hz=bins,
                          rfx_commit=environment_sha())
    if forward_only:
        pilot = identify_mode(result['raw'][:, -3:], scene[1]['dt_s'], prelim['f_hz'])
        write(out / f'{label}.pilot.json', pilot)
        if on_forward is not None:
            on_forward(dict(label=label, record=str(out / f'{label}.npz'),
                            sha256=receipt['sha256'], steps=result['steps'],
                            theta=theta, receipt=receipt, pilot=pilot))
        return result['raw'], None
    windows = identify_windows(result['raw'], scene, prelim['alpha_per_s'], prelim['f_hz'])
    write(out / f'{label}.json', dict(windows=windows, steps=result['steps'],
          solve_s=result['solve_s'], device_memory=result['device_memory']))
    if not windows['passed']:
        reason = f'{label}: pole window check failed'
        if on_stopped is not None:
            on_stopped(reason)
        raise RuntimeError(reason)
    return result['raw'], windows['primary']


def start_rule(f_hz, q, expected_f, expected_q, half_width, rounding_hz=0.):
    """Comparator (a): 0.5 percent Q and 0.01 mesh HWHM or coarser rounding."""
    frequency_bar = max(.01 * half_width, rounding_hz)
    q_error = abs(q / expected_q - 1)
    delta = f_hz - expected_f
    return dict(f_hz=f_hz, Q=q, expected_f_hz=expected_f, expected_Q=expected_q,
                Q_relative=q_error, frequency_difference_hz=delta,
                frequency_difference_halfwidths=delta / half_width,
                frequency_bar_hz=frequency_bar, rounding_hz=rounding_hz,
                rounding_governs=rounding_hz > .01 * half_width,
                passed=bool(all(map(math.isfinite, [q_error, delta]))
                            and q_error <= .005 and abs(delta) <= frequency_bar))


def objective_rule(actual_2tau, actual_full, frozen_2tau, frozen_full):
    """Comparator (b): both host objectives within 1e-3 relative of frozen."""
    if min(frozen_2tau, frozen_full) <= 0:
        raise ValueError('relative comparator requires positive frozen objectives')
    errors = [abs(actual_2tau / frozen_2tau - 1), abs(actual_full / frozen_full - 1)]
    return dict(actual_2tau=actual_2tau, actual_full=actual_full,
                frozen_2tau=frozen_2tau, frozen_full=frozen_full, relative_errors=errors,
                passed=bool(all(math.isfinite(e) and e <= 1e-3 for e in errors)))


def arm_rule(f_hz, submitted_hz, target_hz, half_width):
    """Comparator (c): frozen f_hz positions; both offsets use mesh HWHM."""
    delta = f_hz - submitted_hz
    return dict(f_hz=f_hz, submitted_f_hz=submitted_hz, target_hz=target_hz,
                half_width_hz=half_width, round23_HWHM_start_hz=ROUND23_HWHM_HZ,
                identified_offset_halfwidths=(f_hz - target_hz) / half_width,
                submitted_offset_halfwidths=(submitted_hz - target_hz) / half_width,
                difference_hz=delta, difference_halfwidths=delta / half_width,
                tolerance_hz=.01 * half_width,
                passed=bool(math.isfinite(delta) and abs(delta) <= .01 * half_width))


def main():
    """Stop on any comparator miss; do not launch or read stage 1."""
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--prelim', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--forward-only', action='store_true')
    p.add_argument('--duration-s', type=float)
    a = p.parse_args()
    import numpy as np
    from r23_dl1 import s21_record, power_objective
    from r23_dl1_common import write
    if a.duration_s is not None and not a.forward_only:
        p.error('--duration-s requires --forward-only')
    env = environment(True)
    prelim = json.loads(a.prelim.read_text())
    if not prelim['passed'] or prelim['mesh'] != '0p5':
        raise RuntimeError('passing 0.5 mm preliminary required')
    frozen = json.loads((a.inputs / 'frozen.json').read_text())
    arms = json.loads((a.inputs / 'arms.json').read_text())
    rows = list(csv.DictReader((a.inputs / 'onepole_scan_round39.csv').open()))
    finals = {r['label']: r for r in csv.DictReader((a.inputs / 'dl2_final_designs.csv').open())
              if float(r['dx_m']) == .0005}
    scene = build('0p5')
    a.out.mkdir(parents=True, exist_ok=True)
    dt = scene[1]['dt_s']
    half_width, tau = prelim['half_width_hz'], prelim['tau_s']
    report = dict(environment=env, preliminary=str(a.prelim), inputs=str(a.inputs),
                  scene=scene[1], realized_grid=realized(scene), a=None, b=[], c=[],
                  passed=False)

    def save():
        write(a.out / ('comparator_forward.json' if a.forward_only else 'comparator.json'), report)

    def forward_saved(row):
        report.setdefault('forward_records', []).append(row)
        save()

    def stopped(reason):
        report['stopped'] = reason
        save()

    def acquire_design(label, theta, duration):
        return acquire(scene, a.out, label, theta, duration, frozen['bins_hz'], prelim,
                       forward_only=a.forward_only, duration_s=a.duration_s,
                       on_forward=forward_saved, on_stopped=stopped)

    peak = max(rows, key=lambda r: float(r['J_host_full']))
    nearest = sorted(rows, key=lambda r: (abs(float(r['f110_hz']) - float(peak['f110_hz'])), int(r['k'])))[:3]
    frozen_tau = 1.3038788e-7
    report['scan_selection'] = dict(maximum_k=int(peak['k']), nearest_k=[int(r['k']) for r in nearest],
                                   coordinate='stored f110_hz distance from sampled full-run maximum',
                                   full_run_tau=16.5, frozen_tau_s=frozen_tau,
                                   truncation_steps_2tau=round(2 * frozen_tau / dt))
    report.update(frozen=frozen, scan_rows=nearest, finals=finals, forward_records=[])
    save()
    raw, mode = acquire_design('start', np.asarray(frozen['initial_theta'], np.float32), 16 * tau)
    if a.forward_only:
        for row in nearest:
            theta = np.asarray(np.asarray(arms['B']['theta']) + float(row['d_k']), np.float32)
            acquire_design(f"scan_{int(row['k']):02d}", theta, 16.5 * frozen_tau)
        for arm in ('A', 'B'):
            acquire_design(f'{arm}_final', np.asarray(arms[arm]['theta'], np.float32), 16 * tau)
        return
    report['a'] = start_rule(mode['f_hz'], mode['Q'], START_HZ, 2492.1997, half_width)
    save()
    if not report['a']['passed']:
        raise RuntimeError('comparator (a) failed; N-10 stopped')
    for row in nearest:
        label = f"scan_{int(row['k']):02d}"
        theta = np.asarray(np.asarray(arms['B']['theta']) + float(row['d_k']), np.float32)
        raw, mode = acquire_design(label, theta, 16.5 * frozen_tau)
        n2 = round(2 * frozen_tau / dt)
        j2 = power_objective(s21_record(raw[:n2], scene, frozen['bins_hz']))
        full = s21_record(raw, scene, frozen['bins_hz'])
        check = objective_rule(j2, power_objective(full), float(row['J_T_2.0']), float(row['J_host_full']))
        check.update(k=int(row['k']), d_k=float(row['d_k']))
        report['b'].append(check)
        save()
        if not check['passed']:
            raise RuntimeError(f'comparator (b) {label} failed; N-10 stopped')
    for arm in ('A', 'B'):
        label = f'{arm}_final'
        raw, mode = acquire_design(label, np.asarray(arms[arm]['theta'], np.float32), 16 * tau)
        check = arm_rule(mode['f_hz'], float(finals[label]['f_hz']), frozen['target_hz'], half_width)
        check['label'] = label
        report['c'].append(check)
        save()
        if not check['passed']:
            raise RuntimeError(f'comparator (c) {label} failed; N-10 stopped')
    report['passed'] = bool(report['a']['passed'] and len(report['b']) == 3 and len(report['c']) == 2
                            and all(r['passed'] for r in report['b'] + report['c']))
    save()
    print('N10_COMPARATOR', report, flush=True)


if __name__ == '__main__':
    main()
