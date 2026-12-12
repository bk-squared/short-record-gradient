'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['centre2-cause-input-1'])
import argparse
from functools import lru_cache
from itertools import combinations
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

import real_noise as rn

ORDERS = (20, 40, 80)
VERDICT = ''
FORMULAS = dict(
    rms='sqrt(mean(abs(Yd[:,c])**2)); ratio to largest decimated-channel RMS',
    flatness='probe2 s100/s200 divided by same-window V1 median; accepted comparators and [1/1.3,1.3]',
    pole='s=log(lambda)/(dt*product(decimation factors)); f_abs=centre2+Im(s)/(2*pi); no guard',
    extra='0 < -Re(s) <= 10*max(alpha210,alpha120); inclusive band [f210-5HW,f120+5HW]; exclude inclusive +/-HW of either mode',
    HW='alpha210/(2*pi)',
    matching='each pair of orders: counts differ <=1; exhaustive injective assignment of smaller set within 0.1HW',
    classification='all three extra counts >=1 and every pair passes, independently in both windows',
    route='five channels only for weak modes and five-channel ranks <=40 in both windows; otherwise four channels; chosen ranks >40 stop centre2',
    rank='real_noise.pencil_stage: singular values strictly above 1e-6*sigma1, no cap')


def pole_rows(poles, centre, frequencies, decays):
    """Write every continuous-time pole and the M2/M7 counting predicates."""
    hw = decays[0]/(2*np.pi)
    low, high = frequencies[0]-5*hw, frequencies[1]+5*hw
    rows = []
    for i, s in enumerate(poles):
        f, alpha = float(centre+s.imag/(2*np.pi)), float(-s.real)
        inside = low <= f <= high
        excluded = [name for name, target in zip(('TM210', 'TM120'), frequencies)
                    if abs(f-target) <= hw]
        passive = 0 < alpha <= 10*max(decays)
        rows.append(dict(index=i, frequency_hz=f, shifted_frequency_hz=float(s.imag/(2*np.pi)),
                         real_s_per_s=float(s.real), imag_s_per_s=float(s.imag), alpha_per_s=alpha,
                         in_band=bool(inside), excluded_by=excluded, decay_test=bool(passive),
                         extra=bool(inside and not excluded and passive)))
    return rows


def match_sets(left, right, tolerance):
    """Exhaustively search distinct assignments; return candidates and a witness."""
    swapped = len(left) > len(right)
    small, large = (right, left) if swapped else (left, right)
    candidates = [[j for j, g in enumerate(large) if abs(f-g) <= tolerance] for f in small]

    @lru_cache(None)
    def search(i, used):
        if i == len(small):
            return ()
        for j in candidates[i]:
            if not used & (1 << j):
                suffix = search(i+1, used | (1 << j))
                if suffix is not None:
                    return (j,)+suffix
        return None

    assignment = search(0, 0)
    pairs = []
    if assignment is not None:
        for i, j in enumerate(assignment):
            a, b = (j, i) if swapped else (i, j)
            pairs.append(dict(left_index=a, right_index=b, left_hz=left[a], right_hz=right[b],
                              difference_hz=abs(left[a]-right[b])))
    return dict(left_count=len(left), right_count=len(right), smaller='right' if swapped else 'left',
                tolerance_hz=tolerance, candidates=candidates, matches=pairs,
                one_to_one=assignment is not None, count_within_one=abs(len(left)-len(right)) <= 1)


def window_is_weak(w):
    """Apply all three count and pairwise conditions to one window."""
    return (
        len(w['counts']) == 3 and all(n >= 1 for n in w['counts']) and
        len(w['pairs']) == 3 and all(p['count_within_one'] and p['one_to_one'] for p in w['pairs']))


def classify(windows):
    """Require nonempty extras and all three pairwise tests in both windows."""
    weak = len(windows) == 2 and all(window_is_weak(w) for w in windows)
    return 'in-band weak modes' if weak else 'noise or non-exponential'


def fixed_pencil(yd, dt_decimated, centre, order, frequencies, decays):
    """Call exactly M8's core pencil; retain growing poles with failed decay flags."""
    import rfx.ringdown as rd
    from rfx.measurement.matrix_pencil import _pencil, _pencil_columns
    lam, realized, growing, invalid, _ = _pencil(
        yd, 0.0, 1e-6, pencil_parameter=rd.PENCIL_PARAMETER, max_rank=order)
    if realized != order:
        raise ValueError(f'realized order {realized} differs from requested {order}')
    poles = np.log(np.concatenate((lam, growing)).astype(np.complex128))/dt_decimated
    rows = pole_rows(poles, centre, frequencies, decays)
    return dict(requested_order=order, realized_order=realized,
                L=_pencil_columns(len(yd), rd.PENCIL_PARAMETER), invalid_count=invalid,
                growing_discarded_count=len(growing), poles=rows,
                extra_indices=[p['index'] for p in rows if p['extra']],
                extra_count=sum(p['extra'] for p in rows))


def measure_window(win, dt, centre, frequencies, decays, wi, comparator_ok, median, out):
    """Reuse real_noise preprocessing and recompute both route ranks per window."""
    started = time.perf_counter()
    yd, sv, dimensions = rn.pencil_stage(win, dt)
    recounted = int(np.count_nonzero(sv/sv[0] > 1e-6))
    if recounted != dimensions['rank']:
        raise ValueError('five-channel rank differs from singular-value recount')
    rms = np.sqrt(np.mean(abs(yd)**2, axis=0))
    spectra = rn.block_singular_values(yd, dimensions['L'])
    s = spectra[3]
    ratio = float(s[99]/s[199])
    flat = dict(s100_over_s200=ratio, V1_window_median=median, ratio_over_V1_median=ratio/median,
                comparator_accepted=comparator_ok, judged=bool(comparator_ok and 1/1.3 <= ratio/median <= 1.3),
                F=float(s[99]/sv[0]))
    np.savez(out/f'w{wi}_spectra.npz', stacked_relative_k_ge_2=sv[1:]/sv[0],
             **{f'{name}_relative_k_ge_2':v[1:]/sv[0] for name, v in zip(rn.CHANNELS, spectra)})
    del spectra, s, sv
    dt_d = dt*math.prod(dimensions['factors'])
    orders = [fixed_pencil(yd[:, 3:4], dt_d, centre, r, frequencies, decays) for r in ORDERS]
    extras = [[p['frequency_hz'] for p in r['poles'] if p['extra']] for r in orders]
    pairs = []
    for a, b in combinations(range(3), 2):
        pair = match_sets(extras[a], extras[b], .1*decays[0]/(2*np.pi))
        pair.update(left_order=ORDERS[a], right_order=ORDERS[b])
        pairs.append(pair)
    del yd
    _, four_sv, four = rn.pencil_stage(win[:, [0, 1, 2, 4]], dt)
    four_recounted = int(np.count_nonzero(four_sv/four_sv[0] > 1e-6))
    if four_recounted != four['rank']:
        raise ValueError('four-channel rank differs from singular-value recount')
    row = dict(window=wi, bounds_alpha0=rn.diag.WINDOWS[wi-1], dimensions=dimensions,
               channels=[dict(channel=name, rms=float(v), ratio_to_largest=float(v/rms.max()))
                         for name, v in zip(rn.CHANNELS, rms)], probe2_flatness=flat, orders=orders,
               counts=[r['extra_count'] for r in orders], pairs=pairs,
               five_channel_rank=dimensions['rank'], four_channel_rank=four['rank'],
               five_channel_rank_recount=recounted, four_channel_rank_recount=four_recounted,
               four_channel_dimensions=four, wall_s=time.perf_counter()-started,
               peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    row['classification'] = 'in-band weak modes' if window_is_weak(row) else 'noise or non-exponential'
    rn.dump(out/f'w{wi}.json', row)


def main():
    """Check synthetic comparators first, then read only stored primal samples."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--stored', type=Path, default=Path(_public_input('centre2-cause-input-1')))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    comparators = []
    for record in ('V1', 'V7'):
        for wi in (1, 2):
            subprocess.run([sys.executable, str(Path(rn.__file__)), '--out', str(args.out),
                            '--comparator', record, '--window', str(wi)], check=True)
            comparators.append(json.loads((args.out/f'{record}_w{wi}.json').read_text()))
    accepted = all(1/3 <= c['F_over_predicted'] <= 3 for r in comparators for c in r['channels'])
    medians = {r['window']:float(np.median([c['s100_over_s200'] for c in r['channels']]))
               for r in comparators if r['record'] == 'V1'}
    hashes = {'plan.json':rn.digest(args.stored/'plan.json')}
    if hashes['plan.json'] != rn.PLAN_SHA:
        raise ValueError('plan.json SHA-256 mismatch; y was not read')
    meta = json.loads((args.stored/'plan.json').read_text())
    selected = meta['identification']['selected']
    higher = [p for p in sorted(meta['identification']['poles'], key=lambda p:p['f_hz'])
              if p['f_hz'] > selected['f_hz']+1e9][:2]
    if len(higher) != 2:
        raise ValueError('need TM210 and TM120 input modes; y was not read')
    frequencies = [p['f_hz'] for p in higher]
    decays = [p['decay_per_s'] for p in higher]
    centre = sum(frequencies)/2
    pulse = meta['pulse']
    te = pulse['t0_s']+pulse['cutoff']*pulse['tau_s']
    hashes['reference.npz'] = rn.digest(args.stored/'reference.npz')
    with np.load(args.stored/'reference.npz') as archive:
        y = archive['y']
    if y.ndim != 2 or y.shape[1] != 5:
        raise ValueError('require five primal channels')
    rows = []
    for wi, bounds in enumerate(rn.diag.WINDOWS, 1):
        win = rn.shifted_window(y, meta['dt'], te, 1/meta['tau_s'], centre, bounds)
        worker = multiprocessing.get_context('fork').Process(target=measure_window,
            args=(win, meta['dt'], centre, frequencies, decays, wi, accepted, medians[wi], args.out))
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise RuntimeError(f'window {wi} worker exited {worker.exitcode}')
        rows.append(json.loads((args.out/f'w{wi}.json').read_text()))
        del win
        print('WINDOW_DONE', wi, flush=True)
    classification = classify(rows)
    five_ok = all(w['five_channel_rank'] <= 40 for w in rows)
    route = 'all five channels' if classification == 'in-band weak modes' and five_ok else 'without probe2'
    chosen_key = 'five_channel_rank' if route == 'all five channels' else 'four_channel_rank'
    peak = max([w['peak_bytes'] for w in rows]+[r['process_peak_bytes'] for r in comparators])
    summary = dict(verdict=VERDICT, classification=classification, windows=rows,
                   route=route, five_channel_rank_eligible=five_ok,
                   chosen_ranks=[w[chosen_key] for w in rows],
                   centre2_rank_stop=any(w[chosen_key] > 40 for w in rows),
                   route_acceptance='pending step-3 stored-ratio check (M11)',
                   centre_hz=centre, frequencies_hz=frequencies, decays_per_s=decays,
                   HW_hz=decays[0]/(2*np.pi), alpha0_per_s=1/meta['tau_s'],
                   input_sha256=hashes, comparator_accepted=accepted, V1_medians=medians,
                   comparators=comparators, formulas=FORMULAS, peak_bytes=peak,
                   within_48GiB=peak <= 48*2**30, driver_wall_s=time.perf_counter()-started,
                   job=os.environ.get('JOB_ID'), GPU_h=0,
                   CPU_h='allocated CPUs times process wall duration')
    rn.dump(args.out/'summary.json', summary)
    (args.out/'CENTRE2_CAUSE.md').write_text(
        'Verdict: '+VERDICT+'\n\n```json\n'+json.dumps(summary, indent=2, allow_nan=False)+'\n```\n')
    print('CENTRE2_CAUSE_DONE', flush=True)


if __name__ == '__main__':
    main()
