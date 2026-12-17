'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['centre2-step3-input-1', 'centre2-step3-input-2', 'centre2-step3-input-3', 'centre2-step3-input-4', 'centre2-step3-input-5', 'centre2-step3-input-6', 'centre2-step3-input-7', 'centre2-step3-input-8', 'centre2-step3-input-9', 'centre2-step3-input-10'])

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

import n9_analyse as n9

DIAG = Path(__file__).resolve().parent/'diag_rank'
sys.path.insert(0, str(DIAG))
import real_noise as rn

MODES = ('TM210', 'TM120')
FOUR = (0, 1, 2, 4)
FIVE = (0, 1, 2, 4, 5)
PROBE4_RATIOS = np.array([.521/.52, .737/-.73, .705/-.71])
EMPTY_NOTE = ''
X = np.arange(1., 8.001, .25)
RUNGS = (1., 1.5, 2., 3., 4., 5.)
COARSE_ANALYSIS = Path(_public_input('centre2-step3-input-1'))
MIDDLE_ANALYSIS = Path(_public_input('centre2-step3-input-2'))
RESIDUES = np.array([[1+.3j, .02-.01j, .7+.4j, -.2+.6j, .9-.2j],
                     [.8-.2j, .03+.01j, -.4+.8j, .6-.1j, .2+.5j],
                     [.5+.6j, .01+.02j, .3-.7j, -.8+.2j, .6+.1j]])


def named_modes(ident):
    """Require exactly two 48 ns poles above selected TM110 plus 1 GHz (G1)."""
    higher = sorted((p for p in ident['poles']
                     if p['f_hz'] > ident['selected']['f_hz']+1e9), key=lambda p:p['f_hz'])
    return dict(zip(MODES, higher)) if len(higher) == 2 else {}


def record(source, stored=False, tangent=False):
    """Read metadata and primal arrays; tangents only after the selection is fixed."""
    meta = json.loads((source/('plan.json' if stored else 'ident.json')).read_text())
    build = meta if stored else json.loads((source/'build.json').read_text())
    pulse = build['pulse']
    path = source/('reference.npz' if stored else 'R2.npz')
    with np.load(path) as archive:
        data = dict(y=archive['y'])
        if tangent:
            data['dy0'] = archive['dy0']
    return dict(data=data, dt=meta['dt' if stored else 'dt_s'],
                te=pulse['t0_s']+pulse['cutoff']*pulse['tau_s'], meta=meta,
                modes=named_modes(meta['identification']), synthetic=False,
                source=str(source), input_sha256={path.name:n9.digest(path)})


def rank_count(sv):
    """Count singular values strictly above 1e-6 sigma1, without a cap."""
    return int(np.count_nonzero(np.asarray(sv) > 1e-6*sv[0]))


def floor_stage(win, dt):
    """Compute m3 with no eigenvalues, poles or residues and the chosen pencil dimensions."""
    import rfx.ringdown as rd
    from rfx.ringdown._pencil import _decimate
    from rfx.measurement.matrix_pencil import _pencil_columns
    started = time.perf_counter()
    factors, planned = rd.decimation_plan(len(win), dt, .4e9)
    yd = _decimate(win, factors) if factors else win
    l = _pencil_columns(len(yd), rd.PENCIL_PARAMETER)
    m = len(yd)-l
    rd._check_identification_memory(len(win), yd.shape, bound=48*2**30,
                                    pencil_parameter=rd.PENCIL_PARAMETER)
    rms = np.sqrt(np.mean(abs(yd)**2, axis=0))
    if not np.all(np.isfinite(rms) & (rms > 0)):
        raise ValueError('nonpositive or nonfinite channel RMS')
    blocks = [np.lib.stride_tricks.sliding_window_view(
        yd[:, c].astype(np.complex128)/rms[c], l)[:m] for c in range(yd.shape[1])]
    sv = np.linalg.svd(np.concatenate(blocks, axis=1), compute_uv=False)
    del blocks
    spectra = rn.block_singular_values(yd, l)
    if min(map(len, spectra)) < 200:
        raise ValueError('m3 needs at least 200 channel singular values')
    return dict(F=[float(s[99]/sv[0]) for s in spectra],
                s100_over_s200=[float(s[99]/s[199]) for s in spectra],
                rank=rank_count(sv), sigma1=float(sv[0]), rms=rms,
                Nd=len(yd), M=m, L=l, C=yd.shape[1], factors=factors,
                planned_Nd=planned, wall_s=time.perf_counter()-started,
                peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024), yd


def window(r, mode, wi, columns=FOUR):
    """Reuse absolute-time mixing at each record's own centre and 48 ns mode window."""
    centre = sum(r['modes'][m]['f_hz'] for m in MODES)/2
    win = rn.shifted_window(r['data']['y'], r['dt'], r['te'],
                            r['modes'][mode]['decay_per_s'], centre, n9.WINDOWS[wi])
    return win[:, columns], centre


def measure(r, mode, wi, columns=FOUR):
    """Measure pole-free floors and rank on the selected channel set."""
    win, _ = window(r, mode, wi, columns)
    row, _ = floor_stage(win, r['dt'])
    row.update(mode=mode, window=wi+1, columns=columns)
    return row


def synthetic(plan, scale, offset, sigma=None, *, probe4=False, base_steps=4412429):
    """Keep the fixed five-column draw; optionally append probe4 with an independent seeded stream."""
    modes = named_modes(plan['identification'])
    poles = [plan['identification']['selected']]+[modes[m] for m in MODES]
    dt, length = plan['dt']/scale, base_steps*scale
    residues = probe4_residues() if probe4 else RESIDUES
    channels = residues.shape[1]
    y = np.empty((length, channels))
    rng = np.random.default_rng(930+scale)
    extra_rng = np.random.default_rng(np.random.SeedSequence([930+scale, 5])) if probe4 else None
    for start in range(0, length, 65536):
        stop = min(start+65536, length)
        t = np.arange(start, stop)*dt
        part = np.zeros((stop-start, channels))
        for i, (p, residue) in enumerate(zip(poles, residues)):
            f = p['f_hz']+(offset if i else 0.)
            part += 2*(np.exp((-p['decay_per_s']+2j*np.pi*f)*t)[:, None]*residue).real
        if sigma is not None:
            if probe4:
                part[:, :5] += np.asarray(sigma)[:5]*rng.normal(0, 1, size=(stop-start, 5))
                part[:, 5] += np.asarray(sigma)[5]*extra_rng.normal(0, 1, size=stop-start)
            else:
                part += np.asarray(sigma)*rng.normal(0, 1, size=part.shape)
        y[start:stop] = part
    pulse = plan['pulse']
    return dict(data=dict(y=y), dt=dt, te=pulse['t0_s']+pulse['cutoff']*pulse['tau_s'],
                meta=plan, modes=modes, synthetic=True, scale=scale, offset=offset)


def recover(r, mode, wi, out, label, columns=FOUR, floor=None):
    """Identify through n9's guarded subprocess and select the specified pole."""
    import rfx.ringdown as rd
    floor = measure(r, mode, wi, columns) if floor is None else floor
    if floor['rank'] > 40:
        raise RecordStop('rank above 40')
    p = r['modes'][mode]
    lo, hi = [math.ceil((r['te']+b/p['decay_per_s'])/r['dt']) for b in n9.WINDOWS[wi]]
    rd._check_identification_memory(hi-lo, (floor['Nd'], floor['C']), r=floor['rank'],
                                    bound=48*2**30, pencil_parameter=rd.PENCIL_PARAMETER)
    centre = sum(r['modes'][m]['f_hz'] for m in MODES)/2
    result = n9.identify_window(r['data']['y'][:, columns], r['dt'], r['te'],
                                p['decay_per_s'], n9.WINDOWS[wi], centre, out, label)
    return dict(identification=result, selection=n9.select_pole(
        result, p['f_hz']-centre, p['decay_per_s'], centre))


class RecordStop(RuntimeError):
    """Stop both centre-2 modes on one record before further identification."""


def record_stop(exc):
    """Recognize rank and named memory refusals without swallowing other refusals."""
    from rfx.ringdown._pencil import IdentificationMemoryRefused
    return isinstance(exc, (RecordStop, MemoryError, IdentificationMemoryRefused))


def prepare(stored, fine, out, smoke=False):
    """Persist both-mode ineligibility on a rank or memory stop, including floor measurement."""
    try:
        return _prepare(stored, fine, out, smoke)
    except Exception as exc:
        if not record_stop(exc):
            raise
        path = out/('prepare_smoke.json' if smoke else 'prepare.json')
        result = json.loads(path.read_text())
        result.update(status='record stop', reason=str(exc), mode_ready={m: False for m in MODES})
        n9.write_json(path, result)
        return path


def _prepare(stored, fine, out, smoke=False):
    """Freeze floors and synthetic qualification before any real-record pole or recovery error."""
    path = out/('prepare_smoke.json' if smoke else 'prepare.json')
    with path.open('x') as stream:
        stream.write('{}\n')
    result = dict(verdict=EMPTY_NOTE, smoke=smoke, status='floors', floors={},
                  targets={}, calibration=[], recovery=[], mode_ready={m:False for m in MODES})
    save = lambda: n9.write_json(path, result)
    save()
    r = record(stored, stored=True)
    plan = r['meta']
    pairs = [('TM210', 0)] if smoke else [(m, w) for m in MODES for w in range(2)]
    if not r['modes']:
        result.update(status='not judged', reason='G1: require exactly two higher modes')
        save()
        return path
    for m, w in pairs:
        key = f'{m}_w{w+1}'
        result['floors'][key] = dict(stored=measure(r, m, w))
        save()
    if any(v['stored']['rank'] > 40 for v in result['floors'].values()):
        raise RecordStop('stored rank above 40')
    del r
    if not smoke:
        r = record(fine)
        if not r['modes']:
            result.update(status='not judged', reason='G1: fine record requires exactly two higher modes')
            save()
            return path
        for m, w in pairs:
            result['floors'][f'{m}_w{w+1}']['fine'] = measure(r, m, w)
            save()
        if any(v['fine']['rank'] > 40 for v in result['floors'].values()):
            raise RecordStop('fine rank above 40')
        del r
    active = pairs
    for scale in ((1,) if smoke else (1, 4)):
        targets = []
        for m, w in active:
            row = result['floors'][f'{m}_w{w+1}']
            a = np.asarray(row['stored']['F'])
            b = a if smoke else np.asarray(row['fine']['F'])
            targets.append(np.maximum(a, b) if scale == 1 else b*b/a)
        result['targets'][str(scale)] = dict(zip((f'{m}_w{w+1}' for m, w in active), targets))
    save()
    sigmas = {}
    for scale in ((1,) if smoke else (1, 4)):
        clean = synthetic(plan, scale, 0.)
        alpha0 = 1/plan['tau_s']
        lo, hi = [math.ceil((clean['te']+b/alpha0)/clean['dt']) for b in (3, 10)]
        sigma0 = 1e-6*np.sqrt(np.mean(clean['data']['y'][lo:hi]**2, axis=0))
        row = dict(scale=scale, sigma0=sigma0, clean={}, F0={}, realized={})
        result['calibration'].append(row)
        for m, w in active:
            row['clean'][f'{m}_w{w+1}'] = measure(clean, m, w)
        del clean
        noisy = synthetic(plan, scale, 0., sigma0)
        for m, w in active:
            row['F0'][f'{m}_w{w+1}'] = measure(noisy, m, w)
        del noisy
        sigma = sigma0.copy()
        sigma[list(FOUR)] *= np.max([np.asarray(result['targets'][str(scale)][f'{m}_w{w+1}'])/
                                    row['F0'][f'{m}_w{w+1}']['F'] for m, w in active], axis=0)
        row['sigma'] = sigma
        save()
        final = synthetic(plan, scale, 0., sigma)
        for m, w in active:
            key = f'{m}_w{w+1}'
            realized = measure(final, m, w)
            realized['over_target'] = np.asarray(realized['F'])/result['targets'][str(scale)][key]
            row['realized'][key] = realized
        del final
        row['floor_ok'] = all(np.all(v['over_target'] >= .95) for v in row['realized'].values())
        save()
        if not row['floor_ok']:
            result['status'] = 'floor stop before identification'
            save()
            return path
        sigmas[scale] = sigma
    result['status'] = 'synthetic identification'
    save()
    ready = {m: any(mm == m for mm, _ in active) for m in MODES}
    for scale, sigma in sigmas.items():
        for offset in ((0.,) if smoke else (0., -1e6, 1e6)):
            r = synthetic(plan, scale, offset, sigma)
            try:
                recovery_floors = {f'{m}_w{w+1}': measure(r, m, w) for m, w in active}
                if any(v['rank'] > 40 for v in recovery_floors.values()):
                    raise RecordStop('rank above 40')
            except Exception as exc:
                if not record_stop(exc):
                    raise
                result.update(status='synthetic record stop', reason=str(exc))
                save()
                return path
            for m, w in active:
                row = dict(scale=scale, offset_hz=offset, mode=m, window=w+1, within_bars=False)
                try:
                    row.update(recover(r, m, w, out, f'synthetic_{scale}_{offset}_{m}_w{w+1}',
                                       floor=recovery_floors[f'{m}_w{w+1}']))
                    p = row['selection']
                    if p['status'] == 'selected':
                        truth = r['modes'][m]
                        row.update(alpha_relative_error=abs(p['alpha_per_s']/truth['decay_per_s']-1),
                                   frequency_relative_error=abs(p['physical_frequency_hz']/(truth['f_hz']+offset)-1))
                        row['within_bars'] = row['alpha_relative_error'] <= 1e-5 and row['frequency_relative_error'] <= 1e-6
                except Exception as exc:
                    row['exception'] = str(exc)
                    if record_stop(exc):
                        result['recovery'].append(row)
                        result.update(status='synthetic record stop', reason=str(exc))
                        save()
                        return path
                ready[m] = ready[m] and row['within_bars']
                result['recovery'].append(row)
                save()
            del r
    result.update(status='frozen', mode_ready={m: bool(all(ready[m] for m in {v[0] for v in active}) and ready[m]) for m in MODES})
    save()
    return path


def read_csv(path):
    """Read all six exact H2 ln_eps_r s11 CSV rows with source line numbers."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    chosen = {}
    for mode in MODES:
        selected = [dict(r, source_file=str(path), source_line=i+2) for i, r in enumerate(rows)
                    if r.get('board') == 'H2' and r.get('mode') == mode
                    and r.get('parameter') == 'ln_eps_r' and r.get('observable') == 's11'
                    and float(r['requested_tau_multiple']) in RUNGS]
        selected.sort(key=lambda r:float(r['requested_tau_multiple']))
        if [float(r['requested_tau_multiple']) for r in selected] != list(RUNGS):
            raise ValueError('CSV must contain exactly the six specified rows per mode')
        chosen[mode] = selected
    return chosen


def six_rows(curve, rows):
    """Compare all six route rungs inclusively at 0.02; retain the exact source rows."""
    result = []
    for source in rows:
        x = float(source['requested_tau_multiple'])
        point = next(p for p in curve if p['x'] == x)
        target = float(source['ratio'])
        difference = abs(point['rho']-target)
        result.append(dict(x=x, rho=point['rho'], stored_rho=target, difference=difference,
                           within_0p02=bool(difference <= .02), source=source))
    return result


def plain_worker(path):
    """Call unchanged error_rows in the analysis interpreter and preserve float64 components."""
    with np.load(path, allow_pickle=False) as payload:
        rows, reference = n9.error_rows(
            dict(y=payload['y'], dy0=payload['dy0']), float(payload['dt']),
            payload['freqs'], float(payload['alpha']), payload['steps'].tolist(), payload['indices'])
    n9.write_json(path.with_suffix('.json'), rows)
    np.savez(path.with_suffix('.reference.npz'), real=reference.real, imag=reference.imag)


def plain_rows(data, dt, freqs, alpha, steps, indices):
    """Require the pinned plain environment and exchange arrays through a temporary directory."""
    pythonpath = os.environ.get('N9_PLAIN_PYTHONPATH')
    if not pythonpath:
        raise RuntimeError('N9_PLAIN_PYTHONPATH must name the analysis environment')
    with tempfile.TemporaryDirectory(prefix='n9-plain-') as directory:
        path = Path(directory)/'input.npz'
        np.savez(path, y=data['y'], dy0=data['dy0'], dt=dt, freqs=freqs,
                 alpha=alpha, steps=steps, indices=indices)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--plain-worker', str(path)],
                       env=dict(os.environ, PYTHONPATH=pythonpath, REPRO_RFX_CHECKOUT=pythonpath), check=True)
        rows = json.loads(path.with_suffix('.json').read_text())
        with np.load(path.with_suffix('.reference.npz'), allow_pickle=False) as reference:
            value = reference['real']+1j*reference['imag']
        return rows, value


def plain_smoke(stored, analysis, out):
    """Compare the prescribed stored errors using the unchanged analysis arguments."""
    expected = json.loads(analysis.read_text())
    r = record(stored, stored=True, tangent=True)
    alpha = expected['modes']['TM110']['alpha_per_s']
    results = []
    for x in (1., 2., 4., 8.):
        point = next(v for v in expected['curve'] if v['x'] == x)
        for mode in ('TM110', 'TM210'):
            target = point[mode]
            actual = curve(r, mode, {}, [point['n']], alpha, target['frequency_hz'])[0]['error']
            difference = actual-target['error']
            passed = abs(difference) <= 1e-12*abs(target['error'])
            row = dict(x=x, mode=mode, n=point['n'], error=actual, stored_error=target['error'],
                       difference=difference, passed=passed)
            results.append(row)
            print('PLAIN_SMOKE', json.dumps(row), flush=True)
            n9.write_json(out/'plain-smoke.json', results)
            if not passed:
                raise SystemExit(1)


def curve(r, mode, selection, steps=None, alpha=None, frequency=None):
    """Use error_rows/plain at the identified bin with M14's realized prefix lengths."""
    a = selection['alpha_per_s'] if alpha is None else alpha
    f = selection['physical_frequency_hz'] if frequency is None else frequency
    steps = [round(x/(a*r['dt'])) for x in X] if steps is None else steps
    rows, reference = plain_rows(r['data'], r['dt'], np.array([f]), a, steps, np.array([0]))
    return [dict(x=float(x), n=v['n'], x_n=v['x_n'], rho=float(v['rho'][0]),
                 error=float(v['error'][0]), gradient_real=float(v['gradient_real'][0]),
                 gradient_imag=float(v['gradient_imag'][0]), reference_real=float(reference[0].real),
                 reference_imag=float(reference[0].imag), alpha_per_s=a, frequency_hz=f)
            for x, v in zip(X, rows)]


def route_mode(r, mode, out, csv_rows=None, targets=None, floors=None, coverage_decides=True):
    """Measure one eligible mode after record-wide checks; 0.5 mm coverage is reporting only."""
    row = dict(verdict=EMPTY_NOTE, columns=FOUR, windows=[], status='measuring')
    for wi in range(2):
        floor = measure(r, mode, wi) if floors is None else floors[wi]
        row['windows'].append(dict(floor=floor))
        if floor['rank'] > 40:
            raise RecordStop('rank above 40')
        if targets is not None:
            coverage_floor = floor
            covered = bool(np.all(np.asarray(coverage_floor['F']) <= targets[f'{mode}_w{wi+1}']))
            row['windows'][-1]['coverage_floor'] = coverage_floor
            row['windows'][-1]['coverage_ok'] = covered
            if not covered and coverage_decides:
                row.update(status='not judged', reason='noise coverage')
    if row['status'] == 'not judged':
        return row
    for wi in range(2):
        try:
            row['windows'][wi].update(recover(r, mode, wi, out, f'{mode}_4_w{wi+1}', floor=row['windows'][wi]['floor']))
        except Exception as exc:
            if record_stop(exc):
                raise
            row.update(status='not judged', reason=str(exc))
            return row
    selections = [w['selection'] for w in row['windows']]
    if any(p['status'] != 'selected' for p in selections):
        row.update(status='not judged', reason='selection cannot judge')
        return row
    a, b = [p['alpha_per_s'] for p in selections]
    row.update(alpha_relative_difference=abs(b/a-1), alpha_within_0p25percent=abs(b/a-1) <= .0025,
               alpha_T_ref=a*len(r['data']['y'])*r['dt'],
               reference_at_least_14=bool(a*len(r['data']['y'])*r['dt'] >= 14))
    if not row['alpha_within_0p25percent'] or not row['reference_at_least_14']:
        row.update(status='not judged', reason='two-window alpha or reference length')
        return row
    row['identified_Q'] = np.pi*selections[0]['physical_frequency_hz']/a
    row['curve'] = curve(r, mode, selections[0])
    if csv_rows is not None:
        row['six_rows'] = six_rows(row['curve'], csv_rows)
        row['route_ok'] = all(v['within_0p02'] for v in row['six_rows'])
        if not row['route_ok']:
            row.update(status='not judged', reason='stored route difference above 0.02')
            return row
    row['status'] = 'measured'
    return row


def frozen(path, expected):
    """Require a complete, non-smoke, hash-pinned prepare artifact before opening later stages."""
    if n9.digest(path) != expected:
        raise ValueError('prepare SHA-256 mismatch')
    r = json.loads(path.read_text())
    if r.get('smoke') or r.get('status') != 'frozen':
        raise ValueError('require frozen real prepare artifact')
    return r


def later(args):
    """Keep G9 stage ordering and mode eligibility explicit in machine-readable artifacts."""
    prep = frozen(args.prepare_file, args.prepare_sha256)
    result = dict(verdict=EMPTY_NOTE, command=args.command, modes={}, prepare_sha256=args.prepare_sha256)
    csv_rows = read_csv(args.csv) if args.command in ('route', 'comparator') else None
    route = json.loads(args.route_file.read_text()) if args.route_file else None
    if route is not None and route['prepare_sha256'] != args.prepare_sha256:
        raise ValueError('route prepare hash mismatch')
    eligible = [m for m in MODES if prep['mode_ready'][m]
                and (route is None or route['modes'][m].get('route_ok', False))]
    for mode in MODES:
        if mode not in eligible:
            result['modes'][mode] = dict(verdict=EMPTY_NOTE, status='not formed' if not prep['mode_ready'][mode]
                                       else 'not judged', reason='synthetic check or stored route')
    if not eligible:
        n9.write_json(args.out/(args.command+'.json'), result)
        return
    source = args.stored if args.command == 'route' else args.mesh_dir
    r = record(source, stored=args.command == 'route', tangent=True)
    try:
        if not r['modes']:
            raise RecordStop('G1: require exactly two higher modes')
        floors = {m: [measure(r, m, wi) for wi in range(2)] for m in eligible}
        if any(f['rank'] > 40 for rows in floors.values() for f in rows):
            raise RecordStop('rank above 40')
        for mode in eligible:
            old = None if route is None else route['modes'][mode]
            targets = prep['targets'][str(args.scale)]
            row = route_mode(r, mode, args.out, csv_rows[mode] if args.command == 'route' else None,
                             None if args.command == 'route' else targets, floors[mode],
                             coverage_decides=args.command == 'mesh')
            if args.command == 'comparator':
                stored = record(args.stored, stored=True, tangent=True)
                p, q = r['modes'][mode], stored['modes'][mode]
                freq_error = abs(p['f_hz']/q['f_hz']-1)
                quality_error = abs((p['f_hz']/p['decay_per_s'])/(q['f_hz']/q['decay_per_s'])-1)
                difference = [float(np.max(abs(r['data']['y'][:, c]-stored['data']['y'][:, c])))
                              for c in range(5)]
                tangent_difference = [float(np.max(abs(r['data']['dy0'][:, c]-stored['data']['dy0'][:, c])))
                                      for c in range(5)]
                d1 = []
                for src in csv_rows[mode]:
                    n = round(float(src['T_s'])/r['dt'])
                    v = curve(r, mode, {}, [n], float(src['alpha_per_s']), float(src['frequency_hz']))[0]
                    target = float(src['ratio'])
                    d1.append(dict(source=src, n=n, rho=v['rho'], stored_rho=target,
                                   difference=abs(v['rho']-target), within_1e_3=abs(v['rho']-target) <= 1e-3))
                d2 = [dict(x=a['x'], difference=abs(a['rho']-b['rho']),
                           within_1e_3=abs(a['rho']-b['rho']) <= 1e-3)
                      for a, b in zip(row.get('curve', []), old.get('curve', [])) if a['x'] <= 5]
                row.update(frequency_relative_error=freq_error, Q_relative_error=quality_error,
                           max_abs_R2_minus_reference=difference, max_abs_dy0_difference=tangent_difference,
                           d1=d1, d2=d2, diagnostics_decide=False,
                           comparator_ok=bool(freq_error <= 1e-5 and quality_error <= 2.5e-4
                               and len(d2) == 17 and all(v['within_1e_3'] for v in d1+d2)))
                del stored
            result['modes'][mode] = row
            n9.write_json(args.out/(args.command+'.json'), result)
    except Exception as exc:
        if not record_stop(exc):
            raise
        for mode in eligible:
            previous = result['modes'].get(mode, dict(verdict=EMPTY_NOTE))
            previous.update(status='not judged', reason=str(exc), route_ok=False,
                            record_stop=True)
            result['modes'][mode] = previous
    n9.write_json(args.out/(args.command+'.json'), result)


class Probe4Stop(RuntimeError):
    'Numerical simulation or post-processing.'

    def __init__(self, reason, detail=''):
        """Keep the reason separate from incidental exception text."""
        super().__init__(detail or reason)
        self.reason = reason


def probe4_residues():
    'Numerical simulation or post-processing.'
    return np.column_stack((RESIDUES, RESIDUES[:, 2]*PROBE4_RATIOS))


def probe4_residue_table():
    """Serialize positive-frequency and conjugate residues without losing their signs."""
    residues = probe4_residues()
    return {mode: dict(weight_ratio=float(PROBE4_RATIOS[i]),
                       columns=['V', 'I', 'probe1', 'probe2', 'probe3', 'probe4'],
                       residues=[[float(z.real), float(z.imag)] for z in residues[i]],
                       conjugates=[[float(z.real), float(-z.imag)] for z in residues[i]])
            for i, mode in enumerate(('TM110',)+MODES)}


def probe4_identity(new, original):
    """Compare every original R2 sample and tangent at exactly equal sample times."""
    if new['dt'] != original['dt'] or not np.isfinite(new['dt']) or new['dt'] <= 0:
        raise Probe4Stop('identity_sample_times_mismatch')
    result = dict(dt_s=new['dt'], first_sample_s=0., channels=['V', 'I', 'probe1', 'probe2', 'probe3'])
    for key in ('y', 'dy0'):
        a, b = new['data'][key], original['data'][key]
        if a.ndim != 2 or b.ndim != 2 or b.shape[1] != 5 or a.shape != (len(b), 6):
            raise Probe4Stop('identity_shape_mismatch', f'{key}: new {a.shape}, original {b.shape}')
        differences, peaks = np.zeros(5), np.zeros(5)
        for start in range(0, len(b), 65536):
            aa, bb = a[start:start+65536, :5], b[start:start+65536]
            if not np.isfinite(aa).all() or not np.isfinite(bb).all():
                raise Probe4Stop('identity_nonfinite_samples', key)
            differences = np.maximum(differences, np.max(abs(aa-bb), axis=0))
            peaks = np.maximum(peaks, np.max(abs(bb), axis=0))
        passed = differences <= 1e-6*peaks
        result[key] = dict(shape=list(b.shape), max_abs_difference=differences,
                           stored_peak=peaks, passed=passed)
    result['passed'] = bool(all(np.all(result[k]['passed']) for k in ('y', 'dy0')))
    return result


def probe4_reason(exc):
    """Name rank, memory and unexpected stops without promoting diagnostics into gates."""
    if isinstance(exc, Probe4Stop):
        return exc.reason
    if isinstance(exc, RecordStop):
        return 'rank_above_40'
    if isinstance(exc, MemoryError) or type(exc).__name__ == 'IdentificationMemoryRefused':
        return 'memory_48GiB_stop'
    return 'analysis_exception'


def probe4_floors(r, columns):
    """Measure all four m3 windows before any recovery on this record."""
    if not r['modes']:
        raise Probe4Stop('mode_identification_requires_two_higher_poles')
    floors = {}
    for mode in MODES:
        for wi in range(2):
            key = f'{mode}_w{wi+1}'
            row = measure(r, mode, wi, columns)
            values = np.asarray(row['F'])
            if values.shape != (len(columns),) or not np.all(np.isfinite(values) & (values > 0)):
                raise Probe4Stop('missing_floors', key)
            floors[key] = row
    return floors


def probe4_check_rank(floors):
    """Enforce the inherited both-mode rank stop before any pole recovery."""
    if any(row['rank'] > 40 for row in floors.values()):
        raise RecordStop('rank above 40')


def probe4_qualify(plan, targets, columns, out, label, section, save):
    """Freeze scale-4 calibration and all offset floors before the twelve recoveries."""
    extended = columns == FIVE
    section.update(status='calibrating', scale=4, columns=columns, targets=targets,
                   calibration={}, recovery=[], recovery_count=0, passed=False)
    save()
    try:
        clean = synthetic(plan, 4, 0., probe4=extended)
        alpha0 = 1/plan['tau_s']
        lo, hi = [math.ceil((clean['te']+b/alpha0)/clean['dt']) for b in (3, 10)]
        sigma0 = 1e-6*np.sqrt(np.mean(clean['data']['y'][lo:hi]**2, axis=0))
        clean_floors = probe4_floors(clean, columns)
        del clean
        noisy = synthetic(plan, 4, 0., sigma0, probe4=extended)
        f0 = probe4_floors(noisy, columns)
        del noisy
        sigma = sigma0.copy()
        sigma[list(columns)] *= np.max([np.asarray(targets[key])/row['F']
                                        for key, row in f0.items()], axis=0)
        if not np.all(np.isfinite(sigma) & (sigma > 0)):
            raise Probe4Stop('synthetic_sigma_invalid')
        section['calibration'] = dict(sigma0=sigma0, clean=clean_floors, F0=f0, sigma=sigma)
        section['realized'] = {}
        floor_ok = True
        rank_ok = True
        for offset in (0., -1e6, 1e6):
            r = synthetic(plan, 4, offset, sigma, probe4=extended)
            floors = probe4_floors(r, columns)
            del r
            for key, row in floors.items():
                row['over_target'] = np.asarray(row['F'])/targets[key]
                row['floor_ok'] = bool(np.all(row['over_target'] >= .95))
                floor_ok = floor_ok and row['floor_ok']
                rank_ok = rank_ok and row['rank'] <= 40
            section['realized'][str(offset)] = floors
            save()
        section.update(floor_ok=floor_ok, rank_ok=rank_ok, status='frozen before recovery')
        frozen_path = out/(label+'-frozen.json')
        n9.write_json(frozen_path, section)
        section['frozen_file'] = str(frozen_path)
        section['frozen_sha256'] = n9.digest(frozen_path)
        save()
        if not floor_ok:
            raise Probe4Stop('synthetic_floor_below_0p95_target')
        if not rank_ok:
            raise RecordStop('synthetic rank above 40')
        for offset in (0., -1e6, 1e6):
            r = synthetic(plan, 4, offset, sigma, probe4=extended)
            for mode in MODES:
                for wi in range(2):
                    key = f'{mode}_w{wi+1}'
                    row = dict(scale=4, offset_hz=offset, mode=mode, window=wi+1, within_bars=False)
                    try:
                        row.update(recover(r, mode, wi, out, f'{label}_{offset}_{key}', columns=columns,
                                           floor=section['realized'][str(offset)][key]))
                        selected = row['selection']
                        if selected['status'] == 'selected':
                            truth = r['modes'][mode]
                            row.update(alpha_relative_error=abs(selected['alpha_per_s']/truth['decay_per_s']-1),
                                       frequency_relative_error=abs(selected['physical_frequency_hz']/(truth['f_hz']+offset)-1))
                            row['within_bars'] = row['alpha_relative_error'] <= 1e-5 and row['frequency_relative_error'] <= 1e-6
                            if not row['within_bars']:
                                row['reason'] = 'synthetic_recovery_accuracy'
                        else:
                            row['reason'] = 'synthetic_selection_cannot_judge'
                    except Exception as exc:
                        row.update(reason=probe4_reason(exc), detail=str(exc))
                        if record_stop(exc):
                            section['recovery'].append(row)
                            section['recovery_count'] = len(section['recovery'])
                            raise
                    section['recovery'].append(row)
                    section['recovery_count'] = len(section['recovery'])
                    save()
            del r
        section['passed'] = len(section['recovery']) == 12 and all(row['within_bars'] for row in section['recovery'])
        section['status'] = 'passed' if section['passed'] else 'failed'
        if not section['passed']:
            section['reason'] = 'synthetic_recovery_failure'
    except Exception as exc:
        section.update(status='failed', reason=probe4_reason(exc), detail=str(exc), passed=False)
    save()
    return section['passed']


def probe4_mode(r, mode, out, columns, floors, make_curve=True):
    """Apply the unchanged selection, alpha-window and reference rules to a chosen channel set."""
    row = dict(verdict=EMPTY_NOTE, columns=columns, status='not judged', windows=[])
    for wi in range(2):
        floor = floors[f'{mode}_w{wi+1}']
        selected = recover(r, mode, wi, out, f'probe4_real_{mode}_{len(columns)}_w{wi+1}',
                           columns=columns, floor=floor)
        row['windows'].append(dict(floor=floor, **selected))
    selections = [window['selection'] for window in row['windows']]
    if any(p['status'] != 'selected' for p in selections):
        row['reason'] = 'selection_cannot_judge'
        return row
    a, b = [p['alpha_per_s'] for p in selections]
    row.update(alpha_per_s=a, alpha_relative_difference=abs(b/a-1),
               alpha_within_0p25percent=bool(abs(b/a-1) <= .0025),
               alpha_T_ref=a*len(r['data']['y'])*r['dt'],
               reference_at_least_14=bool(a*len(r['data']['y'])*r['dt'] >= 14))
    if not row['alpha_within_0p25percent']:
        row['reason'] = 'two_window_alpha_disagreement'
    elif not row['reference_at_least_14']:
        row['reason'] = 'reference_length_below_14'
    else:
        row['identified_Q'] = np.pi*selections[0]['physical_frequency_hz']/a
        if make_curve:
            row['curve'] = curve(r, mode, selections[0])
            judged = [v for v in row['curve'] if v['x'] <= 5]
            row['P_a_holds'] = len(judged) == 17 and all(.96 <= v['rho'] <= 1.04 for v in judged)
        row['status'] = 'measured'
    return row


def probe4_four_channel_alpha(r, out, result, save):
    """Report the new record's four-channel alpha and relative change without gating anything."""
    diagnostic = result['four_channel_alpha'] = dict(diagnostics_decide=False, modes={})
    try:
        floors = probe4_floors(r, FOUR)
        diagnostic['floors'] = floors
        probe4_check_rank(floors)
        for mode in MODES:
            try:
                row = probe4_mode(r, mode, out, FOUR, floors, make_curve=False)
                five = result['modes'][mode]
                if 'alpha_per_s' in row and 'alpha_per_s' in five:
                    row['four_over_five_minus_one'] = row['alpha_per_s']/five['alpha_per_s']-1
                diagnostic['modes'][mode] = row
            except Exception as exc:
                if record_stop(exc):
                    raise
                diagnostic['modes'][mode] = dict(status='not judged', reason=probe4_reason(exc), detail=str(exc))
            save()
    except Exception as exc:
        diagnostic.update(status='not formed', reason=probe4_reason(exc), detail=str(exc))
    save()


def probe4_analysis(args):
    'Numerical simulation or post-processing.'
    path = args.out/'probe4.json'
    result = dict(verdict=EMPTY_NOTE, command='probe4', status='identity check', scale=4, modes={},
                  scope_remarks=['Channel set changes only on the finest mesh.',
                                 'Gaussian noise matched in m3 is not the whole record tail.',
                                 'The five-channel route has no stored-record route check of its own.'],
                  accepted_four_channel_route=str(args.route_file))
    save = lambda: n9.write_json(path, result)
    save()
    try:
        r = record(args.mesh_dir, tangent=True)
        original = record(args.original_dir, tangent=True)
        result['inputs'] = dict(new=r['input_sha256'], original=original['input_sha256'])
        result['identity'] = probe4_identity(r, original)
        save()
        if not result['identity']['passed']:
            raise Probe4Stop('identity_signal_or_tangent_mismatch')
        plan = json.loads((args.stored/'plan.json').read_text())
        result['plan_sha256'] = n9.digest(args.stored/'plan.json')
        result['status'] = 'measuring five-channel floors'
        result['floors'] = probe4_floors(r, FIVE)
        result['targets'] = {key: row['F'] for key, row in result['floors'].items()}
        save()
        probe4_check_rank(result['floors'])
        result['residue_table'] = probe4_residue_table()
        table_path = args.out/'probe4-residues.json'
        n9.write_json(table_path, result['residue_table'])
        result['residue_table_sha256'] = n9.digest(table_path)
        result['gating'] = dict(residue_table_sha256=result['residue_table_sha256'])
        save()
        passed = probe4_qualify(plan, result['targets'], FIVE, args.out, 'probe4-gating', result['gating'], save)
        diagnostic = result['original_four_channel_check'] = dict(diagnostics_decide=False)
        try:
            floors = probe4_floors(original, FOUR)
            diagnostic['floors'] = floors
            diagnostic['targets'] = {key: row['F'] for key, row in floors.items()}
            probe4_qualify(plan, diagnostic['targets'], FOUR, args.out, 'probe4-diagnostic', diagnostic, save)
        except Exception as exc:
            diagnostic.update(status='failed', reason=probe4_reason(exc), detail=str(exc))
        del original
        save()
        if not passed:
            raise Probe4Stop(result['gating']['reason'], result['gating'].get('detail', 'gating synthetic check failed'))
        result['status'] = 'measuring five-channel alpha and rho'
        for mode in MODES:
            try:
                result['modes'][mode] = probe4_mode(r, mode, args.out, FIVE, result['floors'])
            except Exception as exc:
                if record_stop(exc):
                    raise
                result['modes'][mode] = dict(verdict=EMPTY_NOTE, status='not judged',
                                            reason=probe4_reason(exc), detail=str(exc))
            save()
        probe4_four_channel_alpha(r, args.out, result, save)
        result['status'] = 'completed'
    except Exception as exc:
        reason = probe4_reason(exc)
        if reason == 'analysis_exception' and result['status'] == 'measuring five-channel floors':
            reason = 'missing_floors'
        result.update(status='stopped', reason=reason, detail=str(exc))
        for mode in MODES:
            row = result['modes'].setdefault(mode, dict(verdict=EMPTY_NOTE))
            row.update(status='not judged', reason=reason)
    save()
    return path


def aggregate_three_mesh(coarse_file, middle_file, probe4_file, out):
    'Numerical simulation or post-processing.'
    sources = [('0.5 mm', coarse_file, _public_input('centre2-step3-input-3')),
               ('0.25 mm', middle_file, _public_input('centre2-step3-input-4')),
               ('0.125 mm', probe4_file, _public_input('centre2-step3-input-5'))]
    result = dict(verdict=EMPTY_NOTE, judged_range=[1., 5.], inputs={}, modes={})
    artifacts = {}
    for mesh, path, acquisition in sources:
        entry = result['inputs'][mesh] = dict(analysis_path=str(path), acquisition_path=acquisition)
        try:
            artifacts[mesh] = json.loads(path.read_text())
            entry['sha256'] = n9.digest(path)
        except FileNotFoundError:
            artifacts[mesh] = dict(modes={})
            entry['reason'] = 'mesh analysis missing'
    grid = [1.+i*.25 for i in range(17)]
    for mode in MODES:
        meshes, curves, excluded = {}, {}, {}
        for mesh, _, _ in sources:
            row = artifacts[mesh].get('modes', {}).get(mode, {})
            if row.get('status') != 'measured':
                excluded[mesh] = row.get('reason', result['inputs'][mesh].get(
                    'reason', 'mode analysis missing'))
                continue
            if not row['alpha_within_0p25percent'] or not row['reference_at_least_14']:
                excluded[mesh] = row.get('reason', 'two-window alpha or reference length')
                continue
            points = [p for p in row['curve'] if 1 <= p['x'] <= 5]
            if sorted(p['x'] for p in points) != grid or not all(
                    math.isfinite(p['rho']) for p in points):
                raise ValueError(f'{mesh} {mode}: require finite rho on the complete 1-5 quarter grid')
            curves[mesh] = {p['x']: p['rho'] for p in points}
            values = list(curves[mesh].values())
            meshes[mesh] = dict(P_a_holds=all(.96 <= v <= 1.04 for v in values),
                                rho_min=min(values), rho_max=max(values))
        count = len(meshes)
        spread = []
        for x in grid if count >= 2 else []:
            values = {mesh: curve[x] for mesh, curve in curves.items()}
            spread.append(dict(x=x, rho_by_mesh=values, rho_min=min(values.values()),
                               rho_max=max(values.values()),
                               spread=max(values.values())-min(values.values())))
        pc = all(p['spread'] < .04 for p in spread) if count >= 2 else None
        largest = max((p['spread'] for p in spread), default=None)
        failed = [mesh for mesh, row in meshes.items() if not row['P_a_holds']]
        passing = [mesh for mesh, row in meshes.items() if row['P_a_holds']]
        wording_flag = any(.96 <= v < .98 for curve in curves.values() for v in curve.values())
        if failed:
            branch = 'P-a fails on a mesh'
            statement = "S3's rfx clause is restricted to the meshes where it holds"
        elif count == 3 and pc:
            branch = 'All judged and all hold'
            statement = 'on three meshes'
        elif count >= 2 and not pc:
            branch = 'P-a holds on every judged mesh, P-c fails'
            statement = 'within 4 % on each of the '+('three' if count == 3 else 'two')+' meshes'
        elif count == 2:
            branch = 'Only two meshes complete or are judged'
            statement = 'two meshes'
        elif count == 1:
            branch = 'With one judged mesh for a mode'
            statement = 'one mesh: '+next(iter(meshes))+'; no mesh statement'
        else:
            branch = 'A three-mesh statement needs all three meshes judged'
            statement = '0 meshes judged; no mesh statement'
        result['modes'][mode] = dict(
            meshes=meshes, judged_mesh_count=count, excluded_meshes=excluded,
            pointwise_spread=spread, P_c_holds=pc,
            P_c_decides=count >= 2, P_c_identity=count == 1,
            largest_spread=None if largest is None else dict(
                spread=largest, x=[p['x'] for p in spread if p['spread'] == largest]),
            outcome_branch=branch, mesh_statement=statement,
            judged_mesh_statement={0: '0 meshes', 1: 'one mesh', 2: 'two meshes', 3: 'three meshes'}[count],
            P_a_failed_meshes=failed, P_a_passing_meshes=passing,
            cause='unresolved' if failed else None,
            within_4_percent_wording=wording_flag,
            wording='within 4 %' if wording_flag else '0.98-1.04',
            scope='over αT from 1 to 5 on the Q_L 5025 cavity')
    path = out/'three-mesh.json'
    n9.write_json(path, result)
    return path


def main():
    'Numerical simulation or post-processing.'
    if len(sys.argv) == 3 and sys.argv[1] == '--plain-worker':
        plain_worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'route', 'comparator', 'mesh', 'plain-smoke', 'probe4', 'aggregate'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stored', type=Path, default=Path(_public_input('centre2-step3-input-6')))
    parser.add_argument('--analysis', type=Path, default=Path(
        _public_input('centre2-step3-input-7')))
    parser.add_argument('--fine', type=Path, default=Path(_public_input('centre2-step3-input-8')))
    parser.add_argument('--mesh-dir', type=Path)
    parser.add_argument('--original-dir', type=Path, default=Path(_public_input('centre2-step3-input-9')))
    parser.add_argument('--coarse-analysis', type=Path, default=COARSE_ANALYSIS)
    parser.add_argument('--middle-analysis', type=Path, default=MIDDLE_ANALYSIS)
    parser.add_argument('--probe4-file', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--prepare-file', type=Path)
    parser.add_argument('--prepare-sha256')
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--route-file', type=Path)
    parser.add_argument('--comparator-file', type=Path)
    parser.add_argument('--scale', type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    if args.prepare_file and args.prepare_sha256 is None:
        args.prepare_sha256 = n9.digest(args.prepare_file)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == 'probe4':
        if args.mesh_dir is None:
            args.mesh_dir = Path(_public_input('centre2-step3-input-10'))
        path = probe4_analysis(args)
        print('PROBE4_FILE', path, 'SHA256', n9.digest(path), flush=True)
        path = aggregate_three_mesh(args.coarse_analysis, args.middle_analysis, path, args.out)
        print('THREE_MESH_FILE', path, 'SHA256', n9.digest(path), flush=True)
    elif args.command == 'aggregate':
        path = aggregate_three_mesh(args.coarse_analysis, args.middle_analysis,
                                    args.probe4_file or args.out/'probe4.json', args.out)
        print('THREE_MESH_FILE', path, 'SHA256', n9.digest(path), flush=True)
    elif args.command == 'plain-smoke':
        plain_smoke(args.stored, args.analysis, args.out)
    elif args.command == 'prepare':
        path = prepare(args.stored, args.fine, args.out, args.smoke)
        print('PREPARE_FILE', path, 'SHA256', n9.digest(path), flush=True)
    else:
        required = ['prepare_file', 'prepare_sha256']
        if args.command in ('route', 'comparator'):
            required += ['csv']
        if args.command != 'route':
            required += ['mesh_dir', 'route_file']
        if any(getattr(args, key) is None for key in required):
            parser.error('missing prerequisite: '+', '.join(required))
        later(args)


if __name__ == '__main__':
    main()
