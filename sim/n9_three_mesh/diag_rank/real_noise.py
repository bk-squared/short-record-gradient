'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['real-noise-input-1', 'real-noise-input-2'])
import argparse
import hashlib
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

import diag_rank as diag

CHANNELS = ['V', 'I', 'probe1', 'probe2', 'probe3']
PLAN_SHA = '8a32fd5fb92d3c2620960d2796c9be0b1a43400de4b2e376e4755cf83a3cd3cf'
FORMULAS = dict(
    window='lo,hi = ceil((t_e+b/alpha0)/dt); y[lo:hi,c]*exp(-2j*pi*centre*n*dt), absolute n',
    dimensions='L=_pencil_columns(Nd,PENCIL_PARAMETER); M=Nd-L',
    block='B_c[i,j]=Yd[i+j,c]/sqrt(mean(abs(Yd[:,c])**2)), 0<=i<M, 0<=j<L',
    m1='rank = _pencil(Yd,1e-6,1e-6)[1]; save sigma_k/sigma_1 for k>=2 only',
    m2='rank = _pencil(Yd[:,channels except c],1e-6,1e-6)[1]; save rank only',
    m3='F_c=s_100(c)/sigma_1; save s_k(c)/sigma_1 for k>=2 only',
    noise_shape='s_100(c)/s_200(c); judged if comparator accepted and 1/1.3 <= ratio/V1_window_median <= 1.3',
    m4='sqrt(mean(abs(shifted_undecimated_window[:,c])**2))/max_c(sqrt(mean(abs(shifted_undecimated_window[:,c])**2)))',
    comparator='d_c=(Yd[:,c]-Yd_clean[:,c])/rms_c; sigma_dn,c=sqrt(mean(abs(d_c-mean(d_c))**2)); predicted_c=sigma_dn,c*(sqrt(M)+sqrt(L))/sigma_1; accepted if every F_c/predicted_c in [1/3,3]',
    S='channels c with single-leave-out rank<=40',
    c_star='all channels tied for largest judged F_c',
    R1='every centre/window all-channel run judged and rank<=40',
    R2='every rank>40 window reads A, and intersection of S and c_star names the same one channel in all such windows',
    R3='otherwise; report A/B/C and S; no proposal',
    peak='Linux resource.getrusage(RUSAGE_SELF).ru_maxrss*1024; process high-water RSS including inherited record/window')


def dump(path, value):
    """Save strict JSON with no implicit array serialization."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    """Hash the complete input without loading its arrays."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def block_singular_values(yd, columns):
    """Return each RMS-scaled M by L channel block's singular values in memory."""
    m = len(yd)-columns
    rms = np.sqrt(np.mean(abs(yd)**2, axis=0))
    return [np.linalg.svd(np.lib.stride_tricks.sliding_window_view(
        yd[:, c].astype(np.complex128)/rms[c], columns)[:m], compute_uv=False)
        for c in range(yd.shape[1])]


def pencil_stage(y, dt):
    """Discard sealed pencil outputs immediately; retain rank and spectrum in memory."""
    import rfx.ringdown as rd
    from rfx.ringdown._pencil import _decimate, _pencil
    from rfx.measurement.matrix_pencil import _pencil_columns
    factors, planned = rd.decimation_plan(len(y), dt, .4e9)
    yd = _decimate(y, factors) if factors else y
    result = _pencil(yd, 1e-6, 1e-6)
    rank, sv = result[1], result[4]
    del result
    l = _pencil_columns(len(yd), rd.PENCIL_PARAMETER)
    return yd, sv, dict(Nd=len(yd), M=len(yd)-l, L=l, factors=list(factors), planned_Nd=planned, rank=rank)


def comparator(record, wi, out):
    """Measure V1/V7 at the diagnostic's fixed shift before stored-record access."""
    from rfx.ringdown._pencil import _decimate
    y, clean, meta = diag.synthetic_window(record, wi)
    started = time.perf_counter()
    yd, sv, row = pencil_stage(y, diag.DT)
    row.update(record=record, window=wi+1, stage1_wall_s=time.perf_counter()-started,
               stage1_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    clean_d = _decimate(clean, row['factors']) if row['factors'] else clean
    rms = np.sqrt(np.mean(abs(yd)**2, axis=0))
    d = (yd-clean_d)/rms
    sigma = np.sqrt(np.mean(abs(d-d.mean(axis=0))**2, axis=0))
    spectra = block_singular_values(yd, row['L'])
    names = [CHANNELS[c] for c in meta['channel_indices']]
    row['channels'] = []
    for c, s in enumerate(spectra):
        floor = float(s[99]/sv[0])
        predicted = float(sigma[c]*(math.sqrt(row['M'])+math.sqrt(row['L']))/sv[0])
        row['channels'].append(dict(channel=names[c], F=floor, predicted=predicted,
            F_over_predicted=floor/predicted, s100_over_s200=float(s[99]/s[199])))
    row['process_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    row['formulas'] = FORMULAS
    np.savez(out/f'{record}_w{wi+1}_spectra.npz', stacked_relative_k_ge_2=sv[1:]/sv[0],
             **{f'{names[c]}_relative_k_ge_2':s[1:]/sv[0] for c,s in enumerate(spectra)})
    dump(out/f'{record}_w{wi+1}.json', row)


def mesh_input(src):
    """Read only the mesh's primal channels and sealed input metadata into memory."""
    info = {name:digest(src/name) for name in ('ident.json','build.json','R2.npz')}
    ident = json.loads((src/'ident.json').read_text())
    build = json.loads((src/'build.json').read_text())
    pulse = build['pulse']
    with np.load(src/'R2.npz') as archive:
        y = archive['y']
    channels = build['method_channels']
    if y.ndim!=2 or y.shape[1]!=5 or len(channels)!=5:
        raise ValueError('require five primal channels and names')
    return (y, ident['dt_s'], pulse['t0_s']+pulse['cutoff']*pulse['tau_s'],
            1/ident['tau_s'], [ident['identification']['selected']['f_hz']-.2e9], channels, info)


def shifted_window(y, dt, te, alpha0, centre, bounds):
    'Numerical simulation or post-processing.'
    lo,hi = [math.ceil((te+b/alpha0)/dt) for b in bounds]
    if not 0<=lo<hi<=len(y):
        raise ValueError('window outside stored record')
    win = np.empty((hi-lo,y.shape[1]),dtype=np.complex128)
    for start in range(lo,hi,65536):
        stop = min(start+65536,hi)
        win[start-lo:stop-lo] = y[start:stop]*np.exp(-2j*np.pi*centre*np.arange(start,stop)*dt)[:,None]
    return win


def stored_stage(win, dt, omitted, key, out, channels=CHANNELS):
    """Write ranks and permitted normalized spectra, never sealed quantities."""
    started = time.perf_counter()
    row = dict(omitted=omitted, status='measured', raised_message=None)
    try:
        y = win if omitted is None else win[:, [c for c in range(5) if channels[c]!=omitted]]
        yd, sv, dimensions = pencil_stage(y, dt)
        row['stage1_wall_s'] = time.perf_counter()-started
        row['stage1_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        if omitted is None:
            row.update(dimensions)
            spectra = block_singular_values(yd, dimensions['L'])
            row['channels'] = [dict(channel=channels[c], F=float(s[99]/sv[0]),
                s100_over_s200=float(s[99]/s[199])) for c,s in enumerate(spectra)]
            rms = np.sqrt(np.mean(abs(win)**2, axis=0))
            row['rms_ratios'] = (rms/rms.max()).tolist()
            np.savez(out/f'{key}_spectra.npz', stacked_relative_k_ge_2=sv[1:]/sv[0],
                     **{f'{channels[c]}_relative_k_ge_2':s[1:]/sv[0] for c,s in enumerate(spectra)})
        else:
            row['rank'] = dimensions['rank']
    except Exception as exc:
        message = str(exc)
        if 'RMS' in message:
            message = 'a channel has zero or non-finite RMS over the window (scaling values sealed)'
        row.update(status='cannot judge', raised_message=message)
    row.setdefault('stage1_wall_s', time.perf_counter()-started)
    row.setdefault('stage1_peak_bytes', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    row['process_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    dump(out/f'{key}.json', row)


def table(lines, headers, rows):
    """Append a complete Markdown table."""
    lines += ['|'+'|'.join(headers)+'|', '|'+'|'.join(['---']*len(headers))+'|']
    for row in rows:
        lines.append('|'+'|'.join(str(x) for x in row)+'|')
    lines.append('')


def report(out, comparators, stored, info, wall, mesh=False, channels=CHANNELS):
    'Numerical simulation or post-processing.'
    accepted = all(1/3<=c['F_over_predicted']<=3 for r in comparators for c in r['channels'])
    medians = {r['window']:float(np.median([c['s100_over_s200'] for c in r['channels']]))
               for r in comparators if r['record']=='V1'}
    pass
    pass
    pass
    pass
    for row in stored:
        allrun = row['runs'][0]
        judged = all(r['status']=='measured' for r in row['runs'])
        row['judged'] = judged
        row['S'] = [r['omitted'] for r in row['runs'][1:] if r['status']=='measured' and r['rank']<=40]
        for c in allrun.get('channels', []):
            c['ratio_over_V1_median'] = c['s100_over_s200']/medians[row['window']]
            c['F_judged'] = bool(accepted and 1/1.3<=c['ratio_over_V1_median']<=1.3)
        candidates = [c for c in allrun.get('channels',[]) if c['F_judged']]
        largest = max((c['F'] for c in candidates), default=None)
        row['c_star'] = [c['channel'] for c in candidates if c['F']==largest]
        row['reading'] = ('cannot judge' if not judged else 'rank <= 40' if allrun['rank']<=40 else
            'C' if not row['S'] else 'A' if set(row['S']) & set(row['c_star']) else 'B')
    pass
    pass
    pass
    high = [r for r in stored if r['runs'][0].get('rank',0)>40]
    common = set(channels)
    for r in high:
        common &= set(r['S']) & set(r['c_star'])
    readings = dict(R1_inputs=[dict(centre=r['centre'],window=r['window'],rank=r['runs'][0].get('rank'),judged=r['judged']) for r in stored],
        R2_inputs=dict(high_rank_windows=len(high),readings=[r['reading'] for r in high],common_S_intersection_c_star=sorted(common) if high else []),
        R3_inputs=[dict(centre=r['centre'],window=r['window'],S=r['S'],c_star=r['c_star'],reading=r['reading']) for r in stored])
    pass
    peak = max(r['process_peak_bytes'] for r in comparators)
    peak = max(peak, *(v['process_peak_bytes'] for r in stored for v in r['runs']))
    memory_gib = 32 if mesh else 24
    pass
    pass
    dump(out/'summary.json', dict(comparator_accepted=accepted,V1_medians=medians,comparators=comparators,
         stored=stored,readings=readings,input_sha256=info,peak_bytes=peak,driver_wall_s=wall,formulas=FORMULAS))


def main():
    """Check the comparator before reading the sealed stored record."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--stored', type=Path)
    source.add_argument('--mesh-dir', type=Path)
    parser.add_argument('--comparator', choices=['V1','V7'])
    parser.add_argument('--window', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.comparator:
        comparator(args.comparator,args.window-1,args.out)
        return
    started = time.perf_counter()
    comparators = []
    for record in ('V1','V7'):
        for w in (1,2):
            subprocess.run([sys.executable,__file__,'--out',str(args.out),'--comparator',record,'--window',str(w)],check=True)
            comparators.append(json.loads((args.out/f'{record}_w{w}.json').read_text()))
    dump(args.out/'comparator_check.json', dict(accepted=all(1/3<=c['F_over_predicted']<=3 for r in comparators for c in r['channels']),rows=comparators,formulas=FORMULAS))
    channels = CHANNELS
    if args.mesh_dir is not None:
        y, dt, te, alpha0, centres, channels, info = mesh_input(args.mesh_dir)
    else:
        args.stored = args.stored or Path(_public_input('real-noise-input-2'))
        plan_hash = digest(args.stored/'plan.json')
        if plan_hash != PLAN_SHA:
            raise ValueError('plan.json SHA-256 mismatch; y was not read')
        meta = json.loads((args.stored/'plan.json').read_text())
        dt = meta['dt']
        pulse = meta['pulse']
        te = pulse['t0_s']+pulse['cutoff']*pulse['tau_s']
        alpha0 = 1/meta['tau_s']
        ident = meta['identification']
        selected = ident['selected']
        higher = [p for p in sorted(ident['poles'],key=lambda p:p['f_hz']) if p['f_hz']>selected['f_hz']+1e9][:2]
        if len(higher)!=2:
            raise ValueError('need two higher input modes; y was not read')
        centres = [selected['f_hz']-.2e9,sum(p['f_hz'] for p in higher)/2]
        info = {'plan.json':plan_hash,'reference.npz':digest(args.stored/'reference.npz')}
        with np.load(args.stored/'reference.npz') as archive:
            y = archive['y']
    if y.ndim!=2 or y.shape[1]!=5:
        raise ValueError('require five primal channels')
    rows = []
    for ci,centre in enumerate(centres,1):
        for wi,bounds in enumerate(diag.WINDOWS,1):
            win = shifted_window(y,dt,te,alpha0,centre,bounds)
            row = dict(centre=ci,window=wi,runs=[])
            for omitted in [None]+channels:
                key = f'centre{ci}_w{wi}_'+('all' if omitted is None else 'without_'+omitted)
                process = multiprocessing.get_context('fork').Process(target=stored_stage,args=(win,dt,omitted,key,args.out,channels))
                process.start()
                process.join()
                if process.exitcode!=0:
                    raise RuntimeError(f'{key} worker exited {process.exitcode}')
                row['runs'].append(json.loads((args.out/f'{key}.json').read_text()))
                print('STAGE_DONE',key,flush=True)
            rows.append(row)
            del win
    report(args.out,comparators,rows,info,time.perf_counter()-started,
           mesh=args.mesh_dir.name if args.mesh_dir is not None else False,channels=channels)
    print('REAL_NOISE_DONE',flush=True)


if __name__=='__main__':
    main()
