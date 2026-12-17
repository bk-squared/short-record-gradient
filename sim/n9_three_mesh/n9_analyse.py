'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n9-analyse-revision-1', 'n9-analyse-revision-2', 'n9-analyse-input-3'])

import argparse
import csv
import hashlib
import importlib.metadata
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

RFX_SHA = 'fdcbad700baeea99edefbf48a7af62006ca5c38e'
IDENT_SHA = _public_input('n9-analyse-revision-1')
SCENE_SHA = _public_input('n9-analyse-revision-2')
IF_HZ = 0.2e9
BASEBAND_HZ = 0.4e9
WINDOWS = ((2., 8.), (3., 10.))
EMPTY_NOTE = ''


def write_json(path, value):
    """Write strict JSON, converting numpy scalars and arrays."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list, np.ndarray)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')


def digest(path):
    """Hash an input without reading it all into memory."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def plain(data, n, dt, freqs):
    """Use H's pinned DFT and S11 JVP for the ln eps_r tangent alone."""
    import jax
    import e1_completion as ec
    import e2_gradient as eg
    C = ec.plain_dft(data['y'][:n], dt, freqs)
    dC = ec.plain_dft(data['dy0'][:n], dt, freqs)
    with jax.enable_x64():
        s, g = eg.s11_grad_of_spectra(C, dC, np.exp(1j*np.pi*freqs*dt),
                                    z0=50., freqs=freqs, dt=dt)
    return np.asarray(s), np.asarray(g)


def error_rows(data, dt, freqs, alpha, steps, indices):
    """Measure each prefix against the full record with the pinned H operations."""
    _, gr = plain(data, len(data['y']), dt, freqs)
    rows = []
    for n in steps:
        if not 0 < n <= len(data['y']):
            raise ValueError(f'prefix {n} outside reference')
        _, g = plain(data, n, dt, freqs)
        error = abs(g-gr)/abs(gr)
        x = alpha*n*dt
        estimate = (1+x)*np.exp(-x)
        rows.append(dict(n=n, x_n=x, estimate=estimate, error=error,
                         rho=error/estimate, argmin_index=int(indices[np.argmin(error[indices])]),
                         gradient_real=g.real, gradient_imag=g.imag))
    return rows, gr


def comparator_rows(data, dt, freqs, selected, tau, steps, tables=None):
    """Reproduce H-e row zero and fig2_law's minimum-ratio bin convention."""
    tm = np.flatnonzero(abs(freqs-selected['f_hz']) <= 5*selected['f_hz']/(2*selected['Q']))
    if not tm.size:
        raise ValueError('no frozen TM110 bins')
    rows, gr = error_rows(data, dt, freqs, 1/tau, steps, tm)
    stored = {} if tables is None else {r['steps']: r for r in tables['H-e']['rows']}
    result = []
    for row in rows:
        j = row['argmin_index']
        old = stored.get(row['n'])
        target = None if old is None else float(np.min(old['H_e']['ratio'][0]))
        result.append(dict(n=row['n'], x_n=row['x_n'], bin_index=j,
                           frequency_hz=freqs[j], rho=row['rho'][j], stored_rho=target,
                           absolute_difference=None if target is None else abs(row['rho'][j]-target),
                           within_1e_6=None if target is None else bool(abs(row['rho'][j]-target)<=1e-6)))
    return result


def identification_worker(a):
    """Run only public rfx identification in this isolated interpreter."""
    import rfx.ringdown as rd
    from rfx.ringdown._pencil import IdentificationMemoryRefused
    y = np.load(a.worker_input, mmap_mode='r')
    factors, nd = rd.decimation_plan(len(y), a.dt, a.freq_max)
    try:
        rd._check_identification_memory(len(y), (nd, y.shape[1]), bound=1.,
                                        pencil_parameter=rd.PENCIL_PARAMETER)
    except IdentificationMemoryRefused as e:
        planning = {k: getattr(e,k) for k in ('needed_bytes','n_win','Nd','C','L','M','k')}
    planning.update(decimation_factors=factors, pencil_shape=[planning['M'], planning['L']*planning['C']])
    print('IDENTIFICATION_PLAN', json.dumps(planning), flush=True)
    write_json(a.worker_output, dict(planning=planning, status='planned'))
    gate = (100 if a.full_band else 48)*2**30
    if planning['needed_bytes'] >= gate:
        raise RuntimeError(f'identification memory gate: {planning["needed_bytes"]} >= {gate}')
    if a.plan_only:
        return
    rd.IDENTIFY_MEMORY_BOUND_BYTES = (110 if a.full_band else 48)*2**30
    started = time.perf_counter()
    model = rd.identify(y, a.dt, 0, len(y), freq_max=a.freq_max)
    poles = [dict(alpha_per_s=-s.real, frequency_hz=s.imag/(2*np.pi), amplitude=amp)
             for s, amp in zip(model.s, model.amplitude)]
    result = dict(planning=planning, status='identified', poles=poles,
                  wall_s=time.perf_counter()-started,
                  peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  rank=model.rank, decimated_length=model.n_decimated,
                  decimation_factors=model.factors, growing_discarded=model.n_growing_discarded,
                  invalid=model.n_invalid, guard_dropped=model.n_guard_dropped,
                  identification_rfx_commit=IDENT_SHA)
    write_json(a.worker_output, result)
    print('IDENTIFICATION_DONE', json.dumps(result), flush=True)


def identify_window(y, dt, te, alpha0, bounds, centre, out, label, full_band=False):
    """Mix an absolute-time window and use public rfx in a separate process."""
    lo, hi = [math.ceil((te+b/alpha0)/dt) for b in bounds]
    if not 0 <= lo < hi <= len(y):
        raise ValueError(f'window {lo}:{hi} outside record of {len(y)}')
    target = out/(label+'.json')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'window.npy'
        win = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64 if full_band else np.complex128,
                                       shape=(hi-lo, y.shape[1]))
        for start in range(lo, hi, 65536):
            stop = min(start+65536, hi)
            values = y[start:stop]
            if not full_band:
                values = values*np.exp(-2j*np.pi*centre*np.arange(start,stop)*dt)[:,None]
            win[start-lo:stop-lo] = values
        win.flush()
        del win
        env = dict(os.environ, PYTHONPATH=os.environ['N9_IDENT_PYTHONPATH'], JAX_ENABLE_X64="true")
        command = [os.environ.get('IDENTIFICATION_PYTHON', sys.executable), str(Path(__file__).resolve()), '--worker-input', str(path),
                   '--worker-output', str(target), '--n9-analyse-revision-1', IDENT_SHA,
                   '--n9-analyse-revision-2', SCENE_SHA, '--dt', str(dt), '--freq-max', str(12e9 if full_band else BASEBAND_HZ)]
        if full_band:
            command.append('--full-band')
        subprocess.run(command, env=env, check=True)
    result = json.loads(target.read_text())
    result.update(window_steps=[lo,hi], window_alpha0=bounds, mixing_centre_hz=centre,
                  absolute_time_mixing=True)
    write_json(target, result)
    return result


def select_pole(result, expected_if, alpha0, centre):
    'Numerical simulation or post-processing.'
    candidates = [p for p in result['poles'] if abs(p['frequency_hz']-expected_if)<=50e6
                  and alpha0/2<=p['alpha_per_s']<=2*alpha0]
    candidates.sort(key=lambda p:p['amplitude'], reverse=True)
    if not candidates or (len(candidates)>1 and candidates[1]['amplitude']>=candidates[0]['amplitude']/2):
        return dict(status='cannot judge', candidates=candidates)
    return dict(status='selected', **candidates[0], physical_frequency_hz=centre+candidates[0]['frequency_hz'])


def noise_targets(root=None):
    'Numerical simulation or post-processing.'
    if root is None:
        root = Path(_public_input('n9-analyse-input-3'))
    table = np.array([[[2.022,1.975,2.012,1.039,1.744],
                       [1.563,1.491,1.793,.9401,1.447]],
                      [[4.077,4.813,5.085,2.087,4.673],
                       [3.536,4.092,4.747,1.882,3.936]]])*1e-9
    names = [('V','I','probe1','probe2','probe3'),
             ('V_port','I','ez_far_antinode','ez_mid_centre','hy_corner')]
    measured, sources = [], []
    for ri, job in enumerate(('stored','dx0p25')):
        windows = []
        for wi in range(2):
            path = root/job/f'centre1_w{wi+1}_all.json'
            row = json.loads(path.read_text())
            if tuple(c['channel'] for c in row['channels']) != names[ri]:
                raise ValueError('target measurement channel order mismatch')
            floors = np.array([c['F'] for c in row['channels']])
            if not np.all(np.isfinite(floors) & (floors > 0)):
                raise ValueError('target floors must be finite and positive')
            if [f'{v:.4g}' for v in floors] != [f'{v:.4g}' for v in table[ri,wi]]:
                raise ValueError('measured floors disagree with the stored floor table at 4 significant digits')
            windows.append(floors)
            sources.append(dict(path=str(path),sha256=digest(path)))
        measured.append(windows)
    stored, fine = np.asarray(measured)
    return {1:np.maximum(stored,fine),4:fine*(fine/stored)}, sources


def mesh_preconditions(noise_dir, scale, out):
    """Persist the rank stop before identification, then compare every floor."""
    windows = []
    for wi in range(2):
        path = noise_dir/f'centre1_w{wi+1}_all.json'
        row = json.loads(path.read_text())
        rank = row.get('rank')
        if row.get('status') != 'measured' or not isinstance(rank,int) or rank < 0 or rank > 40:
            stop = dict(status='stopped',reason='Configuration 4 item 3',window=wi+1,rank=rank)
            write_json(out/'analysis.json',stop)
            raise RuntimeError('Configuration 4 item 3: require measured rank <= 40 in both windows')
        windows.append((path,row))
    targets, sources = noise_targets()
    coverage = []
    for wi,(path,row) in enumerate(windows):
        if len(row['channels']) != 5:
            raise ValueError('require five noise measurement channels')
        channels = []
        for c,target in zip(row['channels'],targets[scale][wi]):
            floor = c['F']
            if not math.isfinite(floor) or floor < 0:
                raise ValueError('noise floors must be finite and nonnegative')
            channels.append(dict(channel=c['channel'],F=floor,Fstar=target,covered=bool(floor<=target)))
        coverage.append(dict(window=wi+1,rank=row['rank'],channels=channels,
                             path=str(path),sha256=digest(path)))
    ok = all(c['covered'] for w in coverage for c in w['channels'])
    return dict(scale=scale,noise_coverage=coverage,coverage_ok=ok,target_sources=sources,
                alpha_reading='covered' if ok else 'cannot judge')


def analyse(a):
    'Numerical simulation or post-processing.'
    started = time.perf_counter()
    src, out = a.mesh_dir, a.out
    out.mkdir(parents=True, exist_ok=True)
    coverage = {} if a.stored else mesh_preconditions(a.noise_dir,a.scale,out)
    read = lambda name: json.loads((src/name).read_text())
    metadata = read('plan.json') if a.stored else read('ident.json')
    build = {} if a.stored else read('build.json')
    dt = metadata['dt'] if a.stored else metadata['dt_s']
    pulse = metadata['pulse'] if a.stored else build['pulse']
    te = pulse['t0_s']+pulse['cutoff']*pulse['tau_s']
    tau = metadata['tau_s']; alpha0 = 1/tau
    ident = metadata['identification']; selected = ident['selected']
    poles0 = sorted(ident['poles'], key=lambda p:p['f_hz']) if a.stored else []
    higher = [p for p in poles0 if p['f_hz']>selected['f_hz']+1e9][:2]
    if a.stored and len(higher)!=2:
        raise ValueError('need both TM210 and TM120 frequencies in 48 ns identification')
    refname = 'reference.npz' if a.stored else 'R2.npz'
    with np.load(src/refname) as f:
        data = {k:f[k] for k in ('y','dy0')}
    if data['y'].shape!=data['dy0'].shape or data['y'].shape[1]!=5:
        raise ValueError('require five matching primal and tangent channels')
    hashes = {p.name:digest(p) for p in src.iterdir() if p.is_file() and p.name in
              {refname,'reference.json','plan.json','bins_hz.txt','bins.json','h_tables.json',
               'record_275777.npz','ident.json','ident.npz','build.json','R2.json','R1.json','R2_vs_R1.json'}}
    freqs = np.loadtxt(src/'bins_hz.txt', ndmin=1)
    binmeta = read('bins.json')
    if hashes['bins_hz.txt'] != (metadata['bins_sha256'] if a.stored else binmeta['sha256']):
        raise ValueError('frozen bins SHA mismatch')
    result = dict(verdict=EMPTY_NOTE, input_sha256=hashes, dt_s=dt, excitation_end_s=te,
                  alpha0_per_s=alpha0, selected_48ns=selected, reference_steps=len(data['y']),
                  acquisition_rfx_commit=RFX_SHA, scene_commit=SCENE_SHA,
                  identification_rfx_commit=IDENT_SHA, program_sha256=digest(Path(__file__)),
                  versions={k:importlib.metadata.version(k) for k in ('numpy','scipy','jax','jaxlib')},
                  formulas=dict(window='[ceil((t_e+a/alpha0)/dt), ceil((t_e+b/alpha0)/dt))',
                    mixing='y[n] exp(-j 2 pi centre n dt)', alpha='-Re(s)',
                    frequency='centre+Im(s)/(2*pi)', Q_L='pi*f/alpha', Q_d='8402.165*f/9.5e9',
                    Q_ext='1/(1/Q_L-1/Q_d)', n='round(x/(alpha*dt))', x_n='alpha*n*dt',
                    error='abs(g_n-g_ref)/abs(g_ref)', estimate='(1+x_n)*exp(-x_n)', rho='error/estimate'))
    result.update(coverage)
    if a.stored:
        with np.load(src/'record_275777.npz') as prefix:
            result['prefix_equality'] = {k:float(np.max(abs(prefix[k]-data[k][:275777]))) for k in ('y','dy0')}
            with np.load(src/refname) as reference:
                result['prefix_equality']['dy1'] = float(np.max(abs(prefix['dy1']-reference['dy1'][:275777])))
        result['comparator'] = comparator_rows(data,dt,freqs,selected,tau,metadata['plain_steps'],read('h_tables.json'))
    else:
        steps = [round(x*tau/dt) for x in range(1,9)]
        result['comparator'] = comparator_rows(data,dt,freqs,selected,tau,steps)
    write_json(out/'analysis.json', result)
    fits = {}
    centre1 = selected['f_hz']-IF_HZ
    centre2 = sum(p['f_hz'] for p in higher)/2 if a.stored else None
    groups = [('TM110',centre1)]
    if a.stored:
        groups.append(('TM210_TM120',centre2))
    for label, centre in groups:
        fits[label] = [identify_window(data['y'],dt,te,alpha0,w,centre,out,f'{label}_window{i+1}')
                       for i,w in enumerate(WINDOWS)]
    modes = {} if a.stored else {k:dict(status='not formed',reason='Configuration 4 item 1')
                                   for k in ('TM210','TM120')}
    mode_inputs = [('TM110',selected,'TM110',centre1)]
    if a.stored:
        mode_inputs.extend([('TM210',higher[0],'TM210_TM120',centre2),
                            ('TM120',higher[1],'TM210_TM120',centre2)])
    for name,p,group,centre in mode_inputs:
        chosen = [select_pole(f,p['f_hz']-centre,p['decay_per_s'],centre) for f in fits[group]]
        modes[name] = dict(selected=chosen, mixing_centre_hz=centre,
                           initial_if_hz=p['f_hz']-centre, verdict=EMPTY_NOTE)
        if all(c['status']=='selected' for c in chosen):
            c = chosen[0]; alpha = c['alpha_per_s']; freq = c['physical_frequency_hz']
            q = np.pi*freq/alpha; qd = 8402.165*freq/9.5e9
            modes[name].update(alpha_per_s=alpha, frequency_hz=freq, Q_L=q, Q_d=qd,
                Q_ext=1/(1/q-1/qd), alpha_reference_length=alpha*len(data['y'])*dt,
                alpha_window_relative_difference=abs(chosen[1]['alpha_per_s']/alpha-1),
                alpha_vs_48ns_relative=alpha/p['decay_per_s']-1)
    result.update(identification=fits, modes=modes, method_channels=['V','I','probe1','probe2','probe3'],
                  initial_higher_modes=higher, x_grid_alpha_mode='TM110')
    write_json(out/'analysis.json',result)
    if modes['TM110']['selected'][0]['status']!='selected':
        raise RuntimeError('cannot judge: TM110 not uniquely selected')
    if a.stored:
        full = identify_window(data['y'],dt,te,alpha0,(2.,3.2),0.,out,'same_window_fullband',True)
        base = identify_window(data['y'],dt,te,alpha0,(2.,3.2),centre1,out,'same_window_baseband')
        pf = select_pole(full,selected['f_hz'],alpha0,0.)
        pb = select_pole(base,IF_HZ,alpha0,centre1)
        same = dict(fullband=pf,baseband=pb)
        if pf['status']=='selected' and pb['status']=='selected':
            same.update(alpha_relative_difference=abs(pb['alpha_per_s']/pf['alpha_per_s']-1),
                        frequency_relative_difference=abs(pb['physical_frequency_hz']/pf['physical_frequency_hz']-1))
            same['within_bars'] = same['alpha_relative_difference']<=1e-4 and same['frequency_relative_difference']<=1e-6
        else:
            same['within_bars'] = False
        result['same_data_check'] = same
        result['same_data_identification'] = dict(fullband=full,baseband=base)
    alpha = modes['TM110']['alpha_per_s']
    augmented = (np.concatenate([freqs,[modes[k]['frequency_hz'] for k in ('TM210','TM120')]])
                 if a.stored else freqs)
    curve_modes = ('TM110','TM210','TM120') if a.stored else ('TM110',)
    centrebin = int(np.argmin(abs(freqs-modes['TM110']['frequency_hz'])))
    tm = np.flatnonzero(abs(freqs-selected['f_hz'])<=5*selected['f_hz']/(2*selected['Q']))
    steps = [round(x/(alpha*dt)) for x in np.arange(1.,8.001,.25)]
    rows, gr = error_rows(data,dt,augmented,alpha,steps,tm)
    result['curve'] = []
    for x,row in zip(np.arange(1.,8.001,.25),rows):
        point = dict(x=x,n=row['n'],x_n=row['x_n'],estimate=row['estimate'],
                     argmin_bin_index=row['argmin_index'],nearest_bin_index=centrebin,
                     argmin_differs=bool(row['argmin_index']!=centrebin))
        for name,j in zip(curve_modes,(centrebin,len(freqs),len(freqs)+1)):
            point[name] = dict(frequency_hz=augmented[j],error=row['error'][j],rho=row['rho'][j])
        result['curve'].append(point)
    np.savez(out/'per_bin_trace.npz',frequencies_hz=augmented,reference_gradient=gr,
             steps=np.array(steps),gradient=np.array([r['gradient_real'] for r in rows])+1j*np.array([r['gradient_imag'] for r in rows]),
             error=np.array([r['error'] for r in rows]),rho=np.array([r['rho'] for r in rows]))
    with (out/'rho.csv').open('w') as f:
        fields = ['x','n','x_n','estimate']+[f'{k}_{v}' for k in curve_modes for v in ('error','rho')]
        writer = csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for point in result['curve']:
            writer.writerow({**{k:point[k] for k in fields[:4]},**{f'{k}_{v}':point[k][v] for k in curve_modes for v in ('error','rho')}})
    result.update(wall_s=time.perf_counter()-started,peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write_json(out/'analysis.json',result)
    print('ANALYSIS_COMPLETE',json.dumps(dict(wall_s=result['wall_s'],prefix=result.get('prefix_equality'),verdict=EMPTY_NOTE)),flush=True)


def main():
    """Dispatch record analysis or the source-isolated identification worker."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh-dir',type=Path); p.add_argument('--out',type=Path)
    p.add_argument('--stored',action='store_true')
    p.add_argument('--noise-dir',type=Path); p.add_argument('--scale',type=int,choices=(1,4))
    p.add_argument('--worker-input',type=Path); p.add_argument('--worker-output',type=Path)
    p.add_argument('--dt',type=float); p.add_argument('--freq-max',type=float)
    p.add_argument('--full-band',action='store_true'); p.add_argument('--plan-only',action='store_true')
    a = p.parse_args()
    if a.worker_input:
        identification_worker(a)
    elif a.mesh_dir and a.out:
        if not a.stored and (a.noise_dir is None or a.scale is None):
            p.error('mesh mode requires --noise-dir and --scale')
        analyse(a)
    else:
        p.error('--mesh-dir and --out are required')


if __name__=='__main__':
    main()
