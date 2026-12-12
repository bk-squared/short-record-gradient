'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['diag-rank-input-1'])
import argparse
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

DT = 9.532874347654823e-13
LENGTH = 4412429
ALPHA0 = 3803806.9104338046
TE = 2.532139639191861e-10
F0 = 6084571923.519347
CENTRE = F0 - .2e9
FREQUENCIES = [F0, 9493042434.695662, 9738657631.567696]
DECAYS = [3803806.9, 4886848.5, 4289239.1]
RESIDUES = np.array([[1+.3j, .02-.01j, .7+.4j, -.2+.6j, .9-.2j],
                     [.8-.2j, .03+.01j, -.4+.8j, .6-.1j, .2+.5j],
                     [.5+.6j, .01+.02j, .3-.7j, -.8+.2j, .6+.1j]])
WINDOWS = [(2., 8.), (3., 10.)]
FORMULAS = dict(
    window='lo,hi = ceil((te + bound/alpha0)/dt); samples [lo,hi)',
    mix='y[n,c] * exp(-2j*pi*(f0-0.2e9)*n*dt)',
    rms='RMS_c = sqrt(mean(abs(Yd[:,c])**2))',
    noise='d_c = (Yd[:,c]-Yd_clean[:,c])/RMS_c; sigma_dn,c = sqrt(mean(abs(d_c-mean(d_c))**2))',
    predicted_floor='max_c(sigma_dn,c)*(sqrt(M)+sqrt(L))/sigma_1',
    measured_floor='(sigma_k/sigma_1)[k=r2+10], k is one-based; null if k>min(M,L*C)',
    alias='f_shift=f_component-(f0-0.2e9); for q in factors: fs=fs/q; f_shift=fs/2-((fs/2-f_shift)%fs)',
    alias_distance='abs((f_pole-f_alias+fs_final/2)%fs_final-fs_final/2)',
    relative_amplitude='identify.amplitude[pole]/identify.amplitude[selected_TM110]',
    peak_memory='Linux resource.getrusage(RUSAGE_SELF).ru_maxrss * 1024 bytes')


def write_json(path, value):
    """Write finite JSON measurements."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def stage_one(y, dt, freq_max):
    """Call the pinned public rfx stage-1 route without a residue fit."""
    import rfx.ringdown as rd
    from rfx.ringdown._pencil import _decimate, _pencil
    from rfx.measurement.matrix_pencil import _pencil_columns
    factors, planned_nd = rd.decimation_plan(len(y), dt, freq_max)
    yd = _decimate(y, factors) if factors else y
    lam, rank, growing, invalid, sv = _pencil(yd, 1e-6, 1e-6)
    nd, channels = yd.shape
    columns = _pencil_columns(nd, rd.PENCIL_PARAMETER)
    return yd, sv, dict(Nd=nd, planned_Nd=planned_nd, M=nd-columns, L=columns,
                        C=channels, factors=list(factors), kept_rank=rank,
                        growing_discarded=len(growing), invalid=invalid), lam


def synthetic_window(record, wi):
    """Reproduce the scale-1 offset-0 formulas and seed-931 noise stream."""
    lo, hi = [math.ceil((TE+b/ALPHA0)/DT) for b in WINDOWS[wi]]
    full = np.empty((LENGTH, 5), dtype=np.float64)
    single = np.empty((hi-lo, 5), dtype=np.float64)
    peak = 0.
    for start in range(0, LENGTH, 65536):
        stop = min(start+65536, LENGTH)
        t = np.arange(start, stop)*DT
        part = np.zeros((stop-start, 5))
        for mode, (f, a, r) in enumerate(zip(FREQUENCIES, DECAYS, RESIDUES)):
            component = 2*(np.exp((-a+2j*np.pi*f)*t)[:, None]*r).real
            part += component
            left, right = max(start, lo), min(stop, hi)
            if mode == 0 and left < right:
                single[left-lo:right-lo] = component[left-start:right-start]
        full[start:stop] = part
        peak = max(peak, float(abs(part).max()))
    clean = single if record in ('V3', 'V4') else full[lo:hi].copy()
    noise_scale = {'V1': 1e-7, 'V2': 0., 'V3': 1e-7, 'V4': 0.,
                   'V5': 1e-8, 'V6': 1e-6, 'V7': 1e-7}[record]
    noise = np.zeros_like(clean)
    if noise_scale:
        rng = np.random.default_rng(931)
        for start in range(0, LENGTH, 65536):
            stop = min(start+65536, LENGTH)
            part = rng.normal(0, peak*1e-7, size=(stop-start, 5))
            left, right = max(start, lo), min(stop, hi)
            if left < right:
                noise[left-lo:right-lo] = part[left-start:right-start]*(noise_scale/1e-7)
    if record == 'V7':
        clean, noise = clean[:, [0, 2, 3, 4]], noise[:, [0, 2, 3, 4]]
    mix = np.exp(-2j*np.pi*CENTRE*np.arange(lo, hi)*DT)[:, None]
    return (clean+noise)*mix, clean*mix, dict(window_steps=[lo, hi],
        record_steps=LENGTH, record_peak=peak, noise_std_original=peak*noise_scale,
        channel_indices=[0, 2, 3, 4] if record == 'V7' else list(range(5)))


def alias_table(factors):
    """Fold the five out-of-band signed components at each sampling stage."""
    result = []
    for i, frequency in enumerate(FREQUENCIES):
        for sign in (1, -1):
            if i == 0 and sign == 1:
                continue
            shifted = sign*frequency-CENTRE
            fs = 1/DT
            stages = []
            for q in factors:
                fs /= q
                shifted = fs/2-((fs/2-shifted) % fs)
                stages.append(dict(factor=q, sampling_rate_hz=fs, alias_hz=shifted))
            result.append(dict(component_hz=sign*frequency, stages=stages, alias_hz=shifted))
    return result


def identify_poles(y, factors):
    """Run default identify only for V2/V4; retain refusals and selection facts."""
    import rfx.ringdown as rd
    from rfx.ringdown._pencil import IdentificationMemoryRefused
    started = time.perf_counter()
    try:
        model = rd.identify(y, DT, 0, len(y), freq_max=.4e9)
    except IdentificationMemoryRefused as exc:
        return dict(status='cannot judge', refusal=str(exc), stage=exc.stage,
                    needed_bytes=exc.needed_bytes, bound_bytes=exc.bound_bytes,
                    wall_s=time.perf_counter()-started)
    poles = [dict(frequency_hz=float(s.imag/(2*np.pi)), alpha_per_s=float(-s.real),
                  amplitude=float(amp)) for s, amp in zip(model.s, model.amplitude)]
    candidates = [i for i, p in enumerate(poles) if abs(p['frequency_hz']-.2e9)<=50e6
                  and ALPHA0/2<=p['alpha_per_s']<=2*ALPHA0]
    candidates.sort(key=lambda i: poles[i]['amplitude'], reverse=True)
    selected = bool(candidates) and (len(candidates)==1 or
        poles[candidates[1]]['amplitude']<poles[candidates[0]]['amplitude']/2)
    aliases = alias_table(factors)
    fs = 1/(DT*int(np.prod(factors)))
    for i, p in enumerate(poles):
        nearest = min(aliases, key=lambda a: abs((p['frequency_hz']-a['alias_hz']+fs/2)%fs-fs/2))
        p.update(nearest_alias_hz=nearest['alias_hz'], nearest_component_hz=nearest['component_hz'],
                 alias_distance_hz=abs((p['frequency_hz']-nearest['alias_hz']+fs/2)%fs-fs/2),
                 relative_amplitude=p['amplitude']/poles[candidates[0]]['amplitude'] if selected else None,
                 selected_TM110=bool(selected and i==candidates[0]))
        p['conditions_failed'] = ([] if p['selected_TM110'] else
            (['distance > 5 MHz'] if p['alias_distance_hz']>5e6 else [])+
            (['relative amplitude >= 1e-2'] if selected and p['relative_amplitude']>=1e-2 else []))
    return dict(status='selected' if selected else 'cannot judge', poles=poles,
                rank=model.rank, guard_dropped=model.n_guard_dropped,
                growing_discarded=model.n_growing_discarded, invalid=model.n_invalid,
                selection_candidates=candidates, wall_s=time.perf_counter()-started)


def worker(record, wi, out):
    """Measure one record/window in a fresh process and save every singular value."""
    from rfx.ringdown._pencil import _decimate
    y, clean, metadata = synthetic_window(record, wi)
    started = time.perf_counter()
    yd, sv, dimensions, lam = stage_one(y, DT, .4e9)
    stage_wall = time.perf_counter()-started
    stage_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    factors = dimensions['factors']
    clean_d = _decimate(clean, factors) if factors else clean
    rms = np.sqrt(np.mean(np.abs(yd)**2, axis=0))
    d = (yd-clean_d)/rms
    sigma = np.sqrt(np.mean(np.abs(d-d.mean(axis=0))**2, axis=0))
    predicted = float(sigma.max()*(math.sqrt(dimensions['M'])+math.sqrt(dimensions['L']))/sv[0])
    counterpart = 'V4' if record in ('V3', 'V4') else 'V2'
    r2 = dimensions['kept_rank'] if record==counterpart else json.loads(
        (out/f'{counterpart}_w{wi+1}.json').read_text())['kept_rank']
    k = r2+10
    ratios = sv/sv[0]
    result = dict(record=record, window=wi+1, bounds_alpha0=WINDOWS[wi], dt_s=DT,
                  centre_hz=CENTRE, freq_max_hz=.4e9, sv_rel=1e-6, unit_tol=1e-6,
                  sigma_1=float(sv[0]), sigma_dn_channels=sigma.tolist(),
                  channel_rms=rms.tolist(), predicted_floor=predicted,
                  measured_floor=float(ratios[k-1]) if k<=len(sv) else None,
                  floor_k=k, counterpart=counterpart, counterpart_rank=r2,
                  stage1_wall_s=stage_wall, stage1_peak_host_bytes=stage_peak,
                  aliases=alias_table(factors), formulas=FORMULAS, **dimensions, **metadata)
    np.savez(out/f'{record}_w{wi+1}_singular_values.npz', singular_values=sv,
             relative_singular_values=ratios, lam_dec=lam)
    result['singular_values'] = sv.tolist()
    result['relative_singular_values'] = ratios.tolist()
    if record in ('V2', 'V4'):
        result['identify'] = identify_poles(y, factors)
    result['process_peak_host_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    write_json(out/f'{record}_w{wi+1}.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in
          ('singular_values', 'relative_singular_values', 'formulas')}), flush=True)


def report(out):
    'Numerical simulation or post-processing.'
    rows = [json.loads((out/f'V{v}_w{w}.json').read_text()) for v in range(1,8) for w in (1,2)]
    pass
    for r in rows:
        vals = [r['record'], r['window'], r['Nd'], r['M'], r['L'], r['C'],
                f"{r['sigma_1']:.12g}", r['kept_rank'], ', '.join(f'{s:.12g}' for s in r['sigma_dn_channels']),
                f"{r['predicted_floor']:.12g}", str(r['measured_floor'])]
        pass
    pass
    for r in rows:
        pass
    pass
    for r in rows:
        if 'identify' not in r:
            continue
        fit = r['identify']
        for p in fit.get('poles', []):
            pass
    for r in rows:
        if 'identify' in r:
            fit = r['identify']
            pass
    pass
    for name, records in [('D1', ['V2','V4','V1','V5']), ('D2',['V1','V3','V5','V6','V7']),
                          ('D3',['V2','V4']), ('D4',['V7','V1'])]:
        pass
        for r in rows:
            if r['record'] not in records:
                continue
            data = dict(rank=r['kept_rank'])
            if name=='D2':
                data.update(predicted=r['predicted_floor'], measured=r['measured_floor'],
                    measured_over_predicted=r['measured_floor']/r['predicted_floor'] if r['predicted_floor'] and r['measured_floor'] is not None else None)
            if name=='D3':
                data = r['identify']
            pass
        pass
    peak = max(r['process_peak_host_bytes'] for r in rows)
    pass
    pass
    write_json(out/'summary.json', dict(job=os.environ.get('JOB_ID'), peak_host_bytes=peak,
                                      rows=rows, formulas=FORMULAS))


def main():
    """Run the fixed diagnostic sequentially or one isolated measurement."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--record')
    parser.add_argument('--window', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.record:
        worker(args.record, args.window-1, args.out)
        return
    started = time.perf_counter()
    for record in ('V2','V4','V1','V3','V5','V6','V7'):
        for wi in (1,2):
            subprocess.run([sys.executable, __file__, '--out', str(args.out),
                            '--record', record, '--window', str(wi)], check=True)
    report(args.out)
    write_json(args.out/'run.json', dict(wall_s=time.perf_counter()-started, job=os.environ.get('JOB_ID')))


if __name__ == '__main__':
    main()
