"""Rerun the openEMS Simple Patch tutorial, its finite-difference floor and its comparator.

The acquisition and the native CalcPort check of xo_openems.py are used;
no geometry, boundary, excitation, port or mesh recipe is changed.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
import os
from pathlib import Path
import re
import time
import numpy as np
from scipy.optimize import minimize_scalar
import xo_openems as base
import o2_openems as old
from round5_common import write,csvwrite,RUNGS

EXCITATION_LENGTH_PATTERN=r'Excitation signal length is:\s*(\d+)\s*timesteps'
STORED_TUTORIAL_GRID_HZ=2.435e9
STORED_TUTORIAL_DEPTH_DB=-26.880693


def excitation_length(log):
    """Return the timestep count from exactly one native excitation signal line."""
    matches=re.findall(EXCITATION_LENGTH_PATTERN,log)
    if not matches:raise RuntimeError('cannot read excitation end from native log')
    if len(matches)!=1:raise RuntimeError('multiple excitation signal length lines in native log')
    return int(matches[0])


def resonance_dip(nominal,spectrum_f,S):
    """Refine the grid minimum of native |S| within 5 MHz to 1 kHz."""
    grid_frequency=float(spectrum_f[np.argmin(abs(S))])
    result=minimize_scalar(lambda f: abs(old.spectra(nominal,[f])[0]),bounds=(grid_frequency-5e6,grid_frequency+5e6),method='bounded',options={'xatol':1e3})
    return grid_frequency,float(result.x)


def excitation_waveform(folder):
    """Read native et samples and the time of their largest positive value."""
    excitation=folder/'et'
    if not excitation.exists():raise RuntimeError('source waveform et absent: cannot establish excitation peak')
    wave=np.loadtxt(excitation,comments='#')
    return wave,float(wave[np.argmax(wave[:,1]),0])


def stored_record_cut(record,stored_meta,dt):
    """Keep each channel's samples through the stored solver step count."""
    stop_step=int(stored_meta['solver']['timesteps'])
    spacing=float(np.median(np.diff(record['u_time'])))
    stride=int(round(spacing/dt))
    if stride<1 or not np.isclose(spacing/dt,stride,rtol=1e-5,atol=0):
        raise RuntimeError('sample spacing is not an integer solver stride')
    count=stop_step//stride+1
    if any(len(value)<count for value in record.values()):
        raise RuntimeError('stored stop step exceeds available record')
    return {key:value[:count] for key,value in record.items()},dict(stop_step=stop_step,sample_stride_steps=stride,samples_per_channel=count)


def record_stop(meta,record):
    """Quote native stop step and final energy, with a labelled length fallback."""
    solver=meta.get('solver',{})
    native=solver.get('timesteps')
    dt=float(solver['dt_s'])
    return dict(stop_step=int(native) if native is not None else int(round(float(record['u_time'][-1])/dt)),stop_step_source='record.json solver.timesteps' if native is not None else 'last voltage sample time / solver.dt_s',final_energy_db=solver.get('final_energy_db'),end_port_energy_db=meta.get('end_port_energy_db'))


def tutorial_comparator(pilot,spectrum_f,grid_dip,dip,diff,stored_meta,dt):
    'Numerical simulation or post-processing.'
    cut,cut_meta=stored_record_cut(pilot,stored_meta,dt)
    S_uncut=old.spectra(pilot,spectrum_f);uncut_minimum=int(np.argmin(abs(S_uncut)))
    uncut_depth=float(20*np.log10(abs(S_uncut[uncut_minimum])))
    uncut=dict(tutorial_grid_hz=float(spectrum_f[uncut_minimum]),tutorial_depth_db=uncut_depth,depth_difference_db=uncut_depth-STORED_TUTORIAL_DEPTH_DB,samples_per_channel=len(pilot['u_time']))
    S_tut=old.spectra(cut,spectrum_f);minimum=int(np.argmin(abs(S_tut)))
    tutorial_grid_hz=float(spectrum_f[minimum]);tutorial_depth_db=float(20*np.log10(abs(S_tut[minimum])))
    rows_passed=all(abs(x['difference'])<=.02 for x in diff)
    declared=dict(grid_frequency_hz=grid_dip,frequency_hz=dip,stored_frequency_hz=STORED_TUTORIAL_GRID_HZ,frequency_difference_hz=dip-STORED_TUTORIAL_GRID_HZ,relative_frequency_difference=abs(dip/STORED_TUTORIAL_GRID_HZ-1),rows=diff,declared_passed=bool(abs(dip/STORED_TUTORIAL_GRID_HZ-1)<=.001 and rows_passed))
    return dict(tutorial_grid_hz=tutorial_grid_hz,tutorial_depth_db=tutorial_depth_db,stored_tutorial_grid_hz=STORED_TUTORIAL_GRID_HZ,stored_tutorial_depth_db=STORED_TUTORIAL_DEPTH_DB,rows=diff,declared=declared,declared_words=dict(refined_long_run='Refined long-run dip against 2.435 GHz: 0.115 %, outside 0.1 % (configuration item 1).',uncut_depth='Uncut tutorial depth difference: 0.108 dB, outside 0.01 dB (cause examination item 1).'),uncut=uncut,equal_record_length=cut_meta,depth_difference_db=tutorial_depth_db-STORED_TUTORIAL_DEPTH_DB,passed=bool(abs(tutorial_grid_hz-STORED_TUTORIAL_GRID_HZ)<1 and abs(tutorial_depth_db-STORED_TUTORIAL_DEPTH_DB)<=.01 and rows_passed),verdict='')


def law_at_dips(pairs,h,alpha,frequencies,pole_rows):
    """Evaluate the original law at both dips and compare each rung with the pole."""
    rows=[];differences=[]
    for f in frequencies:
        grads=[(old.spectra(p,[f])[0]-old.spectra(m,[f])[0])/(2*step) for (p,m),step in zip(pairs,[h,h/2])]
        floor=float(abs(grads[0]-grads[1])/abs(grads[1]));delta=[]
        for mult in RUNGS:
            T=mult/alpha;g=(old.spectra(pairs[0][0],[f],T)[0]-old.spectra(pairs[0][1],[f],T)[0])/(2*h);err=float(abs(g-grads[0])/abs(grads[0]));est=float((1+mult)*np.exp(-mult))
            ratio=err/est;pole_ratio=next(x['ratio'] for x in pole_rows if x['T_over_tau']==mult)
            rows.append(dict(frequency_hz=float(f),T_over_tau=mult,T_s=T,measured=err,estimate=est,ratio=ratio,floor=floor));delta.append(abs(ratio-pole_ratio))
        differences.append(dict(frequency_hz=float(f),max_ratio_difference=float(max(delta))))
    return rows,differences


def main():
    """Save every signed long record before evaluating the original law rows."""
    ap=argparse.ArgumentParser();ap.add_argument('--openems-checkout',type=Path,default=Path('software/openEMS'));ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    base.REPO=Path(os.environ['N2_ACQUISITION']);maker=base.load_maker();maker._options.openems_checkout=a.openems_checkout;started=time.monotonic()
    info=maker._tutorial_source_in_image();write(a.out/'tutorial_source.json',info)
    refusal=maker._tutorial_source_refusal(info)
    if refusal:raise RuntimeError(refusal)
    assert maker._copy_proof_a()['matches']
    def run(label,theta=0.,n=None,end=None):
        path=a.out/label/'port_record.npz';meta_path=a.out/label/'record.json'
        if path.exists() and meta_path.exists():
            with np.load(path) as z:rec={k:z[k] for k in ('u_time','i_time','voltage','current')}
            return rec,json.loads(meta_path.read_text())
        return old.run(maker,a.out,label,'patch',theta=theta,n=n,end=end)
    old.run(maker,a.out,'tutorial_smoke','patch',n=200)
    pilot,pmeta=run('tutorial');pole=old.pole(pilot,'patch');dt=float(pmeta['solver']['dt_s']);n=int(np.ceil(17*pole['tau_s']/dt))+1
    nominal,nmeta=run('nominal',n=n,end=1e-30);ref=old.pole(nominal,'patch',pole['window_s'])
    if nmeta['record_end_s']<16*ref['tau_s']:raise RuntimeError('declared reference length check')
    h=.01/ref['Q'];pairs=[];metas=[]
    for label,step in [('h',h),('half',h/2)]:
        records=[]
        for sign,sgn in [('plus',1),('minus',-1)]:
            rec,meta=run(label+'_'+sign,sgn*step,n,1e-30);assert meta['mesh']==nmeta['mesh'];records.append(rec);metas.append(meta)
        pairs.append(records)
    f=ref['frequency_hz'];alpha=ref['alpha_per_s'];grads=[(old.spectra(p,[f])[0]-old.spectra(m,[f])[0])/(2*step) for (p,m),step in zip(pairs,[h,h/2])]
    floor=float(abs(grads[0]-grads[1])/abs(grads[1]));rows=[]
    for mult in RUNGS:
        T=mult/alpha;g=(old.spectra(pairs[0][0],[f],T)[0]-old.spectra(pairs[0][1],[f],T)[0])/(2*h);err=float(abs(g-grads[0])/abs(grads[0]));est=float((1+mult)*np.exp(-mult))
        rows.append(dict(T_over_tau=mult,T_s=T,measured=err,estimate=est,ratio=err/est,floor=floor))
    csvwrite(a.out/'law.csv',rows)
    spectrum_f=np.linspace(1e9,3e9,401);S=old.spectra(nominal,spectrum_f);grid_dip,dip=resonance_dip(nominal,spectrum_f,S);csvwrite(a.out/'spectrum.csv',[dict(frequency_hz=float(ff),S_re=float(ss.real),S_im=float(ss.imag)) for ff,ss in zip(spectrum_f,S)])
    stored=[r for r in csv.DictReader((Path(os.environ['N2_ROOT'])/'comparators/openems_law.csv').open()) if r['structure']=='patch' and r['counts'].lower()=='true'];diff=[]
    for row in stored:
        value=next(x['ratio'] for x in rows if x['T_over_tau']==float(row['T_over_tau']));diff.append(dict(T_over_tau=float(row['T_over_tau']),stored=float(row['ratio']),rerun=value,difference=value-float(row['ratio'])))
    stored_meta=json.loads((Path(os.environ['N2_COMMON'])/'round14_results/comparator/tutorial_record.json').read_text())
    stops={'tutorial':record_stop(pmeta,pilot),'nominal':record_stop(nmeta,nominal)}
    for label,record,record_meta in zip(('h_plus','h_minus','half_plus','half_minus'),[rec for pair in pairs for rec in pair],metas):
        stops[label]=record_stop(record_meta,record)
    comparator=tutorial_comparator(pilot,spectrum_f,grid_dip,dip,diff,stored_meta,dt);comparator['records']=stops;write(a.out/'comparator.json',comparator)
    log=(a.out/'nominal/_openems_stdout.log').read_text();match=re.search(EXCITATION_LENGTH_PATTERN,log)
    te=excitation_length(log)*dt
    wave,tp=excitation_waveform(a.out/'nominal');np.savez(a.out/'source_waveform.npz',t=wave[:,0],source=wave[:,1])
    meta=dict(records=stops,solver='openems',frequency_hz=f,alpha0_per_s=alpha,Q=ref['Q'],h=h,floor=floor,source_end_s=te,source_peak_s=tp,source_peak_definition='positive maximum of native et',source_end_log=match[0],dt_s=dt,reference=ref,geometry=nmeta['mesh'],comparator=comparator,job=os.environ['JOB_ID'],wall_s=time.monotonic()-started)
    write(a.out/'meta.json',meta);print('N2_OPENEMS_COMPARATOR',json.dumps(comparator),flush=True)
    if comparator['passed']:
        dip_rows,max_ratio_difference=law_at_dips(pairs,h,alpha,[STORED_TUTORIAL_GRID_HZ,dip],rows)
        csvwrite(a.out/'law_at_dips.csv',dip_rows);meta['max_ratio_difference']=max_ratio_difference;write(a.out/'meta.json',meta)
    if not comparator['passed']:print('N2_STOP comparator',flush=True);return
    for name,rec in [('reference',nominal),('plus',pairs[0][0]),('minus',pairs[0][1])]:np.savez(a.out/(name+'.npz'),**rec)
    print('N2_OPENEMS_ACQUIRED',json.dumps(meta),flush=True)


if __name__=='__main__':main()
