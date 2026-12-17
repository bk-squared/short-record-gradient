"""O2: comparator first, linewidth/FD gate, then fixed ladder; no third step.

Official Simple Patch source: python/Tutorials/Simple_Patch_Antenna.py at
2000574e8785667a4ad107ad32a304a5034d872a. Official documentation figure
python/doc/Tutorials/images/Simp_Patch_Pattern.png prints Frequency: 2.43 GHz;
the source sets the figure title from the minimum-S11 bin. Reproduction and
run/log paths are written to comparator.json before any sensitivity run.
https://docs.openems.de/en/latest/python/openEMS/Tutorials/Simple_Patch_Antenna.html

Cavity builder unchanged but for the record length. Patch builder copied
programmatically from the verified tutorial builder, changing only epsilon
after baseline kappa and record length. Every record a sensitivity is formed
from runs a fixed number of time steps with the end criterion off: openEMS
tests its end criterion at wall-clock intervals, so a record that ends by
the criterion has a different length in each run. Mesh, excitation,
boundaries, port and NF2FF box unchanged.
Hand-ported sanity: smoke mesh-warning scan, mesh equality, finite nonzero
port traces, native CalcPort agreement, cavity final port energy -80dB.
Not ported: rfx CFL/material-dispatch/AD/reciprocity/subcell checks.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,inspect,json,os,sys,time
from pathlib import Path
import numpy as np
import xo_openems as base
from round5_common import dft,write,csvwrite,RUNGS
sys.path.insert(0,str(_public_sim/'cavity_rfx'))
import e1_completion as ec
ec.NYQUIST_GUARD=.9

CAVITY_STEPS=202503
PILOT_STEPS=13072

def spectra(rec,f,T=None):
    v=dft(rec['u_time'],rec['voltage'],f,T);i=dft(rec['i_time'],rec['current'],f,T)
    return (v-50*i)/(v+50*i)

def patch(maker,n,end,theta):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    fd,p,_=maker._build_stage_a_tutorial(ContinuousStructure,openEMS,nrts=n,end_criteria=end,theta=theta)
    return fd,p

def run(maker,out,label,kind,theta=0.,n=None,end=None):
    dest=out/label
    if kind=='patch':fd,p=patch(maker,n or 30000,1e-4 if end is None else end,theta)
    else:fd,p=base.build(int(kind),n or 2000000,theta,1e-10 if end is None else end)
    lines={ax:np.asarray(fd.GetCSX().GetGrid().GetLines(ax)).tolist() for ax in 'xyz'}
    start=time.monotonic();log=base.capture(fd,dest,threads=8)
    maker._gate._scan_stdout_for_bad_patterns(log,label)
    if label.endswith('smoke'):return None,dict(mesh=lines)
    if kind!='patch' and end is None and maker._gate._log_indicates_truncation(log):raise RuntimeError('cavity hit cap')
    f=np.linspace(1e9,3e9,401) if kind=='patch' else np.linspace(5.5e9,10.5e9,251)
    p.CalcPort(str(dest),f);maker._gate._check_excitation_and_trace(p,str(dest),label)
    rec=dict(u_time=np.asarray(p.u_time),i_time=np.asarray(p.i_time),voltage=np.asarray(p.ut_tot),current=np.asarray(p.it_tot))
    assert all(np.isfinite(x).all() for x in rec.values())
    native=np.asarray(p.uf_ref/p.uf_inc);ours=spectra(rec,f)
    np.testing.assert_allclose(ours,native,rtol=1e-8,atol=1e-9)
    energy=rec['voltage']**2/50+50*np.interp(rec['u_time'],rec['i_time'],rec['current'])**2
    late=rec['u_time']>=rec['u_time'][-1]-2e-9
    edb=float(10*np.log10(max(energy[late].max()/energy.max(),1e-300)))
    if kind!='patch' and edb>-80:raise RuntimeError('cavity end port energy above -80 dB')
    np.savez(dest/'port_record.npz',**rec,freqs_hz=f,S=native)
    meta=dict(kind=kind,theta=theta,kappa_fixed=True,origin='run start',excitation='Simple_Patch_Antenna.py' if kind=='patch' else [8e9,4e9],wall_s=time.monotonic()-start,mesh=lines,
        end_port_energy_db=edb,record=str(dest/'port_record.npz'),record_end_s=float(min(rec['u_time'][-1],rec['i_time'][-1])),
        openems=maker._gate._openems_version(log),numpy_version=np.__version__,solver=maker._solver_run_summary(log,time.monotonic()-start),CalcPort_max_abs_difference=float(max(abs(ours-native))))
    write(dest/'record.json',meta);print('record',label,meta['record_end_s'],edb,flush=True)
    return rec,meta

def pole(rec,kind,window=None):
    t=rec['u_time'];dt=float(np.median(np.diff(t)));lo,hi=(len(t)//2,len(t)) if window is None else tuple(int(np.searchsorted(t,x)) for x in window)
    model=ec.identify(rec['voltage'][:,None],dt,lo,hi,f_max=3e9 if kind=='patch' else 12e9)
    target=2.43e9 if kind=='patch' else base.C0/(2*np.sqrt(base.EPS))*np.sqrt((1/.024)**2+(1/.023)**2)
    idx=np.flatnonzero((model.s.imag>0)&(model.s.real<0));k=int(idx[np.argmin(abs(model.s[idx].imag/(2*np.pi)-target))]);s=model.s[k]
    f=float(s.imag/(2*np.pi));alpha=float(-s.real)
    if abs(f/target-1)>.02:raise RuntimeError('identified pole outside feature neighborhood')
    return dict(frequency_hz=f,alpha_per_s=alpha,tau_s=1/alpha,Q=float(np.pi*f/alpha),window_s=[float(t[lo]),float(t[min(hi,len(t))-1])],window_steps=[lo,hi],poles=len(model.s))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--kind',choices=['comparator','300','1000','patch'],required=True);ap.add_argument('--gate',type=Path);ap.add_argument('--openems-checkout',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert os.environ['RFX_OPENEMS_COMMIT'];maker=base.load_maker()
    info=maker._tutorial_source_in_image();write(a.out/'tutorial_source.json',info)
    refusal=maker._tutorial_source_refusal(info)
    if refusal:raise RuntimeError(refusal)
    assert maker._copy_proof_a()['matches']
    if a.kind=='comparator':
        run(maker,a.out,'tutorial_smoke','patch',n=200)
        rec,meta=run(maker,a.out,'tutorial','patch')
        f=np.linspace(1e9,3e9,401);s=spectra(rec,f);db=20*np.log10(abs(s));idx=np.flatnonzero((db<-10)&(db==min(db)))
        freq=float(f[idx[0]]) if len(idx)==1 else None
        gate=dict(documented_hz=2.43e9,documented_source='python/doc/Tutorials/images/Simp_Patch_Pattern.png: title Frequency: 2.43 GHz',source_url='https://docs.openems.de/en/latest/_images/Simp_Patch_Pattern.png',
            reproduced_hz=freq,depth_db=float(min(db)),relative_frequency_error=None if freq is None else abs(freq/2.43e9-1),passed=bool(freq is not None and abs(freq/2.43e9-1)<=.01),run_path=str(a.out),log=str(a.out/'tutorial/_openems_stdout.log'),metadata=meta)
        write(a.out/'comparator.json',gate);csvwrite(a.out/'comparator_spectrum.csv',[dict(f_hz=float(x),S_re=float(y.real),S_im=float(y.imag)) for x,y in zip(f,s)])
        if not gate['passed']:return
        pilot,_=run(maker,a.out,'pilot','patch',n=PILOT_STEPS,end=1e-30);ident=pole(pilot,'patch');write(a.out/'pilot_pole.json',ident);return
    gate=json.loads((a.gate/'comparator.json').read_text());assert gate['passed']
    write(a.out/'comparator_provenance.json',dict(source=str(a.gate/'comparator.json'),gate=gate))
    kind=a.kind;n=None;end=None;window=None
    if kind!='patch':n=CAVITY_STEPS;end=1e-30
    if kind=='patch':
        pilot=json.loads((a.gate/'pilot_pole.json').read_text());dt=float(gate['metadata']['solver']['dt_s'])
        # Port samples are decimated; NrTS must use the solver's timestep.
        n=int(np.ceil(17*pilot['tau_s']/dt))+1;end=1e-30;window=pilot['window_s']
    run(maker,a.out,'nominal_smoke',kind,n=200)
    nominal,nmeta=run(maker,a.out,'nominal',kind,n=n,end=end);ref=pole(nominal,kind,window);write(a.out/'reference.json',ref)
    if kind=='patch' and nmeta['record_end_s']<16*ref['tau_s']:raise RuntimeError('patch reference shorter than 16 identified tau')
    # Small-step safety margin: hQ=0.01 for a filling-dielectric f~epsilon^-1/2.
    
    h=.01/ref['Q'];f=ref['frequency_hz'];tau=ref['tau_s'];hw=ref['alpha_per_s']/(2*np.pi)
    write(a.out/'step_plan.json',dict(h=h,h_half=h/2,rule='h=0.01/Q_L, then verify max actual pole shift <=0.02 HWHM; no third size',nominal=ref))
    pairs=[];shifts=[];metas=[]
    for label,step in [('h',h),('half',h/2)]:
        records=[]
        for sign,sgn in [('plus',1),('minus',-1)]:
            rec,meta=run(maker,a.out,label+'_'+sign,kind,theta=sgn*step,n=n,end=end)
            assert meta['mesh']==nmeta['mesh'];ident=pole(rec,kind,ref['window_s'])
            shift=abs(ident['frequency_hz']-f)/hw;shifts.append(dict(label=label+'_'+sign,halfwidths=shift,pole=ident));records.append(rec);metas.append(meta)
        pairs.append(records)
    grads=[(spectra(p,[f])[0]-spectra(m,[f])[0])/(2*step) for (p,m),step in zip(pairs,[h,h/2])]
    floor=float(abs(grads[0]-grads[1])/abs(grads[1]));shiftmax=max(x['halfwidths'] for x in shifts[:2])
    passed=bool(floor<=.02 and shiftmax<=.02)
    record=dict(passed=passed,fd_gate_passed=floor<=.02,linewidth_gate_passed=shiftmax<=.02,h=h,h_half=h/2,fd_relative_difference=floor,noise_floor=floor,noise_floor_definition='|g_h-g_h/2| / |g_h/2|',max_h_shift_halfwidths=shiftmax,shifts=shifts,
        gradient_h=[float(grads[0].real),float(grads[0].imag)],gradient_half=[float(grads[1].real),float(grads[1].imag)],ladder_step='h (declared selected step); h/2 used only for gate and floor')
    write(a.out/'step_gate.json',record)
    if not passed:print('not determined: step gate',record,flush=True);return
    rp,rm=pairs[0];gref=grads[0];R=min(x['record_end_s'] for x in metas)
    rows=[]
    for mult in RUNGS:
        T=mult*tau
        if T>R:raise RuntimeError('ladder exceeds stored record')
        g=(spectra(rp,[f],T)[0]-spectra(rm,[f],T)[0])/(2*h)
        measured=float(abs(g-gref)/abs(gref));estimate=float((1+mult)*np.exp(-mult))
        rows.append(dict(structure='patch' if kind=='patch' else 'cavity_q'+kind,T_over_tau=mult,T_s=T,frequency_hz=f,measured=measured,estimate=estimate,ratio=measured/estimate,floor=floor,counts=bool(measured>=10*floor),h=h,gradient_re=float(g.real),gradient_im=float(g.imag)))
    csvwrite(a.out/'law.csv',rows);print('law',rows,flush=True)
if __name__=='__main__':main()
