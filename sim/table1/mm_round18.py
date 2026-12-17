"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['mm-round18-record-1', 'mm-round18-record-2', 'mm-round18-record-3'])
import argparse,csv,json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import comparator as cp
from mm_round17 import (HERE,ROOT,load,cx,save_results,normalization,inputs,dft,
                        native_dft,reflected,spectra,write,csvwrite,RUNGS)
from g2_round10 import pack


def cached(name):
    folder=ROOT/'round17_results'/name;m=load(folder/'summary.json');z=np.load(folder/'modes.npz')
    return m,{k:z[k] for k in z.files}


def select(out,m,z,value):
    keep,selection=cp.read_modes(z['s'],z['r'],2*np.pi*m['frequency_hz'],m['declared_tau_s'],z['w'],value)
    rows=[]
    for k,s in enumerate(z['s']):
        rows.append(dict(candidate_index=k,read=bool(keep[k]),frequency_hz=float(s.imag/(2*np.pi)),Q=float(abs(s.imag)/(-2*s.real)),
          residue_norm=float(np.linalg.norm(z['r'][k])),residue_per_drive_abs=json.dumps(abs(z['r'][k]).tolist()),
          relative_fit_residual=m['identification']['relative_fit_residual'],
          value_tail_at_1tau=selection['value_tail_magnitudes'][k],relative_to_reference=selection['relative_contributions'][k],threshold=1e-3))
    csvwrite(out/'read_modes.csv',rows);write(out/'read_selection.json',selection)
    if not keep.any():raise RuntimeError('')
    return {k:(v[keep] if k in ('s','r','ds','dr') else v) for k,v in z.items()},selection


def finish(out,name,m,z,selection,gradient,measured,ref,gate,extra=None):
    info=dict(m['identification']);info.update(nominal_candidates_source=str(ROOT/'round17_results'/name/'modes.npz'),
      read_selection=selection,derivative_method='saved nominal full-candidate implicit JVP restricted to read set' if name in ('patch','notch','cavity') else 'fixed-K frozen nominal Jacobian warm-start FD; no perturbed pencil identification')
    if extra:info.update(extra)
    save_results(out,name,z['s'],z['r'],z['ds'],z['dr'],info,m['declared_tau_s'],m['frequency_hz'],ref['record_ends_s'],gradient,measured,(z['w'],z['dw']),ref,gate,m.get('previous_full_form'))


def rfx(name,out):
    m,z=cached(name);capture=ROOT/_public_input('mm-round18-record-1')
    y,dy,dt,ff,f,tau,se,mapper,ss,gg,src,_=inputs({'patch':'P','notch':'N','cavity':'C'}[name],capture);n=len(y)
    spec=dft(y,dy,dt,np.array([f]),{n});S,g=mapper(*spec[n],np.array([f]),dt);gradient=g[0]
    z,selection=select(out,m,z,S[0]);ref=cp.reference_check(z['s'],[(n-1)*dt]);write(out/'reference_before_ladder.json',ref)
    slow=ref['slowest_tau_s'];nw={q:int(np.floor(q*slow/dt))+1 for q in (12,16)};stops={q:min(int(np.floor(q*tau/dt))+1,n) for q in RUNGS}
    cuts=set(stops.values())|{q for q in nw.values() if q<=n};data=dft(y,dy,dt,np.array([f]),cuts)
    gradients={q:mapper(*v,np.array([f]),dt)[1][0] for q,v in data.items()}
    ref=cp.reference_check(z['s'],[(n-1)*dt],gradients.get(nw[12]),gradients.get(nw[16]));witness=abs(gradients[nw[12]]-gradients[nw[16]]) if all(q in gradients for q in nw.values()) else None
    gate=cp.tangent_check(witness);gate['floor_method']='12tau-vs-16tau absolute gradient difference for slowest read pole'
    measured=lambda T:float(abs(gradients[stops[min(RUNGS,key=lambda q:abs(q*tau-T))]]-gradient)/abs(gradient))
    finish(out,name,m,z,selection,gradient,measured,ref,gate,dict(reference_value=S[0]))


def external(name,out):
    m,z=cached(name);f=m['frequency_hz'];tau=m['declared_tau_s'];ys=[];times=[];records=[]
    if name=='openems':
        root=ROOT/_public_input('mm-round18-record-2');labels=['nominal','h_plus','h_minus','half_plus','half_minus'];h=load(HERE/'round14_results/patch/step_gate.json')['h'];bounds=load(HERE/'round15_results/identification.json')['fixed_window_s']
        for label in labels:
            zz=np.load(root/label/'port_record.npz');rec={k:zz[k] for k in zz.files};records.append(rec);t=rec['u_time'];dt=float(np.median(np.diff(t)));lo,hi=np.searchsorted(t,bounds)
            b=reflected(rec['voltage'],rec['current'],dt,float(t[0]-rec['i_time'][0]));ys.append(b[lo:hi]);times.append(t[lo:hi])
        value=spectra(records[0],[f])[0];ends=[float(x['u_time'][-1]) for x in records]
        def grad(T=None,half=False):
            a,b=(3,4) if half else (1,2);return (spectra(records[a],[f],T)[0]-spectra(records[b],[f],T)[0])/(h if half else 2*h)
    else:
        zz=np.load(ROOT/_public_input('mm-round18-record-3'));h=.0003;unit=1e-3/299792458.;bounds=np.array(m['identification']['window_meep'])*unit;labels=['nominal','h_plus','h_minus']
        for label in ['trace','trace_plus','trace_minus']:
            a=zz[label];t=a[:,0].real*unit;y=a[:,1].real;mask=(t>=bounds[0])&(t<=bounds[1]);ys.append(y[mask]);times.append(t[mask]);records.append((t,y))
        value=native_dft(*records[0],[f])[0];ends=[float(x[0][-1]) for x in records]
        def grad(T=None,half=False):
            if half:return None
            return (native_dft(*records[1],[f],T)[0]-native_dft(*records[2],[f],T)[0])/(2*h)
    z,selection=select(out,m,z,value);ref=cp.reference_check(z['s'],ends);write(out/'reference_before_ladder.json',ref)
    fits=[];ss=[];rr=[]
    for label,y,t in zip(labels[1:],ys[1:],times[1:]):
        s,r,info=cp.warm_fixed_k(y,t,z['s'],z['r']);info['label']=label;fits.append(info);ss.append(s);rr.append(r)
    write(out/'warm_fits.json',dict(settings='fixed K; frozen nominal projected Jacobian; 30 iterations, normalized step tolerance1e-9,16 backtracks',fits=fits))
    np.savez(out/'warm_modes.npz',s=np.array(ss),r=np.array(rr),nominal_s=z['s'],nominal_r=z['r'])
    z['ds']=(ss[0]-ss[1])/(2*h);z['dr']=(rr[0]-rr[1])/(2*h)
    gradient=grad();slow=ref['slowest_tau_s'];g12=grad(12*slow) if min(ends)>=12*slow else None;g16=grad(16*slow) if min(ends)>=16*slow else None;ref=cp.reference_check(z['s'],ends,g12,g16)
    k=int(np.argmin(abs(z['s'].imag-2*np.pi*f)));gate=cp.fd_check(gradient,grad(half=True),[q['frequency_move_halfwidths'][k] for q in fits[:2]]);gate=cp.apply_move_gate(gate,fits)
    if not (np.all(np.isfinite(z['ds'])) and np.all(np.isfinite(z['dr']))):
        report=dict(structure=name,status='not determined: warm-fit move gate failed; origin residues nonfinite',reference=ref,
          derivative_gate=gate,read_selection=selection,warm_fits=fits,frequency_hz=f,identified_passive_poles=int(len(z['s'])),
          identification=m['identification'],reference_gradient=gradient,trend=dict(counting_rungs=0,ratio_range=None))
        write(out/'summary.json',json.loads(json.dumps(report,default=pack),parse_constant=lambda _:None));return
    extra=dict(reference_value=value,warm_fits=fits,h=h)
    if name=='openems':extra['half_step_mode_derivatives']=dict(ds=(ss[2]-ss[3])/h,dr=(rr[2]-rr[3])/h)
    finish(out,name,m,z,selection,gradient,lambda T:float(abs(grad(T)-gradient)/abs(gradient)),ref,gate,extra)


def main():
    p=argparse.ArgumentParser();p.add_argument('structure',choices=['openems','patch','notch','meep','cavity']);a=p.parse_args();out=ROOT/'round18_results'/a.structure;out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if a.structure in ('patch','notch','cavity'):rfx(a.structure,out)
    else:external(a.structure,out)
    write(out/'execution.json',dict(wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,numpy=np.__version__,python=sys.version,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),new_FDTD=False,execution='local CPU'))
if __name__=='__main__':main()
