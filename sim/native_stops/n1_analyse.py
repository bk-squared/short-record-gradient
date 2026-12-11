"""N-1 fixed definitions, criterion replay, and reference identification."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
import math
import os
from pathlib import Path
import resource
import re
import time
import numpy as np
if __package__:
    from .w_least_squares import energy_share_least_squares
else:
    from w_least_squares import energy_share_least_squares


FORMULAS = dict(D='abs(r0/(j*omega-s))/abs(H_ref)',
 D_g='abs(dr0/(j*omega-s)+r0*ds/(j*omega-s)**2)/abs(g_ref)',
 r0='c_window*exp(-s*t_window)', w_signal='abs(r0*exp(s*t_e))**2/running_max_at_stop',
 w_energy='exp(intercept)/running_max_at_stop; ln(E)=intercept-2*alpha*(t-t_e)',
 error='abs(g_T-g_ref)/abs(g_ref)', estimate='(1+alpha*T)*exp(-alpha*T)',
 unresolved='abs(error/estimate-1)<=0.04+floor/error',
 eligibility='D_g>=0.5 and error>=10*floor and alpha_check and D_g_check')


def write(path, record):
    """Serialize arrays and complex values without nonfinite JSON numbers."""
    def clean(x):
        if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x, (list,tuple,np.ndarray)): return [clean(v) for v in x]
        if isinstance(x,np.generic): return clean(x.item())
        if isinstance(x,complex): return [x.real,x.imag]
        if isinstance(x,float) and not math.isfinite(x): return None
        return x
    Path(path).write_text(json.dumps(clean(record),indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def openems_energy(log):
    """Read native status samples, including the solver's approximate-energy marker."""
    pattern=r'Timestep:\s*(\d+)\s*\|\|[^\n]*?Energy:\s*~?([\deE+.-]+)\s*\(\s*([\deE+.-]+)\s*dB'
    return [dict(step=int(step),energy=float(energy),db=float(db)) for step,energy,db in re.findall(pattern,log)]


def energy_stop(t, energy, db, te):
    """First post-source energy sample below its running maximum by db."""
    maxima=np.maximum.accumulate(energy)
    ratio=np.divide(energy,maxima,out=np.ones_like(energy,dtype=float),where=maxima>0)
    hits=np.flatnonzero((np.asarray(t)>=te)&(ratio<=10**(db/10)))
    if not hits.size:return None
    k=int(hits[0])
    return dict(index=k,time_s=float(t[k]),watched=float(energy[k]),reference=float(maxima[k]),ratio=float(ratio[k]))


def field_stop(t, signal, window, decay, te):
    """Replay Meep's disjoint-window maximum squared-field decay rule."""
    t0=0.; current=0.; maximum=0.; trace=[]
    for k,(tt,y) in enumerate(zip(t,signal)):
        current=max(current,float(abs(y)**2))
        if tt<=t0+window:continue
        maximum=max(maximum,current); ratio=current/maximum if maximum else 1.
        trace.append((k,tt,current,maximum,ratio))
        if tt>=te and ratio<=decay:
            return dict(index=k,time_s=float(tt),watched=current,reference=maximum,ratio=ratio),np.asarray(trace)
        current=0.;t0=tt
    return None,np.asarray(trace)


def dft_stop(t, signal, frequencies, tol, te):
    """Replay Meep norm-change checks including the first nonzero check."""
    dt=float(np.median(np.diff(t)));period=1/max(frequencies)
    acc=np.zeros((len(frequencies),signal.shape[1]),complex)
    previous=0.;maximum=0.;last=0.;done=0;trace=[]
    while done<len(t):
        k=int(np.searchsorted(t,last+period,side='right'))
        if k>=len(t):break
        stop=k+1
        phase=np.exp(-2j*np.pi*np.asarray(frequencies)[:,None]*t[None,done:stop])
        acc+=phase@signal[done:stop]*dt;done=stop
        norm=float(np.linalg.norm(acc));change=abs(previous-norm);maximum=max(maximum,change)
        if previous==0.:
            previous=norm
            if norm==0.:last=float(t[k])
            else:last=float(t[k])-period+dt/2
            continue
        ratio=change/maximum if maximum else 1.
        trace.append((k,t[k],norm,change,maximum,ratio));previous=norm;last=float(t[k])
        if t[k]>=te and ratio<=tol:
            return dict(index=k,time_s=float(t[k]),watched=change,reference=maximum,ratio=ratio),np.asarray(trace)
    return None,np.asarray(trace)


def shares(s,r,ds,dr,omega,H,g):
    """Response and sensitivity shares at a fixed bin with run-origin residues."""
    z=1j*omega-s
    return float(abs(r/z)/abs(H)),float(abs(dr/z+r*ds/z**2)/abs(g))


def classification(error,estimate,floor,Dg,checks=True):
    """Simulation input or post-processing routine."""
    eligible=bool(checks and Dg is not None and Dg>=.5 and error>=10*floor)
    deviation=abs(error/estimate-1)
    status='not judged'
    if eligible:
        if deviation<=.04:status='resolved holding'
        elif error>0 and deviation<=.04+floor/error:status='unresolved'
        else:status='resolved failing'
    return dict(eligible=eligible,status=status,deviation=deviation)


def energy_share(t,e,alpha,te,reference):
    """Find the first 2/alpha window with every local log slope within 2%."""
    t=np.asarray(t);e=np.asarray(e);valid=(t>=te+4/alpha)&(e>0)
    ids=np.flatnonzero(valid)
    if len(ids)<3:return dict(status='cannot judge')
    slope=np.gradient(np.log(np.maximum(e,np.finfo(float).tiny)),t)
    bad=(abs(slope/(-2*alpha)-1)>.02)|(~valid)
    prefix=np.r_[0,np.cumsum(bad)]
    for lo in ids:
        hi=int(np.searchsorted(t,t[lo]+2/alpha,side='left'))
        if hi>=len(t):break
        if prefix[hi+1]!=prefix[lo]:continue
        intercept=float(np.mean(np.log(e[lo:hi+1])+2*alpha*(t[lo:hi+1]-te)))
        return dict(status='fit',C=float(np.exp(intercept)),w=float(np.exp(intercept)/reference),window_s=[t[lo],t[hi]])
    return dict(status='cannot judge')


def integral(t,y,f,stop=None,sign=-1):
    """Rectangular DFT on the native sample times, optionally through stop."""
    n=len(t) if stop is None else int(np.searchsorted(t,stop,side='right'))
    dt=float(np.median(np.diff(t)));acc=np.zeros(y.shape[1],complex)
    for lo in range(0,n,16384):
        hi=min(n,lo+16384);acc+=np.exp(sign*2j*np.pi*f*t[lo:hi])@y[lo:hi]*dt
    return acc


def response(data,meta,stop=None,tangent=False):
    """Use the frozen wire quotient or monitor DFT with its native calibration."""
    t=data['t'];f=meta['frequency_hz'];kind=meta['case']
    c=integral(t,data['dy' if tangent else 'y'],f,stop,sign=1 if kind==3 else -1)
    if kind==3:return c[0]*complex(*meta['trace_scale'])
    phase=np.exp(1j*np.pi*f*meta['solver_dt_s']) if kind==1 else 1.
    if kind==1:a=c[0]+50*c[1]*phase;b=c[2]-50*c[3]*phase
    else:a=c[0]+50*c[1];b=c[0]-50*c[1]
    if not tangent:return b/a
    base=integral(t,data['y'],f,stop)
    if kind==1:A=base[0]+50*base[1]*phase;B=base[2]-50*base[3]*phase
    else:A=base[0]+50*base[1];B=base[0]-50*base[1]
    return (b*A-B*a)/A**2


def memory_plan(rd,n,channels,dt,fmax):
    """Ask the pinned identifier for its allocation estimate before fitting."""
    from rfx.ringdown._pencil import IdentificationMemoryRefused
    _,nd=rd.decimation_plan(n,dt,fmax)
    try:
        rd._check_identification_memory(n,(nd,channels),bound=1.,pencil_parameter=rd.PENCIL_PARAMETER)
    except IdentificationMemoryRefused as e:return int(e.needed_bytes)
    return 0


def identify(data,meta,out):
    """Use N-9's absolute-time mixer, public identify, and same-data bars."""
    import rfx.ringdown as rd
    t=data['t'];dt=float(np.median(np.diff(t)));te=meta['source_end_s'];a0=meta['alpha0_per_s']
    f0=meta['frequency_hz'];centre=f0-.2e9
    channels=data['y'].shape[1];budget=100*2**30
    rd.IDENTIFY_MEMORY_BOUND_BYTES=budget
    def fit(y,bounds,label,route=None,times=None):
        times=t if times is None else times
        local_dt=float(np.median(np.diff(times)))
        lo,hi=np.searchsorted(times,[te+bounds[0]/a0,te+bounds[1]/a0])
        if hi>len(t) or hi-lo<10:raise RuntimeError('identification window outside reference')
        need=memory_plan(rd,hi-lo,channels,local_dt,12e9)
        selected=route or ('default' if need<budget else 'baseband')
        window=np.asarray(y[lo:hi],float)
        if selected=='baseband':window=window*np.exp(-2j*np.pi*centre*times[lo:hi])[:,None]
        model=rd.identify(window,local_dt,0,len(window),freq_max=12e9 if selected=='default' else .4e9)
        s=np.asarray(model.s)+(2j*np.pi*centre if selected=='baseband' else 0)
        candidates=np.flatnonzero((abs(s.imag/(2*np.pi)-f0)<=50e6)&(-s.real>=a0/2)&(-s.real<=2*a0))
        if not len(candidates):raise RuntimeError('cannot judge: no slow passive pole')
        k=int(candidates[np.argmax(np.asarray(model.amplitude)[candidates])])
        residue=np.asarray(model.c)*np.exp(-s*times[lo])[:,None]
        np.savez(out/(label+'.npz'),s=s,r0=residue,window_indices=[lo,hi])
        return dict(route=selected,default_memory_bytes=need,alpha_per_s=-s[k].real,frequency_hz=s[k].imag/(2*np.pi),s=s,r0=residue,k=k,window_indices=[lo,hi])
    fits=[fit(data['y'],b,'nominal_window'+str(i+1)) for i,b in enumerate(((2,8),(3,10)))]
    check=dict(required=any(x['route']=='baseband' for x in fits),passed=True)
    if check['required']:
        width=1.2
        while True:
            lo,hi=np.searchsorted(t,[te+2/a0,te+(2+width)/a0])
            if memory_plan(rd,hi-lo,channels,dt,12e9)<budget:break
            width/=2
            if width<.01:raise RuntimeError('cannot form same-data memory check')
        full=fit(data['y'],(2,2+width),'same_default','default')
        base=fit(data['y'],(2,2+width),'same_baseband','baseband')
        ad=abs(base['alpha_per_s']/full['alpha_per_s']-1);fd=abs(base['frequency_hz']/full['frequency_hz']-1)
        check.update(alpha_relative=ad,frequency_relative=fd,passed=ad<=1e-4 and fd<=1e-6,bounds=[2,2+width])
    Ds=[];Dgs=[]
    H=response(data,meta);g=response(data,meta,tangent=True) if meta['case']==1 else meta['g_ref'][0]+1j*meta['g_ref'][1]
    for i,fit0 in enumerate(fits):
        k=fit0['k'];s=fit0['s'];r=fit0['r0'];lo,hi=fit0['window_indices']
        if meta['case']==1:
            tt=t[lo:hi];shift=tt[0]
            E=np.exp((tt-shift)[:,None]*s[None,:]);M=np.column_stack((E,tt[:,None]*E))
            norms=np.linalg.norm(M,axis=0);coef=np.linalg.lstsq(M/norms,data['dy'][lo:hi],rcond=None)[0]/norms[:,None]
            dr=coef[k]*np.exp(-s[k]*shift);ds=coef[len(s)+k]*np.exp(-s[k]*shift)
        else:
            pm=[fit(data[tag],((2,8),(3,10))[i],tag+'_window'+str(i+1),fit0['route'],data.get(tag+'_t')) for tag in ('plus','minus')]
            kp=[int(np.argmin(abs(x['s']-s[k]))) for x in pm]
            dr=(pm[0]['r0'][kp[0]]-pm[1]['r0'][kp[1]])/(2*meta['h'])
            dsp=(pm[0]['s'][kp[0]]-pm[1]['s'][kp[1]])/(2*meta['h']);ds=r[k]*dsp
        z=2j*np.pi*meta['frequency_hz']-s[k]
        if meta['case']==1:
            phase=np.exp(1j*np.pi*meta['frequency_hz']*meta['solver_dt_s']);num=r[k,2]-50*r[k,3]*phase
            dnum=dr[2]-50*dr[3]*phase;spnum=ds[2]-50*ds[3]*phase
            incident=integral(t,data['y'],meta['frequency_hz']);A=incident[0]+50*incident[1]*phase
            dincident=integral(t,data['dy'],meta['frequency_hz']);dA=dincident[0]+50*dincident[1]*phase
            Vm=num/z/A;dVm=(dnum/z+spnum/z**2)/A-Vm*dA/A
        elif meta['case']==2:
            incident=integral(t,data['y'],meta['frequency_hz']);A=incident[0]+50*incident[1]
            Vm=(r[k,0]-50*r[k,1])/z/A
            dVm=((dr[0]-50*dr[1])/z+(ds[0]-50*ds[1])/z**2)/A
            dA=(integral(data.get('plus_t',t),data['plus'],meta['frequency_hz'])-integral(data.get('minus_t',t),data['minus'],meta['frequency_hz']))/(2*meta['h'])
            dVm-=Vm*(dA[0]+50*dA[1])/A
        else:
            scale=complex(*meta['trace_scale']);Vm=np.conj(r[k,0]/z)*scale
            dVm=np.conj(dr[0]/z+ds[0]/z**2)*scale
        Ds.append(float(abs(Vm)/abs(H)));Dgs.append(float(abs(dVm)/abs(g)))
    ad=abs(fits[1]['alpha_per_s']/fits[0]['alpha_per_s']-1)
    gd=abs(Dgs[1]-Dgs[0])/max(Dgs)
    rec=dict(windows=fits,same_data_check=check,alpha_check=ad<=.0025,alpha_relative_difference=ad,D=Ds,D_g=Dgs,D_g_relative_difference=gd,D_g_check=gd<=.1,formulas=FORMULAS)
    write(out/'identification.json',rec)
    return rec


def main():
    """Analyze a case's normalized reference after acquisition comparator passes."""
    p=argparse.ArgumentParser();p.add_argument('case_dir',type=Path);a=p.parse_args();out=a.case_dir
    meta=json.loads((out/'meta.json').read_text());data=dict(np.load(out/'reference.npz'))
    if not meta['comparator']['passed']:
        write(out/'stopped.json',dict(reason='comparator check',comparator=meta['comparator']));return
    if meta['case']==2:
        native=list(meta['reference_native'].values())
        for stop in meta.get('stops',[]):native.extend(stop['native_runs'])
        for rec in native:
            rec['energy_trace']=openems_energy(Path(rec['log']).read_text())
            rec['print_step_intervals']=np.diff([sample['step'] for sample in rec['energy_trace']])
        write(out/'meta.json',meta)
    started=time.monotonic();ident=identify(data,meta,out)
    if not (ident['alpha_check'] and ident['same_data_check']['passed']):
        write(out/'stopped.json',dict(reason='alpha identification check',identification=ident));return
    alpha=ident['windows'][0]['alpha_per_s'];meta['alpha_per_s']=alpha
    H=response(data,meta)
    if meta['case']==1:g=response(data,meta,tangent=True)
    else:
        dp=dict(t=data.get('plus_t',data['t']),y=data['plus']);dm=dict(t=data.get('minus_t',data['t']),y=data['minus'])
        g=(response(dp,meta)-response(dm,meta))/(2*meta['h'])
    stops=meta.get('stops',[])
    if meta['case']==1:
        for db in (-30,-40,-50,-60):
            hit=energy_stop(data['energy_t'],data['energy'],db,meta['source_end_s'])
            stops.append(dict(criterion=f'energy {db} dB',event=hit))
        hit,tr=field_stop(data['t'],data['y'][:,2],10/meta['frequency_hz'],1e-4,meta['source_end_s'])
        np.savez(out/'port_criterion_trace.npz',trace=tr)
        stops.append(dict(criterion='port signal',event=hit))
        for label,freqs in [('near mode',np.linspace(meta['frequency_hz']-10*alpha/(2*np.pi),meta['frequency_hz']+10*alpha/(2*np.pi),801)),('band',np.linspace(5.5e9,10.5e9,251))]:
            hit,tr=dft_stop(data['t'],data['y'][:,2:]*[1,50],freqs,1e-11,meta['source_end_s'])
            np.savez(out/('dft_'+label.replace(' ','_')+'.npz'),trace=tr,frequencies_hz=freqs)
            stops.append(dict(criterion='DFT '+label,event=hit))
    rows=[]
    def measure(T):
        ht=response(data,meta,T)
        if meta['case']==1:gt=response(data,meta,T,True)
        else:gt=(response(dict(t=data.get('plus_t',data['t']),y=data['plus']),meta,T)-response(dict(t=data.get('minus_t',data['t']),y=data['minus']),meta,T))/(2*meta['h'])
        x=alpha*T;error=float(abs(gt-g)/abs(g));estimate=float((1+x)*np.exp(-x))
        return dict(time_s=T,alpha_T=x,magnitude_error_db=float(abs(20*np.log10(abs(ht)/abs(H)))),epsilon_g=error,estimate=estimate,gradient=gt)
    for stop in stops:
        row=dict(criterion=stop['criterion'])
        if stop['event'] is None:row['status']='no stop in record';rows.append(row);continue
        event=stop['event'];row.update(measure(event['time_s']));row.update(event=event,D=ident['D'][0],D_g=ident['D_g'][0],floor=meta['floor'])
        if 'common_epsilon_g' in stop:row['epsilon_g']=stop['common_epsilon_g']
        row.update(classification(row['epsilon_g'],row['estimate'],meta['floor'],ident['D_g'][0],ident['D_g_check']))
        if row['criterion'].startswith('energy'):
            row['w']=energy_share(data['energy_t'],data['energy'],alpha,meta['source_end_s'],event['reference'])
        elif row['criterion']=='port signal':
            fit=ident['windows'][0];r=fit['r0'][fit['k'],2];s=fit['s'][fit['k']]
            row['w']=float(abs(r*np.exp(s*meta['source_end_s']))**2/event['reference'])
        else:row['w']='no share for DFT rule' if 'DFT' in row['criterion'] else stop.get('w','cannot judge')
        row.update({k:v for k,v in stop.items() if k not in ('criterion','event')});rows.append(row)
    curve=[measure(float(x/alpha)) for x in np.linspace(.5,min(14,alpha*data['t'][-1]),161)]
    counts={s:sum(r.get('status')==s for r in rows) for s in ('resolved holding','resolved failing','unresolved','not judged')}
    write(out/'analysis.json',dict(case=meta['case'],identification=ident,stops=rows,curve=curve,counts=counts,formulas=FORMULAS,wall_s=time.monotonic()-started,peak_memory_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    with (out/'stops.csv').open('w') as f:
        fields=['criterion','alpha_T','magnitude_error_db','epsilon_g','estimate','floor','D','D_g','status','verdict'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    print('N1_ANALYSIS_COMPLETE',meta['case'],counts,flush=True)


if __name__=='__main__':main()
