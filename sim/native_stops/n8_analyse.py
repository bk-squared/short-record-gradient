"""Simulation input or post-processing routine."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n8-analyse-input-1'])
import argparse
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from s11_analyse import dft, wire
from s12_port_signal_stop import window_max
from n1_analyse import energy_stop, energy_share, shares, write
from w_least_squares import energy_share_least_squares
from dft_stop import meep_rule

FORMULAS = dict(r0='c_window*exp(-s*t_window)',
 tangent='dy=sum((dr0+r0*ds*t)*exp(s*t)); t is run time',
 D='abs(r0/(j*omega-s))/abs(S_ref)',
 D_g='abs(dr0/(j*omega-s)+r0*ds/(j*omega-s)**2)/abs(g_ref)',
 normalized_residue='(rV-50*rI*exp(j*omega*dt/2))/A; A=DFT(V)+50*DFT(I)*exp(j*omega*dt/2)',
 w_signal='abs(rV0*exp(s*t_e))**2/post_source_running_block_power_max_at_stop',
 w_energy='C/running_energy_max_at_stop; ln(E)=ln(C)-2*alpha*(t-t_e)',
 epsilon_g='abs(g_T-g_ref)/abs(g_ref)', estimate='(1+alpha*T)*exp(-alpha*T)',
 Q_L='pi*f/alpha',Q_d='qd*f/9.5e9',Q_ext='1/(1/Q_L-1/Q_d)')


def fixed_tangent(t,y,dy,s):
    """Fit all held poles and t exp(s t), returning residues at the run origin."""
    t=np.asarray(t);s=np.asarray(s);tw=t[0]
    E=np.exp((t-tw)[:,None]*s)
    r=np.linalg.lstsq(E,y,rcond=None)[0]*np.exp(-s*tw)[:,None]
    M=np.column_stack((E,t[:,None]*E))
    norm=np.linalg.norm(M,axis=0)
    c=np.linalg.lstsq(M/norm,dy,rcond=None)[0]/norm[:,None]
    dr=c[:len(s)]*np.exp(-s*tw)[:,None]
    rds=c[len(s):]*np.exp(-s*tw)[:,None]
    return r,dr,rds


def signal_share(r,s,te,reference):
    """Refer the fitted V residue to source end and use the rule's own reference."""
    return float(abs(r*np.exp(s*te))**2/reference)


def worker(a):
    """Identify one window with the pinned public ringdown implementation."""
    import rfx.ringdown as rd
    from rfx.ringdown._pencil import IdentificationMemoryRefused
    y=np.load(a.worker_input,mmap_mode='r')
    _,nd=rd.decimation_plan(len(y),a.dt,a.freq_max)
    try:
        rd._check_identification_memory(len(y),(nd,y.shape[1]),bound=1.,pencil_parameter=rd.PENCIL_PARAMETER)
        needed=0
    except IdentificationMemoryRefused as e:needed=e.needed_bytes
    if needed>48*2**30:raise RuntimeError(f'identification memory {needed} exceeds 48 GiB')
    rd.IDENTIFY_MEMORY_BOUND_BYTES=48*2**30
    model=rd.identify(y,a.dt,0,len(y),freq_max=a.freq_max)
    np.savez(a.worker_output,s=model.s,c=model.c,amplitude=model.amplitude,
             needed_bytes=needed,rank=model.rank)


def identify(y,dt,te,a0,f0,out,bounds,label,full=False):
    """Use N-9's absolute-time baseband mixer in a separate interpreter."""
    lo,hi=[math.ceil((te+b/a0)/dt) for b in bounds]
    if not 0<=lo<hi<=len(y):raise RuntimeError('identification window outside record')
    centre=0. if full else f0-.2e9
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'window.npy'
        win=np.asarray(y[lo:hi],float)
        if not full:win=win*np.exp(-2j*np.pi*centre*np.arange(lo,hi)*dt)[:,None]
        np.save(path,win);del win
        env=dict(os.environ,PYTHONPATH=os.environ['N8_IDENT_PYTHONPATH'])
        target=out/(label+'.npz')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker-input',str(path),'--worker-output',str(target),'--dt',str(dt),'--freq-max',str(12e9 if full else .4e9)],env=env,check=True)
    z=dict(np.load(target));s=z['s']+2j*np.pi*centre
    candidates=np.flatnonzero((abs(s.imag/(2*np.pi)-f0)<=50e6)&(-s.real>=a0/2)&(-s.real<=2*a0))
    if not len(candidates):raise RuntimeError('cannot judge: no passive TM110 pole')
    k=int(candidates[np.argmax(z['amplitude'][candidates])])
    return dict(s=s,k=k,lo=lo,hi=hi,alpha=-s[k].real,f=s[k].imag/(2*np.pi),route='default' if full else 'baseband',needed_bytes=int(z['needed_bytes']),rank=int(z['rank']))


def stop_records(y,energy,et,dt,f,te,out,include_dft=True):
    """Replay the existing Table I rules without changing sample clocks."""
    stops=[]
    for db in (-30,-40,-50,-60):
        event=energy_stop(et,energy,db,te)
        stops.append(dict(criterion=f'energy {db}',n=None if event is None else int(round(event['time_s']/dt)),event=event))
    n,meta=window_max(y[:,0],dt,f,te,out,'port')
    rows=list(__import__('csv').DictReader((out/'envelope_port.csv').open()))
    hit=next(r for r in rows if r['is_T40']=='True')
    stops.append(dict(criterion='port signal',n=n,event=dict(reference=float(hit['running_max_power']),time_s=n*dt),meta=meta))
    if include_dft:
        raise ValueError('DFT bands require the identified alpha; use add_dft_stops')
    return stops


def add_dft_stops(stops,y,dt,f,alpha,te,out):
    """Use the Table I 801-bin near-mode and 251-bin band DFT rules."""
    for name,freqs in [('near mode',np.linspace(f-10*alpha/(2*np.pi),f+10*alpha/(2*np.pi),801)),('band',np.linspace(5.5e9,10.5e9,251))]:
        n,tr=meep_rule(y[:,:2]*[1,50],dt,freqs,1e-11,math.ceil(te/dt))
        np.savez(out/('dft_'+name.replace(' ','_')+'.npz'),trace=tr,frequencies_hz=freqs)
        stops.append(dict(criterion='DFT '+name,n=n,event=None if n is None else dict(time_s=n*dt)))


def analyse(a):
    """Check the comparator before forming the predictions' input numbers."""
    out=a.record_dir;started=time.monotonic()
    meta=json.loads((out/'reference.json').read_text());ident0=json.loads((out/'ident.json').read_text())
    qd=meta.get('qd',8402.165)
    if qd not in (8402.165,4758.567):raise ValueError('unsupported dielectric Q')
    data=dict(np.load(out/'reference.npz'));y=data['y'];dy=data['dy0'];dt=meta['dt_s'];n=len(y)
    pole=ident0['identification']['selected'];a0=pole['decay_per_s'];f0=pole['f_hz']
    te=json.loads((out/'pulse.json').read_text())['source_end_s']
    et=data['energy_time_s'];energy=data['energy'][:,0]
    stops=stop_records(y,energy,et,dt,f0,te,out,False)
    cuts={n}|{r['n'] for r in stops if r['n'] is not None}
    spectra=dft(y[:,:2],dy[:,:2],dt,np.array([f0]),cuts)
    vals={k:wire(*v,np.array([f0]),dt) for k,v in spectra.items()}
    sr,gr=[v[0] for v in vals[n]]
    for row in stops:
        if row['n'] is None:continue
        ss,gg=[v[0] for v in vals[row['n']]];x=a0*row['n']*dt
        row.update(alpha_T=x,epsilon_g=float(abs(gg-gr)/abs(gr)),magnitude_error_db=float(abs(20*np.log10(abs(ss)/abs(sr)))))
    if meta['depth_mm']==.5 and qd==8402.165:
        stored=Path(a.stored);plan=json.loads((stored/'plan.json').read_text());old=plan['identification']['selected']
        olddata=np.load(stored/'reference.npz');old_dt=plan['dt']
        oldspec=dft(olddata['y'][:,:2],olddata['dy0'][:,:2],old_dt,np.array([old['f_hz']]),{len(olddata['y'])})
        _,oldg=wire(*oldspec[len(olddata['y'])],np.array([old['f_hz']]),old_dt)
        targets={'energy -30':(1.04,.723),'energy -50':(2.86,.221),'port signal':(2.72,.245)}
        checks=[]
        for row in stops:
            if row['criterion'] not in targets:continue
            tx,eg=targets[row['criterion']]
            dx=row['alpha_T']-tx;de=row['epsilon_g']-eg
            checks.append(dict(criterion=row['criterion'],alpha_T=row['alpha_T'],target_alpha_T=tx,alpha_T_difference=dx,epsilon_g=row['epsilon_g'],target_epsilon_g=eg,epsilon_g_difference=de,passed=abs(dx)<=.005 and abs(de)<=.0005))
        comparator=dict(stops=checks,frequency_relative=abs(f0/old['f_hz']-1),Q_relative=abs(pole['Q']/old['Q']-1),gradient_relative=float(abs(gr-oldg[0])/abs(oldg[0])),g_new=gr,g_stored=oldg[0],frequency_hz=f0,alpha0_per_s=a0)
        comparator['passed']=all(r['passed'] for r in checks) and comparator['frequency_relative']<=1e-5 and comparator['Q_relative']<=2.5e-4 and comparator['gradient_relative']<=1e-3
        write(out/'comparator.json',comparator)
        print('COMPARATOR',json.dumps(json.loads((out/'comparator.json').read_text())),flush=True)
        if not comparator['passed']:
            write(out/'analysis.json',dict(status='stopped at comparator',comparator=comparator,stops=stops,formulas=FORMULAS))
            return
    fits=[identify(y,dt,te,a0,f0,out,b,'window'+str(i+1)) for i,b in enumerate(((2,8),(3,10)))]
    short=(2,2+48e-9*a0)
    full=identify(y,dt,te,a0,f0,out,short,'same_default',True)
    base=identify(y,dt,te,a0,f0,out,short,'same_baseband')
    same=dict(alpha_relative=abs(base['alpha']/full['alpha']-1),frequency_relative=abs(base['f']/full['f']-1),bounds=short)
    same['passed']=same['alpha_relative']<=1e-4 and same['frequency_relative']<=1e-6
    alpha=fits[0]['alpha'];f=fits[0]['f'];ad=abs(fits[1]['alpha']/alpha-1)
    facts=dict(alpha0_per_s=a0,alpha_per_s=[x['alpha'] for x in fits],frequency_hz=f,Q_L=np.pi*f/alpha,Q_d=qd*f/9.5e9,alpha_relative_difference=ad,same_data_check=same,record_alpha_T=alpha*n*dt)
    facts['Q_ext']=1/(1/facts['Q_L']-1/facts['Q_d'])
    write(out/'identification.json',facts)
    if ad>.0025 or not same['passed']:
        write(out/'analysis.json',dict(status='cannot judge alpha',identification=facts,formulas=FORMULAS));return
    modefits=[]
    spec=dft(y[:,:2],dy[:,:2],dt,np.array([f]),{n});c,g=spec[n];phase=np.exp(1j*np.pi*f*dt);A=c[0,0]+50*c[0,1]*phase;dA=g[0,0]+50*g[0,1]*phase
    sr,gr=[v[0] for v in wire(c,g,np.array([f]),dt)]
    for fit in fits:
        s=fit['s'];positive=s[s.imag>0];s=np.r_[positive,positive.conj()]
        lo,hi=fit['lo'],fit['hi'];tt=np.arange(lo,hi)*dt
        r,dr,rds=fixed_tangent(tt,y[lo:hi],dy[lo:hi],s)
        k=int(np.argmin(abs(s-(-fit['alpha']+2j*np.pi*fit['f']))));sm=s[k]
        num=r[k,0]-50*r[k,1]*phase;dn=dr[k,0]-50*dr[k,1]*phase;bn=rds[k,0]-50*rds[k,1]*phase
        rn=num/A;drn=dn/A-rn*dA/A;ds=bn/num
        D,Dg=shares(sm,rn,ds,drn,2*np.pi*f,sr,gr)
        modefits.append(dict(s=sm,rV0=r[k,0],r0=rn,dr0=drn,ds=ds,D=D,D_g=Dg))
    dgdiff=abs(modefits[1]['D_g']-modefits[0]['D_g'])/max(x['D_g'] for x in modefits)
    facts.update(modefits=modefits,D_g_relative_difference=dgdiff,D_g_check=dgdiff<=.1)
    stops=stop_records(y,energy,et,dt,f,te,out,False);add_dft_stops(stops,y,dt,f,alpha,te,out)
    cuts={n}|{r['n'] for r in stops if r['n'] is not None}|{min(n,round(x/(alpha*dt))) for x in np.linspace(.1,15.5,161)}
    vals={k:wire(*v,np.array([f]),dt) for k,v in dft(y[:,:2],dy[:,:2],dt,np.array([f]),cuts).items()}
    def measure(k):
        ss,gg=[v[0] for v in vals[k]];x=alpha*k*dt;eg=float(abs(gg-gr)/abs(gr));est=(1+x)*np.exp(-x)
        return dict(n=k,time_s=k*dt,alpha_T=x,epsilon_g=eg,estimate=est,ratio=eg/est,magnitude_error_db=float(abs(20*np.log10(abs(ss)/abs(sr)))))
    for row in stops:
        if row['n'] is None:row['status']='no stop';continue
        row.update(measure(row['n']),D=modefits[0]['D'],D_g=modefits[0]['D_g'] if dgdiff<=.1 else 'cannot judge')
        if row['criterion'].startswith('energy'):row['w']=energy_share(et,energy,alpha,te,row['event']['reference'])
        elif row['criterion']=='port signal':row['w']=signal_share(modefits[0]['rV0'],modefits[0]['s'],te,row['event']['reference'])
        else:row['w']='not defined for DFT rule'
    record=dict(status='complete',qd=qd,depth_mm=meta['depth_mm'],identification=facts,stops=stops,curve=[measure(k) for k in sorted(cuts)],formulas=FORMULAS,wall_s=time.monotonic()-started,peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write(out/'analysis.json',record)
    print('N8_ANALYSIS_COMPLETE',meta['depth_mm'],flush=True)


def main():
    """Dispatch acquisition analysis or the isolated identifier."""
    p=argparse.ArgumentParser();p.add_argument('--record-dir',type=Path);p.add_argument('--stored',default=_public_input('n8-analyse-input-1'))
    p.add_argument('--worker-input');p.add_argument('--worker-output');p.add_argument('--dt',type=float);p.add_argument('--freq-max',type=float)
    a=p.parse_args()
    if a.worker_input:worker(a)
    else:analyse(a)


if __name__=='__main__':main()
