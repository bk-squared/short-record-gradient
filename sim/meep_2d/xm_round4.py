"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from autograd import numpy as npa
from scipy.optimize import linear_sum_assignment
import meep as mp
import meep.adjoint as mpa
import xm_meep as base
from theory import complex_tails

H=3e-4;RUNGS=(1,2,3,4,5,6,8);VERSIONS=base.VERSIONS

def write(path,rec):base.write(path,rec)
def csvwrite(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(q,res,freq,theta,*,gradient=False,T=None,decay=1e-11,minimum=0,record=False):
 start=time.monotonic();sim,region=base.build(q,res,theta);samples=[]
 def sample(sim):samples.append((sim.meep_time(),sim.get_field_point(mp.Ez,base.MON)))
 field=mpa.FourierFields(sim,mp.Volume(center=base.MON,size=mp.Vector3()),mp.Ez)
 kwargs=dict(decay_by=decay,minimum_run_time=minimum,step_funcs=[mp.at_every(1,sample)] if record else [])
 if T is not None:kwargs.update(decay_by=1e-30,minimum_run_time=T,maximum_run_time=T)
 opt=mpa.OptimizationProblem(simulation=sim,objective_functions=lambda e:npa.sum(npa.abs(e)**2),objective_arguments=[field],design_regions=[region],frequencies=[freq],**kwargs)
 val,_=opt([np.full(13*12,theta)],need_gradient=False);E=complex(np.asarray(opt.results_list[0]).squeeze())
 rec=dict(theta=theta,J=float(np.asarray(val).squeeze()),E_re=E.real,E_im=E.imag,forward_end=float(sim.meep_time()),forward_source_end=float(sim.fields.last_source_time()),requested_T=T,decay_by=kwargs['decay_by'])
 np.testing.assert_allclose(rec['J'],abs(E)**2,rtol=1e-10)
 trace=np.asarray(samples,complex)
 if record:
  energy=abs(trace[:,1])**2;late=trace[:,0].real>=trace[-1,0].real-5/freq
  rec['late_energy_over_peak']=float(energy[late].max()/energy.max())
  if T is None and rec['late_energy_over_peak']>=1e-8:raise RuntimeError('reference energy guard')
 if gradient:
  opt.step_funcs=[];_,g=opt(need_value=False,need_gradient=True);rec['adjoint']=float(np.asarray(g).sum());rec['adjoint_end']=float(sim.meep_time());rec['adjoint_source_end']=float(sim.fields.last_source_time())
 rec['wall_s']=time.monotonic()-start;sim.reset_meep();return rec,trace

def pole_fit(trace,E,freq,t0,R):
 t=trace[:,0].real;y=trace[:,1];mask=(t>=t0)&(t<=R);tfit=t[mask];v=y[mask];dt=float(np.median(np.diff(tfit)))
 # Same Meep/Harminv controls as mp.Harminv, directly on the retained window.
 f=base.analytic()*base.UNIT/base.C0;har=mp.Harminv(mp.Ez,base.MON,f,.35*f)
 bands=mp.py_do_harminv(v.tolist(),dt,har.fcen-har.df/2,har.fcen+har.df/2,100,har.spectral_density,har.Q_thresh,har.rel_err_thresh,har.err_thresh,har.rel_amp_thresh,har.amp_thresh)
 modes=sorted([b for b in bands if b[0].real>0 and b[0].imag<0],key=lambda b:b[0].real)
 if not modes:raise RuntimeError('reference Harminv found no passive mode')
 sp=np.array([2*np.pi*(b[0].imag-1j*b[0].real) for b in modes]);s=np.r_[sp,sp.conj()]
 # Residues are referred to fixed baseline t0, including perturbed fits.
 mat=np.exp((tfit-t0)[:,None]*s[None,:]);c=np.linalg.lstsq(mat,v,rcond=None)[0]
 residual=float(np.linalg.norm(mat@c-v)/np.linalg.norm(v))
 raw=np.trapz(y*np.exp(2j*np.pi*freq*t),t);scale=E/raw;c=c*scale
 return s,c,dict(window_start=t0,window_end=R,positive_mode_count=len(sp),relative_trace_fit_residual=residual,DFT_scale_re=scale.real,DFT_scale_im=scale.imag,harminv_modes=[dict(frequency=float(b[0].real),decay=float(b[0].imag),amplitude_re=float(b[1].real),amplitude_im=float(b[1].imag)) for b in modes])

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 prior=json.loads((a.prior/'xm_reference.json').read_text());tutorial=json.loads((a.prior/'tutorial.json').read_text());assert tutorial['passed'] and all(tutorial[k]==v for k,v in VERSIONS.items())
 write(a.out/'tutorial_provenance.json',dict(prior_log=str(a.prior/'tutorial.log'),reproduction=tutorial));base.source_audit(a.out)
 diag=[];q=300;bp=prior['boards'][0]['reference_pole'];fr=bp['harminv_hz']*base.UNIT/base.C0;alpha=1/bp['tau_meep_time']
 r4=base.identify(300,4,.5)
 for name,res,f in [('a_averaging_false',2,fr),('b_resolution_4',4,r4['harminv_hz']*base.UNIT/base.C0),('c_half_linewidth',2,fr+alpha/(2*np.pi))]:
  ref,_=run(q,res,f,.5,gradient=True);plus,_=run(q,res,f,.5+H);minus,_=run(q,res,f,.5-H);fd=(plus['J']-minus['J'])/(2*H)
  diag.append(dict(variant=name,resolution=res,do_averaging=False,frequency_hz=f*base.C0/base.UNIT,h=H,adjoint=ref['adjoint'],FD=fd,relative_difference=abs(fd-ref['adjoint'])/abs(ref['adjoint']),below_one_percent=bool(abs(fd-ref['adjoint'])/abs(ref['adjoint'])<.01),meep_version=mp.__version__,numpy_version=np.__version__))
  csvwrite(a.out/'comparator.csv',diag);write(a.out/'comparator.json',dict(rows=diag,resolution4_pole=r4));print('comparator',diag[-1],flush=True)
 allrows=[];boards=[]
 for q in (300,1000):
  old=next(b for b in prior['boards'] if b['q_d']==q);freq=old['objectives']['off']['frequency_hz']*base.UNIT/base.C0
  ref,trace=run(q,2,freq,.5,gradient=True,record=True);R=trace[-1,0].real;t0=trace[len(trace)//2,0].real
  plus,tp=run(q,2,freq,.5+H,minimum=R,record=True);minus,tm=run(q,2,freq,.5-H,minimum=R,record=True)
  E=complex(ref['E_re'],ref['E_im']);Ep=complex(plus['E_re'],plus['E_im']);Em=complex(minus['E_re'],minus['E_im']);dE=(Ep-Em)/(2*H)
  s,c,fit=pole_fit(trace,E,freq,t0,R);sp,cp,fitp=pole_fit(tp,Ep,freq,t0,R);sm,cm,fitm=pole_fit(tm,Em,freq,t0,R)
  assert len(s)==len(sp)==len(sm)
  _,ip=linear_sum_assignment(abs(s[:,None]-sp[None,:]));_,im=linear_sum_assignment(abs(s[:,None]-sm[None,:]));ds=(sp[ip]-sm[im])/(2*H);dc=(cp[ip]-cm[im])/(2*H)
  k=int(np.argmin(abs(-s.imag/(2*np.pi)-old['reference_pole']['harminv_hz']*base.UNIT/base.C0)));tau=-1/s[k].real
  strict,_=run(q,2,freq,.5,gradient=True,decay=1e-13)
  vf=abs(strict['J']-ref['J'])/abs(ref['J']);gf=abs(strict['adjoint']-ref['adjoint'])/abs(ref['adjoint'])
  board=dict(q_d=q,frequency_hz=freq*base.C0/base.UNIT,tau_meep=tau,tau_s=tau*base.UNIT/base.C0,reference=ref,strict_floor_reference=strict,reference_FD=(plus['J']-minus['J'])/(2*H),value_floor=vf,gradient_floor=gf,fit=fit,fit_plus=fitp,fit_minus=fitm)
  boards.append(board);write(a.out/'references.json',dict(boards=boards))
  np.savez(a.out/f'q{q}_reference_modes.npz',**VERSIONS,s=s,c=c,ds=ds,dc=dc,time_origin=t0,reference_E=E,reference_dE=dE,trace=trace,trace_plus=tp,trace_minus=tm)
  for mult in RUNGS:
   T=mult*tau;rr,_=run(q,2,freq,.5,gradient=True,T=T);pp,_=run(q,2,freq,.5+H,T=T);mm,_=run(q,2,freq,.5-H,T=T);fd=(pp['J']-mm['J'])/(2*H)
   # Use actual forward stop in prediction (native strict > T stopping).
   tail,dtail=complex_tails(np.array([-2*np.pi*freq]),rr['forward_end'],s,c[:,None],ds,dc[:,None],time_origin=t0);tail=tail[0,0];dtail=dtail[0,0]
   Et=E-tail;dEt=dE-dtail;Jt=abs(Et)**2;gt=2*np.real(Et.conjugate()*dEt);gref_formula=2*np.real(E.conjugate()*dE)
   pv=abs(Jt-ref['J'])/abs(ref['J']);pg=abs(gt-gref_formula)/abs(ref['adjoint']);ev=abs(rr['J']-ref['J'])/abs(ref['J']);eg=abs(rr['adjoint']-ref['adjoint'])/abs(ref['adjoint']);ef=abs(fd-ref['adjoint'])/abs(ref['adjoint']);agree=abs(fd-rr['adjoint'])/abs(rr['adjoint'])
   allrows.append(dict(q_d=q,tau_multiple=mult,T_meep=T,T_s=T*base.UNIT/base.C0,forward_end=rr['forward_end'],adjoint_end=rr['adjoint_end'],h=H,J=rr['J'],adjoint=rr['adjoint'],FD=fd,FD_adjoint_relative=agree,value_error=ev,gradient_error=eg,FD_error_to_reference=ef,pred_v=pv,pred_g=pg,value_floor=vf,gradient_floor=gf,value_counts=bool(ev>=10*vf),gradient_counts=bool(eg>=10*gf),gradient_within_factor2=bool(.5<=pg/eg<=2),FD_adjoint_within_1percent=bool(agree<=.01),both_reference_errors_gt_5percent=bool(eg>.05 and ef>.05),gradient_over_value=eg/ev,meep_version=mp.__version__,numpy_version=np.__version__))
   csvwrite(a.out/'ladder.csv',allrows);print('rung',allrows[-1],flush=True)
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  rows=[r for r in allrows if r['q_d']==q];x=[r['tau_multiple'] for r in rows];fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
  for ax,kind,pred in zip(axs,['value','gradient'],['pred_v','pred_g']):
   ax.semilogy(x,[r[kind+'_error'] for r in rows],'o-',label='Measured');ax.semilogy(x,[r[pred] for r in rows],'s--',label='Modal prediction');ax.axhline(10*board[kind+'_floor'],color='gray',ls=':',label='10 × reference floor');ax.set(xlabel='T / tau',ylabel=kind+' relative error');ax.legend();ax.grid(alpha=.2)
  fig.suptitle(f'Meep J_off, Qd={q}, h={H}');fig.savefig(a.out/f'q{q}_Joff.png',dpi=150);plt.close(fig)
  counting=[r for r in rows if r['gradient_counts']];first=next((r for r in rows if r['value_error']<=.01),None)
  board['X_M_a']=dict(counting_rungs=len(counting),within_factor2=sum(r['gradient_within_factor2'] for r in counting))
  board['X_M_b']=dict(rungs_within_1percent=sum(r['FD_adjoint_within_1percent'] for r in rows),total_rungs=len(rows),rungs_both_errors_gt_5percent=sum(r['both_reference_errors_gt_5percent'] for r in rows))
  board['X_M_c']=dict(first_value_within_1percent_rung=None if first is None else first['tau_multiple'],gradient_over_value=None if first is None else first['gradient_over_value'])
  write(a.out/'references.json',dict(boards=boards))

if __name__=='__main__':main()
