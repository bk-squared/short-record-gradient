"""Fixed Round 6 gates and single-channel numpy E1/E3prime value completion.

Only Meep-generated traces are analyzed; no rfx FDTD, JAX or derivative solver.
The explicitly requested lane value map is imported unchanged. Physical SI time
makes the lane's existing f_max=4GHz decimation setting meaningful. Guard=.9,
as the E3prime value path. No rank/window/frequency tuning after measurements.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from pathlib import Path
import sys
import numpy as np
from round5_common import dft
import e1_completion as ec
ec.NYQUIST_GUARD=.9
C0=299792458.;UNIT=1e-3;TIME_UNIT=UNIT/C0
COMPLETION_RUNGS=(.1,.2,.3,.5,.75,1)

def detuning(f0,fp,fm,alpha):
 return dict(plus=float(2*np.pi*abs(fp-f0)/alpha),minus=float(2*np.pi*abs(fm-f0)/alpha),maximum=float(2*np.pi*max(abs(fp-f0),abs(fm-f0))/alpha))

def selection_gate(detune,g,gsmall):
 difference=float(abs(g-gsmall)/abs(gsmall))
 return dict(detuning_pass=bool(detune['maximum']<=.02),noise_relative=difference,noise_pass=bool(difference<=.01),eligible=bool(detune['maximum']<=.02 and difference<=.01))

def trace_spectrum(trace,f_hz,T_s=None):
 return dft(trace[:,0].real*TIME_UNIT,trace[:,1],[f_hz],T_s,sign=1)[0]

def complete_trace(trace,f_hz,T_s):
 t=trace[:,0].real*TIME_UNIT;y=trace[:,1];dt=float(np.median(np.diff(t)));n=int(np.searchsorted(t,T_s,side='right'));start=int(round(n/2))
 if n<20:raise RuntimeError('too few prefix samples')
 if np.max(abs(y.imag))>1e-14:raise RuntimeError('expected saved real time-domain field')
 yy=y[:n].real[:,None];np.testing.assert_allclose(np.diff(t),dt,rtol=1e-7,atol=1e-20)
 model=ec.identify(yy,dt,start,n)
 # E1 uses exp(-i*w*t); Meep uses exp(+i*w*t). Retain the saved first-sample phase.
 value=ec.complete_dft(yy,dt,np.array([-f_hz]),model.s,model.c,model.n_ref)[0,0]*np.exp(2j*np.pi*f_hz*t[0])
 plain=trace_spectrum(trace,f_hz,T_s)
 residual=float(np.linalg.norm(model.predict(np.arange(start,n))[:,0]-yy[start:,0])/np.linalg.norm(yy[start:,0]))
 info=dict(n_record=n,n_start=start,n_stop=n,actual_last_s=float(t[n-1]),fit_start_s=float(t[start]),time_origin_s=float(t[0]),dt_s=dt,poles=len(model.s),factors=model.factors,D=model.D,guard=model.notes,relative_fit_residual=residual,f_max_hz=ec.F_MAX_DECIMATION_HZ)
 return value,plain,info

def completion_rows(q,traces,h,f_hz,tau_s,pulse_end_meep,versions):
 floor_s=pulse_end_meep*TIME_UNIT+3e-9;refs=[trace_spectrum(t,f_hz) for t in traces];gref=(refs[1]-refs[2])/(2*h);rows=[];fits=[];cache={}
 for multiple in COMPLETION_RUNGS:
  requested=multiple*tau_s;T=max(requested,floor_s)
  if T not in cache:
   vals=[complete_trace(t,f_hz,T) for t in traces];cache[T]=vals
  vals=cache[T];Ec,Ep,Em=[v[0] for v in vals];Eplain,Pp,Pm=[v[1] for v in vals];gc=(Ep-Em)/(2*h);gp=(Pp-Pm)/(2*h)
  cv=float(abs(abs(Ec)-abs(refs[0]))/abs(refs[0]));pv=float(abs(abs(Eplain)-abs(refs[0]))/abs(refs[0]));cg=float(abs(gc-gref)/abs(gref));pg=float(abs(gp-gref)/abs(gref))
  rows.append(dict(q_d=q,requested_tau_multiple=multiple,requested_T_s=requested,T_s=T,tau_s=tau_s,actual_tau_multiple=T/tau_s,pulse_end_s=pulse_end_meep*TIME_UNIT,T_floor_s=floor_s,frequency_hz=f_hz,h=h,completed_absE_error=cv,completed_complexE_error=float(abs(Ec-refs[0])/abs(refs[0])),completed_gradient_error=cg,plain_absE_error=pv,plain_complexE_error=float(abs(Eplain-refs[0])/abs(refs[0])),plain_gradient_error=pg,completed_gradient_re=float(gc.real),completed_gradient_im=float(gc.imag),reference_gradient_re=float(gref.real),reference_gradient_im=float(gref.imag),at_or_below_tau=bool(T<=tau_s),completed_both_within_1percent=bool(cv<=.01 and cg<=.01),plain_value_misses_10percent=bool(pv>.1),plain_gradient_misses_10percent=bool(pg>.1),**versions))
  fits.append(dict(requested_tau_multiple=multiple,T_s=T,fits=[v[2] for v in vals]))
 return rows,fits,dict(E_re=float(refs[0].real),E_im=float(refs[0].imag),gradient_re=float(gref.real),gradient_im=float(gref.imag),spectrum_units='point field times seconds, sampled rectangular DFT',pulse_end_meep=pulse_end_meep,T_floor_s=floor_s,**versions)
