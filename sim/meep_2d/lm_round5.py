"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,json,inspect
from pathlib import Path
import numpy as np
import meep as mp
import xm_meep as base
from xm_round4 import run
from round5_common import RUNGS,write,csvwrite,dft,law_row,roundoff_floor
H=3e-4;VERSIONS=base.VERSIONS

def harminv_trace(trace):
 t=trace[:,0].real;y=trace[:,1];mask=t>=t[-1]/2
 f=base.analytic()*base.UNIT/base.C0;har=mp.Harminv(mp.Ez,base.MON,f,.35*f)
 bands=mp.py_do_harminv(y[mask].tolist(),float(np.median(np.diff(t))),f-.175*f,f+.175*f,100,har.spectral_density,har.Q_thresh,har.rel_err_thresh,har.err_thresh,har.rel_amp_thresh,har.amp_thresh)
 modes=[b for b in bands if b[0].real>0 and b[0].imag<0]
 if not modes:raise RuntimeError('no passive reference Harminv mode')
 mode=min(modes,key=lambda b:abs(b[0].real-f));return dict(frequency_meep=float(mode[0].real),alpha_meep=float(-2*np.pi*mode[0].imag),window=[float(t[-1]/2),float(t[-1])],modes=[dict(frequency_meep=float(b[0].real),decay_meep=float(b[0].imag)) for b in modes])

def E(r):return complex(r['E_re'],r['E_im'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--stage1',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 print(VERSIONS,flush=True);assert mp.__version__=='1.34.0' and np.__version__=='1.26.4';base.source_audit(a.out)
 tutorial=json.loads((a.stage1/'tutorial.json').read_text());assert tutorial['passed'];base.write(a.out/'tutorial_provenance.json',dict(prior_log=str(a.stage1/'tutorial.log'),reproduction=tutorial))
 rows=[];boards=[]
 # Existing signed traces can be Fourier-transformed at a new frequency: their
 # recording did not depend on the off-resonance monitor frequency.
 for q in (300,1000):
  with np.load(a.prior/f'q{q}_reference_modes.npz') as z:
   assert all(str(z[k])==v for k,v in VERSIONS.items());tr,tp,tm=[z[k] for k in ('trace','trace_plus','trace_minus')]
  pole=harminv_trace(tr);f=pole['frequency_meep'];tau=1/pole['alpha_meep'];Ep=dft(tp[:,0].real,tp[:,1],[f],sign=1)[0];Em=dft(tm[:,0].real,tm[:,1],[f],sign=1)[0];g=(Ep-Em)/(2*H)
  R=min(tp[-1,0].real,tm[-1,0].real);g90=(dft(tp[:,0].real,tp[:,1],[f],.9*R,1)[0]-dft(tm[:,0].real,tm[:,1],[f],.9*R,1)[0])/(2*H)
  floor=max(float(abs(g-g90)/abs(g)),roundoff_floor(Ep,Em,H,g))
  boards.append(dict(q_d=q,route='saved signed point traces; rectangular DFT at sample spacing 1 Meep unit',source=str(a.prior/f'q{q}_reference_modes.npz'),pole=pole,floor=floor,floor_method='full FD versus common 0.9R prefix and roundoff conditioning',reference_dE_re=g.real,reference_dE_im=g.imag,reference_ends=[float(tp[-1,0].real),float(tm[-1,0].real)],**VERSIONS))
  for mult in RUNGS:
   T=mult*tau;assert T<R
   dg=(dft(tp[:,0].real,tp[:,1],[f],T,1)[0]-dft(tm[:,0].real,tm[:,1],[f],T,1)[0])/(2*H)
   rows.append(law_row(q,T*base.UNIT/base.C0,tau*base.UNIT/base.C0,dg,g,floor,route='saved_trace',frequency_hz=f*base.C0/base.UNIT,h=H,forward_end_meep=float(np.floor(T)),adjoint_J='',adjoint_end_meep='',adjoint_cap_compliant='',**VERSIONS))
  csvwrite(a.out/'law.csv',rows);base.write(a.out/'references.json',dict(boards=boards));print('saved board complete',q,flush=True)
 # Q3000 identification then uncapped reference at its fixed reference frequency.
 q=3000;initial=base.identify(q,2,.5);f=initial['harminv_hz']*base.UNIT/base.C0
 ref,tr=run(q,2,f,.5,gradient=True,record=True);pole=harminv_trace(tr);tau=1/pole['alpha_meep']
 # The reference-bin frequency is the reference Harminv value. Re-evaluate the
 # reference DFT if it differs from the preliminary calibration frequency.
 f=pole['frequency_meep'];ref,tr=run(q,2,f,.5,gradient=True,record=True)
 plus,tp=run(q,2,f,.5+H,record=True);minus,tm=run(q,2,f,.5-H,record=True)
 strictp,_=run(q,2,f,.5+H,decay=1e-13);strictm,_=run(q,2,f,.5-H,decay=1e-13)
 g=(E(plus)-E(minus))/(2*H);gs=(E(strictp)-E(strictm))/(2*H);floor=max(float(abs(gs-g)/abs(g)),roundoff_floor(E(plus),E(minus),H,g))
 board=dict(q_d=q,route='native FourierFields capped forward runs',initial_pole=initial,pole=pole,reference=ref,reference_plus=plus,reference_minus=minus,strict_plus=strictp,strict_minus=strictm,reference_dE_re=g.real,reference_dE_im=g.imag,floor=floor,floor_method='FD decay_by 1e-11 versus 1e-13 and roundoff conditioning',**VERSIONS);boards.append(board)
 np.savez(a.out/'q3000_reference_traces.npz',**VERSIONS,trace=tr,trace_plus=tp,trace_minus=tm)
 base.write(a.out/'references.json',dict(boards=boards));print('native reference complete',q,flush=True)
 details=[]
 for mult in RUNGS:
  T=mult*tau;rr,_=run(q,2,f,.5,gradient=True,T=T);pp,_=run(q,2,f,.5+H,T=T);mm,_=run(q,2,f,.5-H,T=T);dg=(E(pp)-E(mm))/(2*H)
  if any(abs(x['forward_end']-T)>.250001 for x in (rr,pp,mm)):raise RuntimeError('forward cap not realized')
  rows.append(law_row(q,T*base.UNIT/base.C0,tau*base.UNIT/base.C0,dg,g,floor,route='native_DFT',frequency_hz=f*base.C0/base.UNIT,h=H,forward_end_meep=rr['forward_end'],adjoint_J=rr['adjoint'],adjoint_end_meep=rr['adjoint_end'],adjoint_cap_compliant=bool(abs(rr['adjoint_end']-T)<=.250001),**VERSIONS))
  details.append(dict(tau_multiple=mult,baseline=rr,plus=pp,minus=mm,FD_J=(pp['J']-mm['J'])/(2*H),**VERSIONS));csvwrite(a.out/'law.csv',rows);base.write(a.out/'native_ladder.json',dict(rows=details));print('L-M rung',rows[-1],flush=True)
 base.write(a.out/'method.json',dict(time_origin='record start; requested T used in L(T)',residue_use=False,old_boards='saved signed point traces sufficient, sampled DFT not native FourierFields; no resonance adjoints saved at these rungs',q3000='forward native E central FD; J adjoint recorded, not judged',law_bar=[.9,1.1],counting='measured >=10*per-bin floor',resolution=2,h=H))
if __name__=='__main__':main()
