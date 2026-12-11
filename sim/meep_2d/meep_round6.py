"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,json
from pathlib import Path
import numpy as np
import xm_meep as base
from xm_round4 import run
from lm_round5 import harminv_trace,E
from round5_common import RUNGS,csvwrite,law_row,roundoff_floor
from round6_common import detuning,selection_gate,completion_rows,TIME_UNIT
V=base.VERSIONS

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['old','new'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--round4',type=Path,required=True);p.add_argument('--round5',type=Path,required=True);p.add_argument('--adjoints',type=Path,required=True);p.add_argument('--stage1',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 assert V==dict(meep_version='1.34.0',numpy_version='1.26.4');print(V,flush=True);base.source_audit(a.out)
 tutorial=json.loads((a.stage1/'tutorial.json').read_text());assert tutorial['passed'];base.write(a.out/'tutorial_provenance.json',dict(prior_log=str(a.stage1/'tutorial.log'),reproduction=tutorial))
 refs=json.loads((a.round5/'references.json').read_text())['boards']
 if a.mode=='old':
  allrows=[];boards=[]
  oldadj=json.loads((a.adjoints/'references.json').read_text())['boards']
  for q in (300,1000):
   prior=next(x for x in refs if x['q_d']==q);pole=prior['pole'];f=pole['frequency_meep'];alpha=pole['alpha_meep'];tau=TIME_UNIT/alpha
   with np.load(a.round4/f'q{q}_reference_modes.npz') as d:traces=[d[k] for k in ['trace','trace_plus','trace_minus']]
   pp,pm=[harminv_trace(t) for t in traces[1:]];delta=detuning(f,pp['frequency_meep'],pm['frequency_meep'],alpha)
   source_end=next(x for x in oldadj if x['q_d']==q)['reference']['forward_source_end']
   rows,fits,ref=completion_rows(q,traces,3e-4,f/TIME_UNIT,tau,source_end,V);allrows+=rows
   boards.append(dict(q_d=q,h=3e-4,frequency_hz=f/TIME_UNIT,tau_s=tau,detuning=delta,reference_pole=pole,plus_pole=pp,minus_pole=pm,reference=ref,source=str(a.round4/f'q{q}_reference_modes.npz'),**V))
   csvwrite(a.out/'completion.csv',allrows);base.write(a.out/f'q{q}_completion_fits.json',dict(rows=fits));base.write(a.out/'completion_references.json',dict(boards=boards));print('old board complete',q,delta,flush=True)
  return
 # Only h changes in L-Mprime. Freeze the earlier baseline alpha/frequency/trace.
 prior=next(x for x in refs if x['q_d']==3000);f=prior['pole']['frequency_meep'];alpha=prior['pole']['alpha_meep'];tau=1/alpha;cache={};attempts=[];selected=None
 def pair(h):
  key=f'{h:.12g}'
  if key not in cache:
   plus,tp=run(3000,2,f,.5+h,record=True);minus,tm=run(3000,2,f,.5-h,record=True);pp=harminv_trace(tp);pm=harminv_trace(tm);g=(E(plus)-E(minus))/(2*h)
   cache[key]=(plus,minus,tp,tm,pp,pm,g)
   np.savez(a.out/f'reference_h{key}.npz',**V,trace_plus=tp,trace_minus=tm)
   base.write(a.out/f'reference_h{key}.json',dict(h=h,plus=plus,minus=minus,plus_pole=pp,minus_pole=pm,dE_re=g.real,dE_im=g.imag))
  return cache[key]
 for h in (3e-5,1e-5,3e-6):
  plus,minus,tp,tm,pp,pm,g=pair(h);delta=detuning(f,pp['frequency_meep'],pm['frequency_meep'],alpha)
  if delta['maximum']>.02:
   attempts.append(dict(h=h,detuning=delta,detuning_pass=False,noise_relative=None,noise_pass=None,eligible=False));base.write(a.out/'selection.json',dict(attempts=attempts,selected_h=None));continue
  other=pair(h/3);gate=selection_gate(delta,g,other[-1]);attempts.append(dict(h=h,detuning=delta,**gate))
  base.write(a.out/'selection.json',dict(attempts=attempts,selected_h=h if gate['eligible'] else None,rule='largest eligible h in declared descending set; noise difference normalized by h/3 derivative'))
  print('h gate',attempts[-1],flush=True)
  if gate['eligible']:selected=h;break
 if selected is None:
  base.write(a.out/'stopped.json',dict(reason='no declared h passed detuning and float-noise gates; no L-Mprime ladder or Q3000 completion'));return
 h=selected;plus,minus,tp,tm,pp,pm,g=pair(h)
 strictp,_=run(3000,2,f,.5+h,decay=1e-13);strictm,_=run(3000,2,f,.5-h,decay=1e-13);gs=(E(strictp)-E(strictm))/(2*h);floor=max(float(abs(gs-g)/abs(g)),roundoff_floor(E(plus),E(minus),h,g))
 base.write(a.out/'reference.json',dict(q_d=3000,h=h,frequency_hz=f/TIME_UNIT,alpha_per_s=alpha/TIME_UNIT,tau_s=tau*TIME_UNIT,prior_baseline=prior,plus=plus,minus=minus,strict_plus=strictp,strict_minus=strictm,dE_re=g.real,dE_im=g.imag,floor=floor,floor_rule='same as round5: default-vs-strict FD and floating-point conditioning',unchanged='baseline alpha, frequency, resolution, material/source, ladder, reference stop rule and bar'))
 with np.load(a.round5/'q3000_reference_traces.npz') as d:tr=d['trace']
 rows,fits,cref=completion_rows(3000,[tr,tp,tm],h,f/TIME_UNIT,tau*TIME_UNIT,prior['reference']['forward_source_end'],V)
 csvwrite(a.out/'completion.csv',rows);base.write(a.out/'q3000_completion_fits.json',dict(rows=fits));base.write(a.out/'completion_references.json',dict(boards=[dict(q_d=3000,h=h,frequency_hz=f/TIME_UNIT,tau_s=tau*TIME_UNIT,detuning=attempts[-1]['detuning'],reference=cref,**V)]));print('Q3000 completion done',flush=True)
 law=[];details=[]
 for mult in RUNGS:
  T=mult*tau;rr,_=run(3000,2,f,.5,T=T);pp,_=run(3000,2,f,.5+h,T=T);mm,_=run(3000,2,f,.5-h,T=T);dg=(E(pp)-E(mm))/(2*h)
  if any(abs(x['forward_end']-T)>.250001 for x in (rr,pp,mm)):raise RuntimeError('forward cap not realized')
  law.append(law_row(3000,T*TIME_UNIT,tau*TIME_UNIT,dg,g,floor,h=h,frequency_hz=f/TIME_UNIT,forward_end_meep=rr['forward_end'],**V));details.append(dict(tau_multiple=mult,baseline=rr,plus=pp,minus=mm));csvwrite(a.out/'law.csv',law);base.write(a.out/'native_ladder.json',dict(rows=details));print('L-Mprime rung',law[-1],flush=True)
if __name__=='__main__':main()
