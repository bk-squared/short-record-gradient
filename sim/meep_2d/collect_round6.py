"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['collect-round6-record-1', 'collect-round6-record-2'])
import csv,json,shutil,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from round5_common import csvwrite,write
p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);a=p.parse_args()
here=Path(__file__).resolve().parent;out=here/'round6_results';out.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open()))
completion=[];jobs=[]
for lane,name in [('old',_public_input('collect-round6-record-1')),('new',_public_input('collect-round6-record-2'))]:
 src=a.runs/name;dst=out/lane;dst.mkdir(exist_ok=True)
 assert json.loads((src/'exit.json').read_text())['exit_code']==0
 for n in ['exit.json','commit.txt','run_id.txt','time.txt']:shutil.copyfile(src/n,dst/n)
 for f in (src/'results').iterdir():
  if f.suffix in ('.json','.csv','.txt'):shutil.copyfile(f,dst/f.name)
 completion+=read(dst/'completion.csv') if (dst/'completion.csv').exists() else []
 jobs.append(dict(lane=lane,run_id=(src/'run_id.txt').read_text().strip(),commit=(src/'commit.txt').read_text().strip(),output=str(src),meep_version='1.34.0',numpy_version='1.26.4',preset='base-pod',cpu=8,memory_limit_Gi=32,node='' if lane=='old' else ''))
csvwrite(out/'completion.csv',completion);write(out/'jobs.json',jobs)
version='Meep 1.34.0 / NumPy 1.26.4';summary=[]
for q in [300,1000,3000]:
 rr=[r for r in completion if int(r['q_d'])==q]
 if not rr:continue
 unique=sorted({r['T_s']:r for r in rr}.values(),key=lambda r:float(r['T_s']))
 fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for ax,key,title in zip(axs,['absE','gradient'],['Magnitude |E| relative error','Complex FD-gradient relative error']):
  for route,style in [('plain','o--'),('completed','s-')]:ax.semilogy([float(r['actual_tau_multiple']) for r in unique],[float(r[f'{route}_{key}_error']) for r in unique],style,label=route)
  ax.axhline(.01,color='black',ls=':',label='1%');ax.set(xlabel='Actual cutoff T / tau',ylabel=title);ax.grid(alpha=.2);ax.legend()
 fig.suptitle(f'X-M-c Qd={q}; {version}');fig.savefig(out/f'q{q}_completion.png',dpi=150,metadata={'Solver':version});plt.close(fig)
 eligible=[r for r in rr if r['completed_both_within_1percent']=='True' and r['at_or_below_tau']=='True' and r['plain_value_misses_10percent']=='True' and r['plain_gradient_misses_10percent']=='True']
 summary.append(dict(q_d=q,meep_version='1.34.0',numpy_version='1.26.4',total_requested_rungs=len(rr),unique_cutoffs=len(unique),rungs_meeting_both_bars_and_plain_misses=len(eligible),earliest_T_s=min(float(r['T_s']) for r in eligible) if eligible else ''))
csvwrite(out/'completion_summary.csv',summary)
newlaw=read(out/'new/law.csv') if (out/'new/law.csv').exists() else []
if newlaw:
 fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained');x=[float(r['tau_multiple']) for r in newlaw]
 for k,style in [('measured','o-'),('L','s--')]:axs[0].semilogy(x,[float(r[k]) for r in newlaw],style,label=k)
 axs[0].axhline(10*float(newlaw[0]['floor']),color='gray',ls=':',label='10 x reference floor');axs[0].set(ylabel='Relative complex FD error')
 axs[1].plot(x,[float(r['ratio']) for r in newlaw],'o-');axs[1].axhspan(.9,1.1,color='green',alpha=.15,label='Declared [0.9, 1.1]');axs[1].set(ylabel='Measured / L(T)')
 for ax in axs:ax.set(xlabel='T / tau');ax.grid(alpha=.2);ax.legend()
 fig.suptitle(f'L-Mprime Qd=3000, h={newlaw[0]["h"]}; {version}');fig.savefig(out/'q3000_law.png',dpi=150,metadata={'Solver':version});plt.close(fig)
oldlaw=read(here/'round5_results/meep/law.csv');oldadj=read(here/'round5_results/meep_adjoints/adjoints.csv');oldrefs=json.loads((here/'round5_results/meep/references.json').read_text())['boards'];points=[]
def point(q,route,t,T,h,error,objective,source,cap=True):
 points.append(dict(q_d=q,route=route,tau_multiple=t,T_s=T,h=h,gradient_error=error,objective=objective,source=source,cap_compliant=cap,meep_version='1.34.0',numpy_version='1.26.4'))
for r in oldlaw:point(int(r['q_d']),'plain FD Round5',float(r['tau_multiple']),float(r['T_s']),float(r['h']),float(r['measured']),'complex E','round5_results/meep/law.csv')
for r in newlaw:point(3000,'plain FD revised h',float(r['tau_multiple']),float(r['T_s']),float(r['h']),float(r['measured']),'complex E','round6_results/new/law.csv')
for r in completion:point(int(r['q_d']),'completion',float(r['actual_tau_multiple']),float(r['T_s']),float(r['h']),float(r['completed_gradient_error']),'complex E','round6_results/completion.csv')
for r in oldadj:point(int(r['q_d']),'Meep adjoint',float(r['tau_multiple']),float(r['T_s']),'',abs(float(r['adjoint_J'])-float(r['reference_adjoint_J']))/abs(float(r['reference_adjoint_J'])),'J=|E|^2','round5_results/meep_adjoints/adjoints.csv',r['adjoint_cap_compliant']=='True')
ref=next(r for r in oldrefs if r['q_d']==3000)['reference']['adjoint']
for r in oldlaw:
 if int(r['q_d'])==3000:point(3000,'Meep adjoint',float(r['tau_multiple']),float(r['T_s']),'',abs(float(r['adjoint_J'])-ref)/abs(ref),'J=|E|^2','round5_results/meep/law.csv',r['adjoint_cap_compliant']=='True')
csvwrite(out/'three_route_points.csv',points);first=[]
for q,route in sorted({(r['q_d'],r['route']) for r in points}):
 rr=sorted([r for r in points if r['q_d']==q and r['route']==route and r['gradient_error']<=.01 and r['cap_compliant']],key=lambda r:r['T_s'])
 first.append(rr[0] if rr else dict(q_d=q,route=route,tau_multiple='',T_s='',h='',gradient_error='',objective='',source='',cap_compliant='',meep_version='1.34.0',numpy_version='1.26.4'))
csvwrite(out/'three_route_first.csv',first)
write(out/'collection.json',dict(numpy_version=np.__version__,matplotlib_version=matplotlib.__version__,solver_versions=version))
print(json.dumps(first,indent=2))
