"""Collect small O2 gate/ladder artifacts, verify exported metrics, and plot."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv,json,shutil
from pathlib import Path
import numpy as np
from round5_common import csvwrite,write
H=Path(__file__).resolve().parent;O=H/'round14_results'
rows=[];jobs=[];checks=[]
for kind in ['comparator','300','1000','patch']:
    sub=json.loads((O/(kind+'_submission.json')).read_text());root=Path(sub['output']);dst=O/kind;dst.mkdir(exist_ok=True)
    for p in (root/'results').glob('*.json'):shutil.copy2(p,dst/p.name)
    for p in (root/'results').glob('*.csv'):shutil.copy2(p,dst/p.name)
    for name in ['exit.json','time.txt','commit.txt','run_id.txt']:
        if (root/name).exists():shutil.copy2(root/name,dst/name)
    meta=dict(kind=kind,run_id=(root/'run_id.txt').read_text().strip(),commit=(root/'commit.txt').read_text().strip(),output=str(root),node=sub['node'],preset='base-pod',cpu=8,memory_gib=32,exit=json.loads((root/'exit.json').read_text()))
    jobs.append(meta)
    if kind=='comparator':continue
    gate=json.loads((dst/'step_gate.json').read_text()) if (dst/'step_gate.json').exists() else None
    if not gate or not gate['passed']:
        checks.append(dict(structure=kind,ladder_run=False,reason='step gate did not pass or execution failed'));continue
    rs=list(csv.DictReader((dst/'law.csv').open()));gref=complex(*gate['gradient_h'])
    for r in rs:
        x=float(r['T_over_tau']);est=(1+x)*np.exp(-x);meas=abs(complex(float(r['gradient_re']),float(r['gradient_im']))-gref)/abs(gref)
        np.testing.assert_allclose([float(r['measured']),float(r['estimate']),float(r['ratio'])],[meas,est,meas/est],rtol=1e-12)
        assert (r['counts']=='True')==(meas>=10*float(r['floor']))
    rows+=rs;checks.append(dict(structure=kind,ladder_run=True,verified_rungs=len(rs)))
if rows:csvwrite(O/'law.csv',rows)
else:(O/'law.csv').write_text('structure,T_over_tau,measured,estimate,ratio,floor,counts\n')
rfx={float(r['requested_tau_multiple']):float(r['ratio']) for r in csv.DictReader((H/'round8_results/g2/law.csv').open()) if float(r['offset_halfwidths'])==0}
comp=[]
for r in rows:
    if r['structure']=='patch':
        x=float(r['T_over_tau']);v=float(r['ratio']);comp.append(dict(T_over_tau=x,openems_ratio=v,rfx_ratio=rfx[x],difference=v-rfx[x],absolute_difference=abs(v-rfx[x]),counts=r['counts']))
if comp:csvwrite(O/'patch_vs_rfx.csv',comp)
write(O/'jobs.json',jobs);write(O/'verification.json',dict(checks=checks))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
for col,(kind,label,bar) in enumerate([('300','Cavity Qd 300',(1,1.25)),('1000','Cavity Qd 1000',(.95,1.10)),('patch','Simple Patch',(1,1.25))]):
    rr=[r for r in rows if r['structure']==('patch' if kind=='patch' else 'cavity_q'+kind)]
    if not rr:
        for ax in axs[:,col]:ax.text(.5,.5,label+'\nNot determined: gate/execution',ha='center',va='center',transform=ax.transAxes)
        continue
    x=np.array([float(r['T_over_tau']) for r in rr]);me=np.array([float(r['measured']) for r in rr]);est=np.array([float(r['estimate']) for r in rr]);ratio=me/est;counts=np.array([r['counts']=='True' for r in rr]);floor=float(rr[0]['floor'])
    ax=axs[0,col];ax.semilogy(x,me,'o-',label='Measured');ax.semilogy(x,est,'--',label='(1 + T/tau) exp(-T/tau)');ax.axhline(10*floor,color='gray',ls=':',label='10 x FD floor');ax.set(title=label,ylabel='Relative gradient error',xlabel='T / tau');ax.legend(fontsize=8)
    ax=axs[1,col];ax.plot(x,ratio,'-',color='C0');ax.plot(x[counts],ratio[counts],'o',label='Counting');ax.plot(x[~counts],ratio[~counts],'o',mfc='white',label='Not counting');ax.axhspan(*bar,color='gray',alpha=.15,label='Declared interval')
    if kind=='patch':ax.plot(x,[rfx[z] for z in x],'--',label='rfx G2')
    ax.set(xlabel='T / tau',ylabel='Measured / estimate');ax.legend(fontsize=8)
for ax in axs.flat:ax.grid(alpha=.2)
fig.savefig(O/'law.png',dpi=160);plt.close(fig)
print(jobs,checks)
