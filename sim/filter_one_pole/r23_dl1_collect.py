"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv,json,shutil,hashlib,datetime
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
sub=json.loads((out/'submission.json').read_text());record_root=Path(sub['record_root']);src=record_root/'results'
def rows(name):
    p=src/name
    if not p.exists():return []
    with p.open() as f:return list(csv.DictReader(f))
def read(name):
    p=src/name
    return json.loads(p.read_text()) if p.exists() else None
arms={arm:rows(f'arm_{arm}.csv') for arm in 'ABC'}
truth=rows('truth.csv');errors=rows('A_gradient_comparisons.csv');summary=read('summary.json');bound=read('step_bound.json')
# All PNGs are generated from recorded tables; no interpolation of missing arms.
import os
os.environ['MPLCONFIGDIR']=str(out/'mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4.8))
for arm,rr in arms.items():
    if rr:ax.plot([int(r['iteration']) for r in rr],[float(r['f_minus_target_linewidths']) for r in rr],label=(arm+' diagnostic (0 updates)' if arm=='C' and (src/'C_status.json').exists() and len(rr)==1 else arm),marker='o' if len(rr)==1 else None)
    else:ax.plot([],[],label=f'{arm}: no iteration rows')
    final=next((r for r in truth if r['label']==arm+'_final'),None)
    if final:ax.scatter([80],[float(final['f_minus_target_linewidths'])],marker='x')
ax.axhline(0,color='black',lw=.7);ax.axhspan(-.5,.5,color='gray',alpha=.12)
ax.set(xlabel='Iteration (80 = final design)',ylabel='(TM110 − target) / start linewidth',title='DL1 attempt 2 — recorded trajectory');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'frequency_trajectory.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
if errors:
    ix=[int(r['iteration']) for r in errors];ax.plot(ix,[float(r['relative_gradient_error']) for r in errors],label='Measured relative gradient error')
    ax.plot(ix,[float(r['estimate']) for r in errors],'--',label=r'$(1+\alpha T)e^{-\alpha T}$')
    qualifying=[r for r in errors if r['qualifies']=='True']
    ax.scatter([int(r['iteration']) for r in qualifying],[float(r['relative_gradient_error']) for r in qualifying],s=12,label='Qualifying iterations')
    ax.legend()
ax.set(xlabel='Iteration',ylabel='Relative gradient error',title='Arm A — same-design long-record comparison');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'A_gradient_error.png',dpi=180);plt.close(fig)
mesh=[r for r in truth if '_final' in r['label']]
if mesh:
    with (out/'final_meshes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(mesh[0]));w.writeheader();w.writerows(mesh)
if summary:
    quantities=[]
    def quantity(prediction,name,value,band):quantities.append(dict(prediction=prediction,quantity=name,measured=value,declared_band=band))
    quantity("P1'",'abs final A-B / linewidth',summary['P1_prime']['raw_abs_A_B_linewidths'],'<=0.5')
    p2=summary['P2']
    for key in ['B_offset_linewidths','C_offset_linewidths']:quantity('P2',key,p2[key],'absolute value <=0.5')
    quantity('P2','B_C_separation_linewidths',p2['B_C_separation_linewidths'],'<=0.5')
    quantity('P2','J_B_minus_C_db',p2['J_B_minus_C_db'],'<=0.1 dB')
    quantity('P3','median iteration solve C/B',summary['P3']['median_C_over_B'],'<=1/3')
    quantity('P4','qualifying error median',summary['P4']['median'],'[0.10,0.41]')
    for iteration,error in zip(summary['P4']['qualifying_iterations'],summary['P4']['qualifying_errors']):quantity('P4',f'qualifying iteration {iteration} error',error,'[0.05,0.5]; named single-iteration falsifier >1')
    for arm,value in bound['max_abs_delta_linewidths'].items():quantity('Step bound',f'{arm} max abs delta / linewidth',value,'<=0.30')
    with (out/'declared_bands.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(quantities[0]));w.writeheader();w.writerows(quantities)

print('COLLECTED', {k:len(v) for k,v in arms.items()},'truths',len(truth),'summary',bool(summary))
