"""Collect terminal G-1 jobs without refitting; preserve partial evidence."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,csv,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from round5_common import csvwrite,write
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--label',required=True);a=p.parse_args();here=Path(__file__).resolve().parent;out=here/'round8_results'/a.label;out.mkdir(parents=True,exist_ok=True)
for n in ['commit.txt','main_commit.txt','run_id.txt','exit.json','time.txt','pip_freeze.txt']:
 if (a.run/n).exists():shutil.copyfile(a.run/n,out/n)
for f in (a.run/'results').glob('*'):
 if f.suffix in ('.json','.csv'):shutil.copyfile(f,out/f.name)
if (out/'law.csv').exists():
 rawrows=list(csv.DictReader((out/'law.csv').open()))
 witness=json.loads((out/'reference_witness.json').read_text())
 # G's law bar is 0.1; its one-tenth reference threshold is 0.01.
 # The submitted harness used an unnecessarily conservative 0.001. Preserve
 
 declared_ok=all(v<.01 for k in ['value_relative','gradient_relative'] for v in witness[k])
 rows=[dict(r,harness_counts=r['counts'],harness_reference_ok=r['reference_ok'],counts=str(declared_ok and float(r['measured'])>=10*float(r['floor'])),reference_ok=str(declared_ok)) for r in rawrows]
 csvwrite(out/'declared_law.csv',rows)
 write(out/'declared_reference.json',dict(declared_bar=.01,declared_reference_ok=declared_ok,harness_bar=witness['bar'],harness_reference_ok=witness['reference_ok'],reason='G law reference: one tenth of 0.1; original conservative flags retained',measurement_or_fit_changed=False))
 offsets=sorted({int(r['offset_halfwidths']) for r in rows});fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained');summary=[]
 for off in offsets:
  rr=[r for r in rows if int(r['offset_halfwidths'])==off];x=[float(r['requested_tau_multiple']) for r in rr]
  axs[0].semilogy(x,[float(r['ratio']) for r in rr],'o-',label=f'{off:+d} halfwidth');axs[1].semilogy(x,[max(float(r['value_absolute']),1e-16) for r in rr],'o-');axs[2].semilogy(x,[max(float(r['value_relative']),1e-16) for r in rr],'o-')
  count=[r for r in rr if r['counts']=='True'];summary.append(dict(offset_halfwidths=off,counting=len(count),within=sum(r['within_bar']=='True' for r in count),outside_rungs=';'.join(r['requested_tau_multiple'] for r in count if r['within_bar']!='True'),reference_ok=rr[0]['reference_ok']))
 axs[0].axhspan(.9,1.1,color='green',alpha=.15,label='Resonance band');axs[0].axhline(.5,color='gray',ls=':');axs[0].axhline(2,color='gray',ls=':');axs[0].legend(fontsize=7)
 frozen=json.loads((out/'frozen_bins.json').read_text());ref=json.loads((out/'reference.json').read_text());source_end_tau=ref['source_end_s']/frozen['tau_s'];xmin=min(float(r['requested_tau_multiple']) for r in rows)
 if source_end_tau>xmin:
  for ax in axs:ax.axvspan(xmin,source_end_tau,color='gray',alpha=.13,label='Before source end')
 excluded=[r for r in rows if r['counts']!='True']
 if excluded:axs[0].scatter([float(r['requested_tau_multiple']) for r in excluded],[float(r['ratio']) for r in excluded],marker='x',c='black',s=32,label='Not counting',zorder=5)
 axs[0].legend(fontsize=7)
 for ax,title in zip(axs,['Gradient error / prediction','Absolute complex value error','Relative complex value error']):ax.set(xlabel='Requested T / tau',ylabel=title);ax.grid(alpha=.2)
 fig.suptitle(a.label+'; float32 FDTD/JVP; declared reference threshold 0.01');fig.savefig(out/'law.png',dpi=140);plt.close(fig);csvwrite(out/'declared_law_summary.csv',summary)
 rawsummary=[]
 for off in offsets:
  rr=[r for r in rawrows if int(r['offset_halfwidths'])==off];count=[r for r in rr if r['counts']=='True'];rawsummary.append(dict(offset_halfwidths=off,counting=len(count),within=sum(r['within_bar']=='True' for r in count),outside_rungs=';'.join(r['requested_tau_multiple'] for r in count if r['within_bar']!='True'),reference_ok=rr[0]['reference_ok']))
 csvwrite(out/'law_summary.csv',rawsummary)
if (out/'completion.csv').exists():
 rr=[r for r in csv.DictReader((out/'completion.csv').open()) if r['offset_halfwidths']=='0'];valid=[r for r in rr if r['status']=='finite'];fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
 for ax,key,bar,title in zip(axs,['value_db_error','gradient_error'],[.05,.01],['Magnitude error (dB)','Relative complex-gradient error']):
  if valid:ax.semilogy([float(r['requested_tau_multiple']) for r in valid],[max(float(r[key]),1e-16) for r in valid],'o-')
  ax.axhline(bar,color='black',ls=':');ax.set(xlabel='Requested T / tau',ylabel=title);ax.grid(alpha=.2)
 fig.suptitle(a.label+' product completion; refused/nonfinite rungs retained in CSV');fig.savefig(out/'completion.png',dpi=140);plt.close(fig)
write(out/'collection.json',dict(run=str(a.run),label=a.label))
