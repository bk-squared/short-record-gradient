"""G1: frozen reference poles; exact stored tangent DFT; no FDTD or refit.

Primary S11 is the H/E4 observable. V_port is supplied separately to expose
quotient effects. Reference eligibility is not waived for legacy short records.
Floor=max(12tau/full gradient witness, 64eps64); H adds saved repeat floor.
If no 16tau reference exists, ratios are diagnostic and counting is undefined.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['g1-other-modes-input-1', 'g1-other-modes-record-1', 'g1-other-modes-record-2', 'g1-other-modes-record-3'])
import argparse,json,csv,time,resource,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from t_stage2 import quotient
from round5_common import csvwrite,write,RUNGS
def spectral(y,dy,dt,f,ns):

 result={};running=np.zeros(4,complex);ns=set(ns)
 for lo in range(0,len(y),65536):
  hi=min(lo+65536,len(y));phase=np.exp(-2j*np.pi*f*dt*np.arange(lo,hi));block=np.cumsum(np.column_stack([y[lo:hi,:2],dy[lo:hi,:2]])*phase[:,None],axis=0)*dt+running
  for n in ns:
   if lo<n<=hi:result[n]=block[n-lo-1].copy()
  running=block[-1]
 return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--poles',type=Path,help='e4_poles.json from repole.py, by default beside the two record folders')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=Path(_public_input('g1-other-modes-input-1'));start=time.monotonic();allrows=[];refs=[]
    e4=Path(_public_input('g1-other-modes-record-3'))
    pole_file=a.poles or root/e4/'e4_poles.json'
    e4_poles=json.loads(pole_file.read_text())
    for name,folder in [('H1',_public_input('g1-other-modes-record-1')),('H2',_public_input('g1-other-modes-record-2'))]+[(f'E4-Q{q}',e4/f'q{q}') for q in (1000,3000)]:
     path=root/folder;ish=name.startswith('H');d=np.load(path/('reference.npz' if ish else 'e4_record.npz'))
     if ish:
      plan=json.loads((path/'plan.json').read_text());dt=plan['dt'];n=plan['reference_steps'];poles=plan['identification']['poles'];tau_slow=max(1/x['decay_per_s'] for x in poles);source=str(path/'plan.json');freqs=np.loadtxt(path/'bins_hz.txt');repeat=json.loads((path/'floor.json').read_text())['per_bin_gradient_relative'];z0=50.
     else:
      q=int(d['q_d']);dt=float(d['dt']);n=int(d['n_R']);ss=[complex(*v) for v in e4_poles[str(q)]];poles=[dict(f_hz=float(x.imag/(2*np.pi)),decay_per_s=float(-x.real)) for x in ss if 5e9<x.imag/(2*np.pi)<10.5e9 and x.real<0];tau_slow=max(1/x['decay_per_s'] for x in poles);source=str(pole_file);z0=float(d['port_z0_ohm'])
     n12=int(np.ceil(12*tau_slow/dt));eligible=n*dt+dt>=16*tau_slow
     for ip,param in enumerate(['ln_eps_r','ln_sigma']):
      y=d['y'] if ish else d[f'primal_series__theta_{ip+1}'];dy=d[f'dy{ip}'] if ish else d[f'tangent_series__theta_{ip+1}']
      for mode,target in [('TM210',9.49e9),('TM120',9.74e9)]:
       pole=min(poles,key=lambda x:abs(x['f_hz']-target));f=pole['f_hz'];tau=1/pole['decay_per_s'];assert abs(f-target)<1e8
       cuts={m:min(int(np.ceil(m*tau/dt)),n) for m in RUNGS if m*tau<=n*dt};ns=[n,*cuts.values()]+([n12] if eligible else []);spec=spectral(y,dy,dt,f,ns)
       def vals(v):
        s,g=quotient(v[:2][None,:],v[2:][None,:],z0,np.array([f]),dt);return {'s11':(s[0],g[0]),'voltage':(v[0],v[2])}
       full=vals(spec[n]);wit=vals(spec[n12]) if eligible else None
       for obs in ['s11','voltage']:
        val,g=full[obs];vw=abs(wit[obs][0]-val)/abs(val) if eligible else None;gw=abs(wit[obs][1]-g)/abs(g) if eligible else None
        repeatfloor=0.
        if ish and obs=='s11':
         k=int(np.argmin(abs(freqs-f)));assert abs(freqs[k]-f)<1;repeatfloor=float(repeat[ip][k])
        floor=max(gw,repeatfloor,64*np.finfo(float).eps) if eligible else None
        reference_ok=eligible and vw<.001 and gw<.001
        refs.append(dict(board=name,mode=mode,parameter=param,observable=obs,frequency_hz=f,alpha_per_s=1/tau,tau_s=tau,reference_duration_s=n*dt,reference_slow_tau=n*dt/tau_slow,has_16tau=eligible,value_witness=vw,gradient_witness=gw,reference_ok=reference_ok,floor=floor,pole_source=source,record=str(path),numpy_version=np.__version__))
        for mult,nc in cuts.items():
         value,grad=vals(spec[nc])[obs];error=abs(grad-g)/abs(g);x=nc*dt/tau;L=(1+x)*np.exp(-x)
         allrows.append(dict(board=name,mode=mode,parameter=param,observable=obs,requested_tau_multiple=mult,T_s=nc*dt,actual_tau_multiple=x,frequency_hz=f,alpha_per_s=1/tau,measured=float(error),L=float(L),ratio=float(error/L),floor=floor,counts=bool(error>=10*floor) if reference_ok else None,within_bar=bool(.9<=error/L<=1.1),reference_ok=reference_ok,value_error=float(abs(value-val)/abs(val)),numpy_version=np.__version__))
       print(name,param,mode,'reference tau',n*dt/tau_slow,flush=True)
     d.close()
    csvwrite(a.out/'cavity_other_modes.csv',[{k:v for k,v in row.items() if k!='numpy_version'} for row in allrows]);write(a.out/'g1_references.json',refs);summ=[]
    for name in sorted({r['board'] for r in allrows}):
     fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
     for im,mode in enumerate(['TM210','TM120']):
      for io,obs in enumerate(['s11','voltage']):
       ax=axs[im,io]
       for param in ['ln_eps_r','ln_sigma']:
        rows=[r for r in allrows if (r['board'],r['mode'],r['observable'],r['parameter'])==(name,mode,obs,param)];x=[r['actual_tau_multiple'] for r in rows];ax.semilogy(x,[r['ratio'] for r in rows],'o-',label=param)
        counted=[r for r in rows if r['counts'] is True];inside=[r for r in counted if r['within_bar']];summ.append(dict(board=name,mode=mode,observable=obs,parameter=param,reference_ok=rows[0]['reference_ok'],counting=len(counted),inside=len(inside),outside_rungs=';'.join(str(r['requested_tau_multiple']) for r in counted if not r['within_bar']),ratio_min=min(r['ratio'] for r in rows),ratio_max=max(r['ratio'] for r in rows),numpy_version=np.__version__))
       ax.axhspan(.9,1.1,color='green',alpha=.2);ax.set(title=f'{mode}, {obs}',xlabel='Actual T / mode tau',ylabel='Measured gradient error / L');ax.grid(alpha=.2);ax.legend()
     long_enough=all(r['has_16tau'] for r in refs if r['board']==name)
     fig.suptitle(f'{name} — '+('reference witness evaluated' if long_enough else 'reference shorter than 16 decay times'));fig.savefig(a.out/f'{name}_law.png',dpi=140);plt.close(fig)
    csvwrite(a.out/'g1_summary.csv',summ);write(a.out/'run.json',dict(analysis_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),wall_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,numpy_version=np.__version__,matplotlib_version=matplotlib.__version__,execution='local CPU saved-record analysis; no FDTD'))

if __name__ == '__main__':
    main()
