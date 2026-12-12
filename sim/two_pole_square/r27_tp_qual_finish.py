'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import os,json,math,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',False)
import numpy as np
from r27_tp_common import write,clean
from r27_tp_scene import build
from r27_tp_measure import Measures,fit,failed
out=Path(os.environ['R27_OUT']);root=Path(os.environ['R27_ROOT'])
assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
scene=build();dt=scene[1]['dt_s'];write(out/'scene.json',scene[1])
base=json.loads((root/'qualification/base_truth.json').read_text());base['max_tau_s']=max(1/x['alpha_per_s'] for x in base['identification']['poles_within_50MHz'])
frozen=dict(status='qualification in progress',truths=[base],conditions=[],verdict='',dt_s=dt,
            coupling_two_point_rule=dict(pilot_u=.001,baseline_u=0.,target_full_split_in_linewidths=1.,rule='slope=(delta(pilot)-delta(base))/.001; u1=(alpha_bar(base)-delta(base))/slope; u0=(0.5*alpha_bar(u1)-delta(base))/slope_final',values_are_not_retuned=True))
write(out/'frozen.json',frozen)
measure=Measures(scene,out,[9.4e9,9.402e9,9.398e9]);tau=base['max_tau_s']
def checkpoint(row):
 frozen['truths'].append(row);frozen['conditions'].append(dict(truth=row['label'],**row['conditions']));write(out/'frozen.json',frozen)
 bad=failed(row['conditions'])
 if bad:
  frozen.update(status='stopped',stop_reason=row['label']+' qualification condition failed: '+', '.join(bad));write(out/'frozen.json',frozen)
  print('R27_STOP',frozen['stop_reason'],flush=True);raise SystemExit(0)

sens=measure.truth([2.201,0.],'sensitivity',tau);checkpoint(sens)
dwc=(sens['centre_hz']-base['centre_hz'])*2*np.pi/(float(np.float32(2.201))-float(np.float32(2.2)))
pilot=measure.truth([2.2,.001],'coupling_pilot',tau);checkpoint(pilot)
slope=(pilot['delta_per_s']-base['delta_per_s'])/float(np.float32(.001))
if not np.isfinite(slope) or slope<=0:raise RuntimeError('two-point ddelta/du is not positive finite; cannot choose u1 as declared')
u1=(base['alpha_mean_per_s']-base['delta_per_s'])/slope
if not 1<=2.2-abs(u1)<=2.2+abs(u1)<=10:raise RuntimeError('two-point u1 outside declared block bounds')
u1=float(np.float32(u1));coupled=measure.truth([2.2,u1],'u1',tau);checkpoint(coupled)
slope=(coupled['delta_per_s']-base['delta_per_s'])/u1;abar=coupled['alpha_mean_per_s'];tauq=1/abar;hq=abar/(2*np.pi)
u0=float(np.float32((.5*abar-base['delta_per_s'])/slope))
start=measure.truth([2.2,u0],'start',max(tau,coupled['max_tau_s']));checkpoint(start)
fc=start['centre_hz']+2*hq


for row in frozen['truths']:
 folder=root/'qualification' if row['label']=='base' else out
 with np.load(folder/(row['label']+'_truth.npz')) as a:raw=a['raw']
 p=np.array([complex(z['re'],z['im']) if isinstance(z,dict) else z for z in row['poles']])
 info,arrays=fit(raw,scene,p,fc,hq);row.update(info)
 for item,res in zip(row['identification']['poles_within_50MHz'],info['residues']):item['S21_residue']=res
 write(out/(row['label']+'_truth.json'),row);np.savez(out/(row['label']+'_fit.npz'),**arrays)
 if failed(row['conditions']):
  frozen.update(status='stopped',stop_reason=row['label']+' final-window qualification condition failed: '+', '.join(failed(row['conditions'])))
  write(out/'frozen.json',frozen);print('R27_STOP',frozen['stop_reason'],flush=True);raise SystemExit(0)
frozen.update(status='qualified',tau_q_s=tauq,HWHM_q_hz=hq,alpha_q_per_s=abar,domega_c_ds_per_s=dwc,ddelta_du_per_s=slope,
              s0=2.2,u0=u0,u1=u1,delta0_target_per_s=.5*abar,delta0_measured_per_s=start['delta_per_s'],fc_hz=fc,
              bins_hz=[fc,fc+hq,fc-hq],bins_float32_hz=np.asarray([fc,fc+hq,fc-hq],np.float32),
              s_max=.25*2*abar/abs(dwc),u_max=.25*2*abar/abs(slope),steps={a:math.ceil(k*tauq/dt) for a,k in [('A2',2),('A3',3),('A4',4),('B',6.6)]},
              optimizer=dict(beta1=.9,beta2=.999,epsilon=1e-8,updates=80,bounds=[1,10],lr='max_lr*(0.1+0.9*0.5*(1+cos(pi*i/79)))'),
              conditions=[dict(truth=x['label'],**x['conditions']) for x in frozen['truths']])
write(out/'frozen.json',frozen);print('R27_FROZEN',json.dumps(clean({k:v for k,v in frozen.items() if k!='truths'})),flush=True)
