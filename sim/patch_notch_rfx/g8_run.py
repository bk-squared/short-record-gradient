"""G-1: current-main G2 wire patch and G3 MSL plain S21; one fixed protocol.

Float32 FDTD/JVP, ln substrate eps with conductivity fixed. Pilot identifies
passive in-band modes on [source-end+.5ns, source-end+16ns], with the public
harminv defaults. Modes below 1e-3 of the largest amplitude are excluded.
The same fixed window on the full reference freezes alpha before ladders.
Frequency bin is the minimum of the full-reference spectrum on the fixed
band; alpha comes from the closest identified pole. No model/law retuning.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,importlib.util,json,time,resource,sys,gc,traceback
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from round5_common import csvwrite,write,RUNGS
jax.config.update('jax_enable_x64',False)
p=argparse.ArgumentParser();p.add_argument('--kind',choices=['g2','g3'],required=True);p.add_argument('--main',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
from rfx import harminv
from rfx.ringdown import RingdownSpec
V=dict(jax_version=jax.__version__,numpy_version=np.__version__,rfx_main_commit=__import__('subprocess').check_output(['git','-C',str(a.main),'rev-parse','HEAD'],text=True).strip())
assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
def emit(name,d):write(a.out/name,dict(**V,**d))
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
if a.kind=='g2':
 import g8_e1_scene as scene
 scene.REPO_ROOT=a.main;scene.TUTORIAL=a.main/'examples/tutorials/patch_antenna_demo.py';band=(1e9,4e9)
else:scene=module(a.main/'tests/crossval/msl_notch_filter/test_msl_notch_filter.py','g8_msl');band=(2e9,7e9)

def build(cpml=8):
 if a.kind=='g2':
  tutorial=scene._load_tutorial();tutorial.N_CPML=cpml
  sim,info=scene.build_e1_scene();grid=sim._build_nonuniform_grid();mat=sim._assemble_materials_nu(grid,pec_sheets=[],pec_wires=[])[0]
  source_end=max(float(pe.waveform.t0+pe.waveform.cutoff*pe.waveform.tau) for pe in sim._ports)
 else:
  scene.CPML_LAYERS=cpml;sim=scene.build(127e-6);info=scene.assert_realized(sim,127e-6);grid=sim._build_grid();mat=sim._assemble_materials(grid,pec_sheets=[],pec_wires=[])[0]
  # The MSL calculator supplies its own GaussianPulse; record the same source
  # expression used by current-main sparams/msl.py, checked during acquisition.
  source_end=0.
 eps=jnp.asarray(mat.eps_r);mask=eps>1.000001
 assert np.any(np.asarray(mask))
 return sim,eps,mask,float(grid.dt),info,source_end

def acquire(label,n,freqs,cpml=8,completion=False):
 sim,e0,mask,dt,info,se=build(cpml);captured=[];source_ends=[];original=sim.forward
 if a.kind=='g3':
  def capture(**kw):
   for pe in [*sim._ports,*sim._msl_ports]:
    w=pe.waveform
    if hasattr(w,'tau'):source_ends.append(float(w.t0+w.cutoff*w.tau))
   result=original(**kw);captured.append(result.time_series);return result
  sim.forward=capture
 def solve(theta):
  eps=jnp.where(mask,e0*jnp.exp(theta),e0)
  if a.kind=='g2':
   result=sim.forward(eps_override=eps,n_steps=n,checkpoint=False,port_s11_freqs=freqs,ringdown=RingdownSpec() if completion else None)
   S=result.ringdown.s_params if completion else result.s_params
   return jnp.ravel(S),result.time_series
  result=sim.compute_msl_s_matrix(eps_override=eps,n_steps=n,freqs=jnp.asarray(freqs),enforce_passivity=False)
  return result.S[1,0,:],captured[0]
 print('START',label,'steps',n,'cpml',cpml,'completion',completion,flush=True);t=time.monotonic()
 (S,y),(g,dy)=jax.block_until_ready(jax.jvp(solve,(jnp.float32(0),),(jnp.float32(1),)))
 S,g,y,dy=map(np.asarray,(S,g,y,dy));se=max(source_ends) if source_ends else se
 np.savez(a.out/(label+'.npz'),S=S,g=g,y=y,dy=dy,freqs_hz=freqs,dt=dt)
 facts=dict(label=label,n_steps=n,dt=dt,T_s=n*dt,cpml=cpml,completion=completion,source_end_s=se,wall_s=time.monotonic()-t,shape=list(y.shape),finite=bool(all(np.all(np.isfinite(v)) for v in (S,g,y,dy))),peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device_memory=jax.devices()[0].memory_stats(),geometry=info)
 emit(label+'.json',facts);print('DONE',label,facts['wall_s'],facts['finite'],flush=True)
 del sim,e0,mask,captured;gc.collect();jax.clear_caches()
 return S,g,y,dt,se,facts

def identify(y,dt,se):
 assert se>0,'source end was not captured'
 lo=int(np.ceil((se+.5e-9)/dt));hi=min(len(y),int(np.ceil((se+16e-9)/dt)));assert hi-lo>100
 # Fixed channel: largest post-source RMS, then fixed before looking at modes.
 rms=np.sqrt(np.mean(np.asarray(y[lo:hi],float)**2,axis=0));ch=int(np.argmax(rms));m=harminv(np.asarray(y[lo:hi,ch],float),dt,*band)
 mm=[x for x in m if x.decay>0 and np.isfinite(x.decay)];assert mm,'no passive in-band mode'
 maxamp=max(x.amplitude for x in mm);mm=[x for x in mm if x.amplitude>=1e-3*maxamp]
 return [dict(x._asdict()) for x in mm],dict(window_steps=[lo,hi],channel=ch,channel_rule='largest post-source RMS',amplitude_rule='>=1e-3 of largest passive in-band mode')

start=time.monotonic();emit('environment.json',dict(devices=[str(d) for d in jax.devices()],python=sys.version,parameter='ln substrate eps_r; conductivity fixed',dimension_parameter='not run: hard rasterized PEC dimensions are not differentiable on this lane'))
# In-job bounded preflight/build/timestep smoke before any long record.
sim,e0,mask,dt,info,se=build();del sim,e0,mask
acquire('smoke',64,np.linspace(*band,5))
broad=np.linspace(*band,1001)
S,g,y,dt,se,meta=acquire('pilot',int(np.ceil(32e-9/dt)),broad)
modes,idmeta=identify(y,dt,se);slow=max(1/m['decay'] for m in modes);n16=int(np.ceil(max(16*slow,se+17e-9)/dt))
emit('reference_plan.json',dict(pilot_modes=modes,identification=idmeta,slow_tau_s=slow,n16=n16,rule='reference at least 16 slow-mode tau and includes the fixed identification window'))
S,g,y,dt,se,meta=acquire('reference_broad',n16,broad)
modes,idmeta=identify(y,dt,se);slow=max(1/m['decay'] for m in modes)
if n16*dt+dt<16*slow:raise RuntimeError('reference is shorter than 16 reference-identified slow tau; no ladder evaluated')
k=int(np.argmin(abs(S)));assert k not in (0,len(S)-1),'spectral minimum at band edge'
f0=float(broad[k]);mode=min(modes,key=lambda m:abs(m['freq']-f0));alpha=mode['decay'];tau=1/alpha;offsets=np.array([-3,-1,0,1,3] if a.kind=='g2' else [-1,0,1]);freqs=f0+offsets*alpha/(2*np.pi)
assert min(freqs)>=band[0] and max(freqs)<=band[1]
emit('frozen_bins.json',dict(frequency_hz=f0,bin_rule='minimum on 1001-point full reference band',mode=mode,modes=modes,identification=idmeta,slow_tau_s=slow,tau_s=tau,offsets=offsets,freqs_hz=freqs,band_hz=band))
Sr,gr,_,_,_,_=acquire('reference',n16,freqs)
S12,g12,_,_,_,_=acquire('witness12',int(np.ceil(12*slow/dt)),freqs)
S16,g16=Sr,gr
if n16!=int(np.ceil(16*slow/dt)):S16,g16,*_=acquire('witness16',int(np.ceil(16*slow/dt)),freqs)
vw=abs(S12-S16)/np.maximum(abs(S16),1e-30);gw=abs(g12-g16)/np.maximum(abs(g16),1e-30);floor=np.maximum(gw,64*np.finfo(np.float32).eps);reference_ok=bool(np.all(vw<.001) and np.all(gw<.001))
emit('reference_witness.json',dict(value_relative=vw,gradient_relative=gw,floor=floor,reference_ok=reference_ok,bar=.001,n_reference=n16))
Sd,gd,_,_,_,_=acquire('cpml16_reference',n16,freqs,cpml=16)
emit('absorber.json',dict(value_absolute=abs(Sd-Sr),value_relative=abs(Sd-Sr)/np.maximum(abs(Sr),1e-30),gradient_relative=abs(gd-gr)/np.maximum(abs(gr),1e-30),bar=.1,resonance_gradient_moves_more_than_bar=bool(abs(gd[len(offsets)//2]-gr[len(offsets)//2])/abs(gr[len(offsets)//2])>.1)))
rows=[]
for multiple in RUNGS:
 n=int(np.ceil(multiple*tau/dt));ST,gT,*_=acquire('plain_'+str(multiple),n,freqs);T=n*dt
 for j,off in enumerate(offsets):
  measured=float(abs(gT[j]-gr[j])/abs(gr[j]));pred=float(np.exp(-alpha*T)*abs(1+(alpha+1j*off*alpha)*T));lo,hi=(.9,1.1) if off==0 else (.5,2)
  rows.append(dict(kind=a.kind,offset_halfwidths=int(off),frequency_hz=float(freqs[j]),requested_tau_multiple=multiple,T_s=T,measured=measured,prediction=pred,ratio=measured/pred,floor=float(floor[j]),counts=bool(reference_ok and measured>=10*floor[j]),reference_ok=reference_ok,within_bar=bool(lo<=measured/pred<=hi),value_absolute=float(abs(ST[j]-Sr[j])),value_relative=float(abs(ST[j]-Sr[j])/abs(Sr[j])),**V))
 csvwrite(a.out/'law.csv',rows)
if a.kind=='g2':
 rows=[]
 for mult in (.25,.5,1,2):
  n=int(np.ceil(mult*tau/dt))
  try:
   Sc,g_completed,*_=acquire('completed_'+str(mult),n,freqs,completion=True)
   for j,off in enumerate(offsets):rows.append(dict(requested_tau_multiple=mult,T_s=n*dt,offset_halfwidths=int(off),value_db_error=float(abs(20*np.log10(abs(Sc[j])/abs(Sr[j])))),gradient_error=float(abs(g_completed[j]-gr[j])/abs(gr[j])),status='finite' if np.isfinite(Sc[j]) and np.isfinite(g_completed[j]) else 'nonfinite',error='',**V))
  except Exception as e:
   rows.append(dict(requested_tau_multiple=mult,T_s=n*dt,offset_halfwidths=0,value_db_error=None,gradient_error=None,status='refused',error=str(e),**V));emit('completion_error_'+str(mult)+'.json',dict(error=str(e),traceback=traceback.format_exc()))
  csvwrite(a.out/'completion.csv',rows)
emit('complete.json',dict(wall_s=time.monotonic()-start,peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
