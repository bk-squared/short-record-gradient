"""Acquire the wire-port patch and check its manuscript comparator."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
import g8_e1_scene as scene
from round5_common import write, csvwrite, RUNGS


def mark():
    """Mark a saved acquisition checkpoint."""
    stamp = int(time.time())
    for name in ('CHECKPOINT_MARK',):
        if name in os.environ:
            p = Path(os.environ[name]); p.with_suffix('.tmp').write_text(str(stamp)); p.with_suffix('.tmp').replace(p)


def main():
    """Use public forward/JVP with the original scene, bins and pole picker."""
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    jax.config.update('jax_enable_x64',False)
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    scene.REPO_ROOT=Path(os.environ['N2_ACQUISITION']); scene.TUTORIAL=scene.REPO_ROOT/'examples/tutorials/patch_antenna_demo.py'
    started=time.monotonic()
    def build():
        sim,info=scene.build_e1_scene(); grid=sim._build_nonuniform_grid(); mat=sim._assemble_materials_nu(grid,pec_sheets=[],pec_wires=[])[0]
        eps=jnp.asarray(mat.eps_r); pulse=sim._ports[0].waveform
        return sim,info,grid,eps,pulse
    def acquire(label,n,freqs,theta=0.,tangent=True):
        path=a.out/(label+'.npz'); meta_path=a.out/(label+'.json')
        if path.exists() and meta_path.exists():
            with np.load(path) as z: data={k:z[k] for k in z.files}
            print('N2_RESUME',label,flush=True)
            if 'RESUME_MARK' in os.environ:
                p=Path(os.environ['RESUME_MARK']); p.with_suffix('.tmp').write_text(str(int(meta_path.stat().st_mtime))); p.with_suffix('.tmp').replace(p)
            return data,json.loads(meta_path.read_text())
        sim,info,grid,eps,pulse=build(); mask=eps>1.000001
        def solve(th):
            r=sim.forward(eps_override=jnp.where(mask,eps*jnp.exp(th),eps),n_steps=n,checkpoint=False,port_s11_freqs=freqs)
            return jnp.ravel(r.s_params),r.time_series
        before=time.monotonic()
        if tangent:
            (S,y),(g,dy)=jax.block_until_ready(jax.jvp(solve,(jnp.float32(theta),),(jnp.float32(1),)))
        else:
            S,y=jax.block_until_ready(solve(jnp.float32(theta))); g=jnp.zeros_like(S); dy=jnp.zeros_like(y)
        data=dict(S=np.asarray(S),g=np.asarray(g),y=np.asarray(y),dy=np.asarray(dy),freqs_hz=np.asarray(freqs),dt=float(grid.dt))
        assert all(np.isfinite(v).all() for v in data.values())
        meta=dict(n_steps=n,dt=float(grid.dt),theta=theta,tangent=tangent,source_end_s=float(pulse.t0+pulse.cutoff*pulse.tau),source_peak_s=float(pulse.t0-pulse.tau/np.sqrt(2)),source_peak_definition='positive maximum of differentiated Gaussian: t0-tau/sqrt(2)',geometry=info,wall_s=time.monotonic()-before,peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,job=os.environ['JOB_ID'])
        np.savez(path,**data); write(meta_path,meta); mark(); print('N2_SAVED',label,meta['wall_s'],flush=True)
        del sim,eps,mask; gc.collect(); jax.clear_caches()
        return data,meta
    def identify(y,dt,te):
        from rfx import harminv
        lo=int(np.ceil((te+.5e-9)/dt)); hi=min(len(y),int(np.ceil((te+16e-9)/dt)))
        ch=int(np.argmax(np.sqrt(np.mean(np.asarray(y[lo:hi],float)**2,axis=0))))
        modes=[m for m in harminv(np.asarray(y[lo:hi,ch],float),dt,1e9,4e9) if m.decay>0 and np.isfinite(m.decay)]
        largest=max(m.amplitude for m in modes); modes=[m for m in modes if m.amplitude>=1e-3*largest]
        return modes,dict(window_steps=[lo,hi],channel=ch)
    sim,info,grid,eps,pulse=build(); dt=float(grid.dt); del sim,eps
    broad=np.linspace(1e9,4e9,1001)
    acquire('smoke',64,np.linspace(1e9,4e9,5))
    pilot,pm=acquire('pilot',int(np.ceil(32e-9/dt)),broad)
    modes,_=identify(pilot['y'],dt,pm['source_end_s']); slow=max(1/m.decay for m in modes); n=int(np.ceil(max(16*slow,pm['source_end_s']+17e-9)/dt))
    ref,rm=acquire('reference_broad',n,broad); modes,idmeta=identify(ref['y'],dt,rm['source_end_s']); slow=max(1/m.decay for m in modes)
    if n*dt+dt<16*slow: raise RuntimeError('declared reference length check: shorter than 16 slow tau')
    k=int(np.argmin(abs(ref['S']))); f=float(broad[k]); mode=min(modes,key=lambda m:abs(m.freq-f)); alpha=float(mode.decay); Q=float(np.pi*mode.freq/alpha); h=.01/Q
    ref,rm=acquire('reference',n,np.array([f])); rows=[]
    for mult in RUNGS:
        nn=int(np.ceil(mult/alpha/dt)); z,_=acquire('plain_'+str(mult),nn,np.array([f])); T=nn*dt
        error=float(abs(z['g'][0]-ref['g'][0])/abs(ref['g'][0])); estimate=float((1+alpha*T)*np.exp(-alpha*T))
        rows.append(dict(T_over_tau=mult,T_s=T,measured=error,estimate=estimate,ratio=error/estimate,floor=0.))
    csvwrite(a.out/'law.csv',rows)
    import csv
    old=[x for x in csv.DictReader((Path(os.environ['N2_ROOT'])/'comparators/patch_law.csv').open()) if float(x['offset_halfwidths'])==0 and x['counts'].lower()=='true']
    differences=[dict(T_over_tau=float(x['requested_tau_multiple']),rerun=next(r['ratio'] for r in rows if r['T_over_tau']==float(x['requested_tau_multiple'])),stored=float(x['ratio'])) for x in old]
    for x in differences:x['difference']=x['rerun']-x['stored']
    comparator=dict(frequency_hz=f,stored_frequency_hz=2.458e9,frequency_difference_hz=f-2.458e9,relative_frequency_difference=abs(f/2.458e9-1),rows=differences,passed=bool(abs(f/2.458e9-1)<=.001 and all(abs(x['difference'])<=.02 for x in differences)),verdict='')
    write(a.out/'comparator.json',comparator)
    meta=dict(solver='rfx',frequency_hz=f,alpha0_per_s=alpha,Q=Q,h=h,source_end_s=rm['source_end_s'],source_peak_s=rm['source_peak_s'],source_peak_definition=rm['source_peak_definition'],dt_s=dt,reference_steps=n,identification=idmeta,geometry=rm['geometry'],comparator=comparator,job=os.environ['JOB_ID'],wall_s=time.monotonic()-started)
    write(a.out/'meta.json',meta)
    if not comparator['passed']:print('N2_STOP comparator',json.dumps(comparator),flush=True); return
    for label,th in [('plus',h),('minus',-h)]:acquire(label,n,np.array([f]),th,False)
    print('N2_RFX_ACQUIRED',json.dumps(meta),flush=True)


if __name__=='__main__':main()
