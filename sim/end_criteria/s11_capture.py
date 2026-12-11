"""Measurement S: add read-only port-channel saves to the existing G3 driver.

Same source commit, mesh, pulse, material, dt, reference steps and 1001 bins.
The original MSL forward and S assembly execute unchanged. Additional point
reads cover exactly the existing cropped DFT planes. Production V/I integration
is applied as a linear map to these reads; both drives and their JVPs are saved.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import inspect,json,textwrap,time,resource
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp

# Reuse the committed G8 build/configuration, without its acquisition ladder.
path=Path(__file__).with_name('g8_run.py')
exec(compile(path.read_text().split('start=time.monotonic();emit')[0],str(path),'exec'))
assert a.kind=='g3'
source=a.main/'rfx/sparams/msl.py';txt=source.read_text()
block=txt[txt.index('            # Helper: integrate V and I'):txt.index('                # N-probe least-squares wave decomposition')]
block=textwrap.dedent(block)


def add_saves(sim,frame):
    ctx=dict(frame.f_globals);ctx.update(frame.f_locals)
    grid=ctx['grid'];old=list(sim._probes);internal=set(sim._internal_probe_indices);base=len(old)
    specs=[];points=[]
    for p in sim._dft_planes:
        region=sim._dft_plane_regions[p.name];assert p.axis=='x'
        pos=[0.,0.,0.];pos[0]=p.coordinate;ix=grid.position_to_index(tuple(pos))[0]
        start=len(points)
        for jj in range(region[0],region[1]):
            for kk in range(region[2],region[3]):
                idx=(ix,jj,kk);pos=tuple((idx[k]-getattr(grid,'pad_'+c+'_lo'))*grid.dx for k,c in enumerate('xyz'))
                assert tuple(grid.position_to_index(pos))==idx
                sim.add_probe(pos,p.component);points.append(dict(index=idx,component=p.component))
        specs.append(dict(name=p.name,region=list(region),index=ix,start=start,stop=len(points)))
    sim._internal_probe_indices.update(range(base,len(sim._probes)))
    # Native V/I functions on an identity basis give their exact linear map.
    identity=np.eye(len(points));planes={}
    for sp in specs:
        r=sp['region'];planes[sp['name']]=SimpleNamespace(accumulator=jnp.asarray(identity[:,sp['start']:sp['stop']].reshape(len(points),r[1]-r[0],r[3]-r[2])))
    ctx.update(planes=planes,freqs_arr=np.zeros(len(points)),raw_3probe_dump_path=None)
    exec(compile(block,str(source)+'::saved_VI_map','exec'),ctx)
    weights=jnp.stack([v[0] for v in ctx['v_per_port']]+ctx['i_first_per_port'],axis=-1).real
    metadata=dict(points=points,planes=specs,columns=['V_port0','V_port1','I_port0','I_port1'],
        z0=[float(z) for z in ctx['z0_hj_per_port']],power_scales=[float(z) for z in ctx['power_scales']],
        dft_time_origin='first saved sample is step 1; common time shift cancels in S',
        h_correction='multiply current DFT by exp(+j*pi*f*dt)',weights=np.asarray(weights).tolist())
    return base,old,internal,weights,metadata


def acquire_saved(label,n,freqs):
    sim,e0,mask,dt,info,se=build();original=sim.forward;saved=[];metadata=[];ends=[]
    def capture(**kw):
        frame=inspect.currentframe().f_back
        base,old,internal,w,meta=add_saves(sim,frame)
        for pe in sim._msl_ports:
            wf=pe.waveform
            if hasattr(wf,'tau'):ends.append(float(wf.t0+wf.cutoff*wf.tau))
        result=original(**kw)
        for sp in meta['planes']:
            assert int(result.dft_planes[sp['name']].index)==sp['index']
        saved.append(result.time_series[:,base:]@w);metadata.append(meta)
        sim._probes=old;sim._internal_probe_indices=internal
        return result
    sim.forward=capture
    def solve(theta):
        eps=jnp.where(mask,e0*jnp.exp(theta),e0)
        result=sim.compute_msl_s_matrix(eps_override=eps,n_steps=n,freqs=jnp.asarray(freqs),enforce_passivity=False)
        return result.S[1,0,:],jnp.stack(saved)
    start=time.monotonic();print('START saved',label,n,flush=True)
    (S,y),(g,dy)=jax.block_until_ready(jax.jvp(solve,(jnp.float32(0),),(jnp.float32(1),)))
    S,y,g,dy=map(np.asarray,(S,y,g,dy));assert y.shape==(2,n,4) and np.isfinite(y).all() and np.isfinite(dy).all()
    np.savez(a.out/(label+'.npz'),S=S,g=g,y=y,dy=dy,dt=dt,freqs_hz=freqs)
    emit(label+'.json',dict(n_steps=n,dt=dt,source_end_s=max(ends),wall_s=time.monotonic()-start,geometry=info,save_metadata=metadata,
        peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device_memory=jax.devices()[0].memory_stats()))
    print('DONE saved',label,time.monotonic()-start,flush=True)
    del sim; jax.clear_caches()

# No physics/configuration changes: existing reference_broad acquisition only.
freqs=np.linspace(2e9,7e9,1001)
# Same bounded setup smoke as the original driver, before the long capture.
acquire_saved('smoke',64,np.linspace(2e9,7e9,5))
acquire_saved('reference_broad',73026,freqs)
# Patch geometry metadata only, no FDTD.
import g8_e1_scene as patch
patch.REPO_ROOT=a.main;patch.TUTORIAL=a.main/'examples/tutorials/patch_antenna_demo.py'
sim,info=patch.build_e1_scene();grid=sim._build_nonuniform_grid()
from rfx.nonuniform import _build_wp_meta
# Reconstruct the geometric integration weights, as used by the wire metadata.
cells=info['port']['predicted_cells'];mid=info['port']['predicted_mid'];i,j,k=mid
emit('patch_port_geometry.json',dict(info=info,d_par_m=[float(grid.dz[c[2]]) for c in cells],
 dual_x_m=float((grid.dx_arr[i-1]+grid.dx_arr[i])/2),dual_y_m=float((grid.dy_arr[j-1]+grid.dy_arr[j])/2)))
