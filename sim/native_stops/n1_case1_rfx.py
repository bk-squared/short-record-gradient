"""N-1 case 1: frozen round-23 filter and native forward-mode tangent."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
from n1_analyse import write


def main():
    """Check the stored start-design pole before recording the long tangent."""
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import jax
    import jax.numpy as jnp
    import rfx
    from r23_dl1 import build
    from r23_dl1_common import identify_mode,energy_capture
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    jax.config.update('jax_enable_x64',False)
    start=time.monotonic();scene=build(.0005);sim,info,box,mapping,layouts,_=scene
    dt=info['dt_s'];theta=jnp.full(16,2.2,jnp.float32);bins=np.array([6084091396.610092],np.float32)
    pilot=sim.forward(design_box=box,design_eps_override=theta[jnp.asarray(mapping)],n_steps=int(np.ceil(48e-9/dt)),port_s11_freqs=bins,checkpoint=False)
    raw=np.asarray(jax.block_until_ready(pilot.time_series));mode=identify_mode(raw[:,-3:],dt,6084091396.610092)
    comparator=dict(Q=mode['Q'],stored_Q=2492.1997,Q_relative=abs(mode['Q']/2492.1997-1),frequency_hz=mode['f_hz'],stored_frequency_hz=6084091396.610092,frequency_difference_hz=mode['f_hz']-6084091396.610092,frequency_bar_hz=.5*1220626.795775488)
    comparator['passed']=comparator['Q_relative']<=.01 and abs(comparator['frequency_difference_hz'])<=comparator['frequency_bar_hz']
    write(a.out/'comparator.json',comparator)
    if not comparator['passed']:
        write(a.out/'stopped.json',dict(reason='comparator check',comparator=comparator));return
    n=2256822
    def forward(th):
        with energy_capture(8) as energies:
            result=sim.forward(design_box=box,design_eps_override=th[jnp.asarray(mapping)],n_steps=n,port_s11_freqs=bins,checkpoint=False)
        return result.time_series,energies[0]
    fun=jax.jit(lambda th:jax.jvp(forward,(th,),(th/4,)))
    before=time.monotonic();primal,tangent=jax.block_until_ready(fun(theta));wall=time.monotonic()-before
    raw,energy=map(np.asarray,primal);draw=np.asarray(tangent[0]);grid=sim._build_nonuniform_grid()
    def channels(z):
        vi=[]
        for lo,hi,names in layouts:
            nc=len(names)-4;x=z[:,lo:hi].astype(float)
            v=-np.sum(x[:,:nc],axis=1)*float(grid.dz[0]);i=(x[:,nc]-x[:,nc+1])*float(grid.dy_arr[0])-(x[:,nc+2]-x[:,nc+3])*float(grid.dx_arr[0])
            vi.extend([v,i])
        return np.stack(vi,axis=1)
    y=channels(raw);dy=channels(draw)
    assert np.isfinite(y).all() and np.isfinite(dy).all() and np.isfinite(energy).all()
    import e4_scene as es
    pulse=es.make_pulse();te=float(pulse.t0+pulse.cutoff*pulse.tau)
    meta=dict(case=1,comparator=comparator,frequency_hz=mode['f_hz'],alpha0_per_s=mode['alpha_per_s'],source_end_s=te,solver_dt_s=dt,floor=0.,tangent='JVP seed theta/4 as r24c_replay; tied ln epsilon direction divided by four',g_ref=[0.,0.],scene=info,realized_grid=dict(shape=list(grid.shape) if hasattr(grid,'shape') else [len(grid.dx_arr),len(grid.dy_arr),len(grid.dz)]),steps=n,solve_s=wall,wall_s=time.monotonic()-start,peak_memory_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device_memory=jax.devices()[0].memory_stats(),rfx_path=rfx.__file__,rfx_commit=os.environ['N1_ACQ_SHA'],versions=dict(jax=jax.__version__,numpy=np.__version__),job=os.environ['JOB_ID'])
    np.savez(a.out/'reference.npz',t=np.arange(n)*dt,y=y,dy=dy,energy_t=np.arange(len(energy))*8*dt,energy=energy[:,0],energy_same_time=energy[:,1])
    write(a.out/'meta.json',meta);print('N1_CASE1_ACQUIRED',json.dumps(comparator),wall,flush=True)


if __name__=='__main__':main()
