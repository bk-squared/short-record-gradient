"""Five DL1 attempt-1 designs; log-epsilon tangent; exact unpadded records.
No product edits or runtime monkeypatches. One long JVP supplies both DFT cuts.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import sys
import time
from pathlib import Path
import resource
import hashlib


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(a.source/'product'),str(_public_sim/'cavity_rfx'),str(_public_sim/'filter_one_pole'),str(_public_sim/'end_criteria')]
    import numpy as np
    import jax
    import jax.numpy as jnp
    import rfx
    from r21_dl1 import build
    from r21_common import write,identify_mode
    from r24c_spectra import analyse
    assert str(a.source/'product') in rfx.__file__
    assert (a.source/'product_commit.txt').read_text().strip()=='fdcbad700baeea99edefbf48a7af62006ca5c38e'
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    jax.config.update('jax_enable_x64',False)
    called=set()
    def profile(frame,event,arg):
        if event=='call':
            f=frame.f_code.co_filename
            if str(a.source) in f or 'r24c_' in f:called.add((f,frame.f_code.co_firstlineno,frame.f_code.co_name))
    sys.setprofile(profile)
    scene=build(.0005);sim,info,box,mapping,_,_=scene;dt=info['dt_s']
    src=a.source/'results';frozen=json.loads((src/'frozen.json').read_text());freq=np.asarray(frozen['bins_hz'],np.float32)
    designs=np.load(src/'arm_A.npz')['designs'];assert designs.shape==(80,16) and frozen['steps_A']==273555
    assert dt==9.532874347654823e-13
    n=2250752
    def f(theta):
        r=sim.forward(design_box=box,design_eps_override=theta[jnp.asarray(mapping)],n_steps=n,port_s11_freqs=freq,checkpoint=False)
        return r.s_params,r.time_series
    fn=jax.jit(lambda t:jax.jvp(f,(t,),(t/4,)))
    t=time.monotonic();exe=fn.lower(jnp.asarray(designs[0],jnp.float32)).compile();compile_s=time.monotonic()-t
    print('COMPILED',compile_s,flush=True)
    write(a.out/'acquisition.json',dict(scene=info,steps=n,cut_steps=273555,bins_hz=freq,compile_s=compile_s,device_kind=jax.devices()[0].device_kind,jax=jax.__version__,numpy=np.__version__,tangent='ln epsilon u=ones(16)/4; direct-epsilon JVP seed theta/4',cut='host rectangular DFT of prefixes of one full native JVP record; same extraction on both sides'))
    for i in [0,7,11,13,40]:
        t=time.monotonic();print('JVP_START',i,flush=True)
        primal,tangent=jax.block_until_ready(exe(jnp.asarray(designs[i],jnp.float32)));solve_s=time.monotonic()-t
        S,raw=map(np.asarray,primal);dS,draw=map(np.asarray,tangent)
        assert raw.shape[0]==n and all(np.isfinite(x).all() for x in [S,raw,dS,draw])
        np.savez(a.out/f'A_{i:03d}_record.npz',theta=designs[i],raw=raw,draw=draw,S_native=S,dS_native=dS,dt=dt,bins_hz=freq)
        print('JVP_DONE',i,solve_s,flush=True)
        mode=identify_mode(raw[:,-3:],dt,frozen['f_start_hz'])
        stored=json.loads((src/f'A_{i:03d}_truth.json').read_text())
        assert stored['summary']['steps']==n
        write(a.out/f'A_{i:03d}_mode.json',dict(mode=mode,stored_mode=stored['mode'],solve_s=solve_s,device_memory=jax.devices()[0].memory_stats(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        analyse(a.out,i,scene,frozen,mode,src)
        print('DESIGN_DONE',i,flush=True)
    sys.setprofile(None)
    write(a.out/'called_helpers.json',[dict(path=f,line=l,name=n) for f,l,n in sorted(called)])
    modules={k:getattr(v,'__file__',None) for k,v in sys.modules.copy().items() if getattr(v,'__file__',None)}
    write(a.out/'imported_files.json',modules)
    write(a.out/'completion.json',dict(wall_s=time.monotonic()-start,iterations=[0,7,11,13,40],peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device_memory=jax.devices()[0].memory_stats()))
    print('REPLAY_DONE',time.monotonic()-start,flush=True)

if __name__=='__main__':main()
