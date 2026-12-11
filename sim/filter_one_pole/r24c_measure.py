"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--preflight',action='store_true');a=ap.parse_args()
    started=time.monotonic();a.out.mkdir(exist_ok=True,parents=True)
    src=a.source
    sys.path[:0]=[str(src/'product'),str(_public_sim/'cavity_rfx'),str(_public_sim/'filter_one_pole'),str(_public_sim/'end_criteria')]
    import numpy as np
    import jax
    import jax.numpy as jnp
    import rfx
    from r21_dl1 import build
    from r21_common import write
    assert str(src/'product') in rfx.__file__
    assert (src/'product_commit.txt').read_text().strip()=='fdcbad700baeea99edefbf48a7af62006ca5c38e'
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    jax.config.update('jax_enable_x64',False)
    scene=build(.0005);sim,info,box,mapping,_,_=scene
    theta=np.load(src/'results/arm_A.npz')['designs'][0].astype(np.float32)
    frozen=json.loads((src/'results/frozen.json').read_text());freq=np.asarray(frozen['bins_hz'],np.float32)
    assert frozen['steps_A']==273555 and np.array_equal(theta,np.full(16,2.2,np.float32))
    def f(t):
        r=sim.forward(design_box=box,design_eps_override=t[jnp.asarray(mapping)],n_steps=512,port_s11_freqs=freq,checkpoint=False)
        return r.s_params,r.time_series
    before=time.monotonic()
    primal,tangent=jax.block_until_ready(jax.jit(lambda t:jax.jvp(f,(t,),(t/4,)))(jnp.asarray(theta)))
    elapsed=time.monotonic()-started
    finite=all(np.isfinite(np.asarray(x)).all() for x in (*primal,*tangent))
    write(a.out/'preflight.json',dict(finite=finite,steps=512,wall_s=elapsed,jvp_compile_execute_s=time.monotonic()-before,scene=info,device=str(jax.devices()[0]),device_memory=jax.devices()[0].memory_stats(),rfx_file=rfx.__file__,jax=jax.__version__,tangent='d eps_r / dp = eps_r/4; u=ones(16)/4 in ln eps_r'))
    np.savez(a.out/'preflight.npz',S=primal[0],dS=tangent[0],raw=primal[1],draw=tangent[1])
    print('PREFLIGHT',finite,elapsed,flush=True)
    assert finite and elapsed<=120
    write(a.out/'imported_files.json',{k:getattr(v,'__file__',None) for k,v in sys.modules.copy().items() if getattr(v,'__file__',None)})
    if not a.preflight:raise RuntimeError('main replay not enabled before preflight')

if __name__=='__main__':main()
