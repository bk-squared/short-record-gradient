'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,gc,json,math,resource,sys,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from round5_common import csvwrite,write,RUNGS
from x16_common import port_weights
p=argparse.ArgumentParser();p.add_argument('--main',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--records',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
jax.config.update('jax_enable_x64',False)
assert jax.__version__=='0.10.2' and jax.default_backend()=='cpu'
import g8_e1_scene as scene
scene.REPO_ROOT=a.main;scene.TUTORIAL=a.main/'examples/tutorials/patch_antenna_demo.py'
meta=json.loads((a.records/'frozen_bins.json').read_text());freq=meta['frequency_hz'];ref=np.load(a.records/'reference.npz');k=int(np.argmin(abs(ref['freqs_hz']-freq)));gr=complex(ref['g'][k]);rows=[];start=time.monotonic()
for mult in RUNGS:
    old=np.load(a.records/f'plain_{mult}.npz');saved=json.loads((a.records/f'plain_{mult}.json').read_text());n=saved['n_steps'];dt=float(old['dt'])
    sim,info=scene.build_e1_scene();grid=sim._build_nonuniform_grid();mat=sim._assemble_materials_nu(grid,pec_sheets=[],pec_wires=[])[0];e0=jnp.asarray(mat.eps_r);mask=e0>1.000001
    np.testing.assert_allclose(grid.dt,dt,rtol=1e-12)
    wv,wi=port_weights(info);wv=jnp.asarray(wv);wi=jnp.asarray(wi)
    chunk=math.isqrt(n)
    phase=jnp.exp(-2j*jnp.pi*jnp.float32(freq*dt)*jnp.arange(n,dtype=jnp.float32))
    correction=jnp.exp(1j*jnp.pi*jnp.float32(freq*dt))
    def objective(theta,part):
        eps=jnp.where(mask,e0*jnp.exp(theta),e0)
        r=sim.forward(eps_override=eps,n_steps=n,checkpoint=True,checkpoint_every=chunk,port_s11_freqs=np.array([freq]))
        y=r.time_series
        v=jnp.sum((y@wv)*phase);i=jnp.sum((y@wi)*phase)*50*correction
        s=(v-i)/(v+i)
        return jnp.real(s) if part==0 else jnp.imag(s)
    print('START',mult,'steps',n,'chunk',chunk,flush=True);t=time.monotonic()
    re,dre=jax.block_until_ready(jax.value_and_grad(lambda th:objective(th,0))(jnp.float32(0)))
    im,dim=jax.block_until_ready(jax.value_and_grad(lambda th:objective(th,1))(jnp.float32(0)))
    val=complex(float(re),float(im));rev=complex(float(dre),float(dim));fwd=complex(old['g'][k]);sf=complex(old['S'][k]);diff=abs(rev-fwd)/abs(fwd)
    assert np.isfinite([val,rev]).all()
    rows.append(dict(T_over_tau=mult,n_steps=n,T_s=n*dt,checkpoint_every=chunk,forward_re=fwd.real,forward_im=fwd.imag,reverse_re=rev.real,reverse_im=rev.imag,relative_difference=diff,within_bar=diff<=1e-4,forward_error=abs(fwd-gr)/abs(gr),reverse_error=abs(rev-gr)/abs(gr),error_difference=abs(abs(rev-gr)-abs(fwd-gr))/abs(gr),value_absolute_difference=abs(val-sf),wall_s=time.monotonic()-t,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,verdict=''))
    csvwrite(a.out/'law.csv',rows);print('DONE',rows[-1],flush=True)
    del sim,mat,e0,mask;gc.collect();jax.clear_caches()
write(a.out/'summary.json',dict(jax=jax.__version__,numpy=np.__version__,backend=jax.default_backend(),main_commit=(a.main.parent/'main_commit.txt').read_text().strip(),wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,reference_gradient=[gr.real,gr.imag],frequency_hz=freq,count=len(rows),within_bar=sum(r['within_bar'] for r in rows),max_difference=max(r['relative_difference'] for r in rows),verdict=''))
