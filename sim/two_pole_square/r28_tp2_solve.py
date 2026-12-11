"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import time
import numpy as np
from r28_tp2_common import write
from r28_tp2_segmented import segmented_exact_tail


def s21_record(raw,scene,f):
    grid=scene[0]._build_nonuniform_grid();dt=scene[1]['dt_s'];vi=[]
    for start,stop,names in scene[4]:
        x=np.asarray(raw[:,start:stop],float);nc=len(names)-4
        v=-np.sum(x[:,:nc],axis=1)*float(grid.dz[0])
        i=(x[:,nc]-x[:,nc+1])*float(grid.dy_arr[0])-(x[:,nc+2]-x[:,nc+3])*float(grid.dx_arr[0])
        vi.extend([v,i])
    data=np.stack(vi,axis=1);acc=np.zeros((len(f),4),complex)
    for lo in range(0,len(data),16384):
        hi=min(len(data),lo+16384);acc+=np.exp(-2j*np.pi*np.asarray(f)[:,None]*np.arange(lo,hi)*dt)@data[lo:hi]*dt
    h=np.exp(1j*np.pi*np.asarray(f)*dt)
    return (acc[:,2]-50*acc[:,3]*h)/(acc[:,0]+50*acc[:,1]*h)


class Solves:
    def __init__(self,scene,f,out):
        self.scene=scene;self.f=np.asarray(f,np.float32);self.out=out;self.cache={};self.compiles=[]
    def run(self,params,n,gradient=True):
        import jax
        import jax.numpy as jnp
        params=jnp.asarray(params,jnp.float32);key=(n,gradient)
        if key not in self.cache:
            sim,info,box,mapping,_,_=self.scene
            sig=jnp.asarray(info['sigma_by_block'],jnp.float32)
            def fun(t):
                blocks=t[0]+t[1]*sig
                with segmented_exact_tail():
                    r=sim.forward(design_box=box,design_eps_override=blocks[jnp.asarray(mapping)],n_steps=n,
                                  port_s11_freqs=self.f,checkpoint=True,checkpoint_every=1024 if gradient else None,ringdown=None)
                z=r.s_params[1,0];power=jnp.abs(z)**2
                terms=-jnp.log(power)
                return jnp.sum(terms),(z,r.time_series,terms)
            t=time.monotonic();exe=jax.jit(jax.value_and_grad(fun,has_aux=True) if gradient else fun).lower(params).compile()
            if len(self.cache)>=4:self.cache.pop(next(iter(self.cache)))
            self.cache[key]=exe;self.compiles.append(dict(n=n,gradient=gradient,compile_s=time.monotonic()-t));write(self.out/'compiles.json',self.compiles)
        t=time.monotonic();r=jax.block_until_ready(self.cache[key](params));wall=time.monotonic()-t
        if gradient:(J,(z,raw,terms)),g=r
        else:(J,(z,raw,terms)),g=r,None
        return dict(J=float(J),S21=np.asarray(z),raw=np.asarray(raw),terms=np.asarray(terms),g=None if g is None else np.asarray(g,float),solve_s=wall)


def spectral(self,params,n):
    """Two-parameter forward AD for per-bin derivatives, reported only.

    Optimizer and reported dJ use the reverse AD run above in both short/long
    records. This extra solve differentiates each complex S21 bin directly.
    """
    import jax
    import jax.numpy as jnp
    key=(n,'spectral');params=jnp.asarray(params,jnp.float32)
    if key not in self.cache:
        sim,info,box,mapping,_,_=self.scene;sig=jnp.asarray(info['sigma_by_block'],jnp.float32)
        def fun(t):
            blocks=t[0]+t[1]*sig
            r=sim.forward(design_box=box,design_eps_override=blocks[jnp.asarray(mapping)],n_steps=n,
                          port_s11_freqs=self.f,checkpoint=False,checkpoint_every=None,ringdown=None)
            z=r.s_params[1,0]
            return jnp.concatenate([jnp.real(z),jnp.imag(z)]),z
        t=time.monotonic();exe=jax.jit(jax.jacfwd(fun,has_aux=True)).lower(params).compile()
        if len(self.cache)>=4:self.cache.pop(next(iter(self.cache)))
        self.cache[key]=exe;self.compiles.append(dict(n=n,gradient='S21 forward AD, both parameters',compile_s=time.monotonic()-t));write(self.out/'compiles.json',self.compiles)
    t=time.monotonic();jac,z=jax.block_until_ready(self.cache[key](params));wall=time.monotonic()-t
    jac=np.asarray(jac,float)
    return dict(dS=jac[:3]+1j*jac[3:],S21=np.asarray(z),solve_s=wall)

Solves.spectral=spectral
