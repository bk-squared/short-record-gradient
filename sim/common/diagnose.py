"""Evaluate the differentiated cavity completion on saved H records."""
import argparse
import gc
import importlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("runs/cavity"))
    parser.add_argument("--out", type=Path, default=Path("runs/d1"))
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()

import numpy as np
import jax
import jax.numpy as jnp
rd = importlib.import_module('rfx.ringdown')
from rfx import _ringdown_jax as rj
from rfx.probes.probes import driven_port_reflection
SPEC = rd.RingdownSpec()


def clean(x):
    if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, complex): return {'real':x.real, 'imag':x.imag}
    if isinstance(x,float) and not math.isfinite(x): return None
    return x

def identify(y,dt,a,b):
    return rd.identify(y,dt,a,b,freq_max=12e9,guard=SPEC.guard,
                       sv_rel=SPEC.sv_rel,unit_tol=SPEC.unit_tol)

def fit(y,dys,dt,a,f,target,origin=0):
    """Differentiate the actual product completion, including returned poles/residues."""
    start=time.monotonic()
    model=identify(y,dt,a,len(y))
    k=int(np.argmin(abs(model.s.imag/(2*np.pi)-target)))
    print('IDENTIFIED',len(y),a,y.shape[1],len(model.s),model.s[k],flush=True)
    if abs(model.s[k].imag/(2*np.pi)-target)>100e6:
        raise RuntimeError('No TM110 pole within 100 MHz of frozen target')
    n=len(y)
    yy=jnp.asarray(y)

    s0,mask,status,arg,count=rj.host_poles(lambda _:model.s,yy[a:],len(model.s),dt,f)
    if int(status)!=rj.STATUS_OK: raise RuntimeError('host_poles failed')
    def fun(v):
        spectra,aux=rj.completion(v,dt,f,a,s0,mask,arg,return_aux=True)
        s11=driven_port_reflection(spectra[:,0],spectra[:,1]*jnp.exp(1j*jnp.pi*jnp.asarray(f)*dt),50.)
        return s11,aux['s'][k],aux['c'][k]
    values=[]
    for dy in dys:
        primal,tangent=jax.jvp(fun,(yy,),(jnp.asarray(dy),))
        primal,tangent=jax.device_get(jax.block_until_ready((primal,tangent)))
        values.append(tangent)
    s,c=complex(primal[1]),np.asarray(primal[2])
    ds=np.array([v[1] for v in values]); dc=np.array([v[2] for v in values])
    t0=(origin+a)*dt

    r=c*np.exp(-s*t0)
    dr=(dc-c[None,:]*ds[:,None]*t0)*np.exp(-s*t0)
    row=dict(f_hz=model.s[k].imag/(2*np.pi),alpha_per_s=-model.s[k].real,
             df_dtheta=ds.imag/(2*np.pi),dalpha_dtheta=-ds.real,
             residue_at_window=c,dresidue_at_window=dc,residue_at_sample0=r,
             dresidue_at_sample0=dr,amplitude=np.abs(model.c[k])/model.window_rms,
             rms=model.window_rms,window_start=origin+a,window_stop=origin+n,
             n_poles=len(model.s),rank=model.rank,decimation=model.factors,
             s11=primal[0],gradient=np.array([v[0] for v in values]),
             wall_s=time.monotonic()-start)
    del yy,model,primal,tangent,values
    jax.clear_caches(); gc.collect()
    return row

def source_ratio(plan,n):
    t=np.arange(n)*plan['dt']; p=plan['pulse']; u=(t-p['t0_s'])/p['tau_s']
    x=abs(-2*u*np.exp(-u*u))
    return float(x[round(n/4):].max()/x.max())

def witness(g,ge,ratio,counts):

    ctx=SimpleNamespace(plan=SimpleNamespace(spec=SPEC,source_ratio_long=ratio))
    result=rd.RingdownForwardResult(None,None,None,None,None,None,
        np.zeros(2,dtype=int),None,np.array(counts),np.array(counts),ctx)
    return rd.gradient_witness(g,ge,ringdown=result)._asdict()

def main(inputs, output):
    output.mkdir(parents=True, exist_ok=True)

    def write(name, value):
        (output / name).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")

    for board in (1, 2):
        path = inputs / f"board_{board}"
        plan=json.loads((path/'plan.json').read_text()); dt=plan['dt']
        f_all=np.loadtxt(path/'bins_hz.txt'); target=plan['identification']['selected']['f_hz']
        ib=int(np.argmin(abs(f_all-target))); f=f_all[[ib]]
        ns=[n for n in plan['completed_steps'] if n<=math.ceil(.2*plan['tau_s']/dt)]

        for n in ns+[None]:
            file=path/('reference.npz' if n is None else f'record_{n}.npz')
            with np.load(file) as z:
                count=plan['reference_steps'] if n is None else n
                for key in ('y','dy0','dy1'):
                    if key not in z or z[key].shape!=(count,5):
                        raise RuntimeError(f'MISSING REQUIRED CHANNEL/TANGENT: {file}:{key}')
        print('INPUTS_VERIFIED',board,ns,flush=True)
        rf=output/f'board_{board}_reference.json'
        if not rf.exists():
            with np.load(path/'reference.npz') as z:
                n=plan['reference_steps']; a=n-math.ceil(48e-9/dt)
                y=z['y']; dys=[z['dy0'],z['dy1']]
                spectra=rd.plain_dft(y[:,:2],dt,f)
                dspectra=np.array([rd.plain_dft(v[:,:2],dt,f) for v in dys])
                def to_s(c):return driven_port_reflection(c[:,0],c[:,1]*jnp.exp(1j*jnp.pi*jnp.asarray(f)*dt),50.)
                sg=[jax.jvp(to_s,(jnp.asarray(spectra),),(jnp.asarray(v),)) for v in dspectra]
                ref=fit(y[a:], [d[a:] for d in dys],dt,0,f,target,origin=a)
                ref.update(plain_s11=np.asarray(sg[0][0]),plain_gradient=np.array([v[1] for v in sg]),
                           source=str(path/'reference.npz'),bin_index=ib,bin_hz=f[0],board=board)
                write(rf.name,ref)
                del y,dys,sg,ref
                gc.collect()
        for n in ns:
            dest=output/f'board_{board}_rung_{n}.json'
            if dest.exists():continue
            print('RUNG',board,n,flush=True)
            with np.load(path/f'record_{n}.npz') as z:
                y=z['y']; dys=[z['dy0'],z['dy1']]
            row=dict(board=board,steps=n,T_ns=n*dt*1e9,T_over_tau=n*dt/plan['tau_s'],
                     bin_index=ib,bin_hz=f[0],source=str(path/f'record_{n}.npz'),methods={})
            for method,C in [('P',2),('P+F',5)]:
                half=fit(y[:,:C],[d[:,:C] for d in dys],dt,round(n*.5),f,target)
                early=fit(y[:,:C],[d[:,:C] for d in dys],dt,round(n*.25),f,target)
                half['early_gradient']=early['gradient']
                half['witness']=[witness(half['gradient'][k,0],early['gradient'][k,0],source_ratio(plan,n),
                                         [half['n_poles'],early['n_poles']]) for k in range(2)]
                half['early_poles']=early['n_poles']
                row['methods'][method]=half
            with np.load(path/f'product_{n}.npz') as p:
                row['stored_product']=dict(s11=p['s'][ib],gradient=[p['g0'][ib],p['g1'][ib]],
                                            early_gradient=[p['ge0'][ib],p['ge1'][ib]])
            write(dest.name,row)
            print('DONE',board,n,flush=True)

if __name__ == "__main__":
    main(args.inputs, args.out)
