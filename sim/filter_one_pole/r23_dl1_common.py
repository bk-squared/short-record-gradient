"""Round 21 shared research helpers; no product-source changes."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import contextlib
import csv
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import rfx  # Pin package before legacy research helpers adjust sys.path.

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE/'r21_support'))


def clean(v):
    if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    if isinstance(v,np.ndarray): return clean(v.tolist())
    if isinstance(v,np.generic): return clean(v.item())
    if isinstance(v,complex): return dict(re=v.real,im=v.imag)
    if isinstance(v,float) and not math.isfinite(v): return None
    return v


def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(v),indent=2,allow_nan=False,ensure_ascii=False)+'\n')


def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(clean(rows))


def identify_mode(raw,dt,anchor=6.0845719235e9):
    """Fixed post-pulse window, nearest passive pole to frozen TM110 anchor."""
    from rfx.ringdown import identify
    from comparator import track_poles
    hi=min(len(raw),math.ceil(48e-9/dt))
    lo=min(math.ceil(24e-9/dt),hi//2)
    assert hi-lo>100
    model=identify(np.asarray(raw)[lo:hi],dt,0,hi-lo,freq_max=12e9)
    nominal=np.array([-1.+2j*np.pi*anchor])
    ix,tracking=track_poles(nominal,model.s)
    tracking['distance_halfwidths']=None
    tracking['width_note']='frequency-only anchor; nominal linewidth not supplied'
    s=complex(model.s[ix[0]])
    f=s.imag/(2*np.pi);alpha=-s.real
    if not 5e9<f<7.5e9 or alpha<=0:raise RuntimeError('no passive TM110 near anchor')
    return dict(f_hz=f,alpha_per_s=alpha,tau_s=1/alpha,Q=np.pi*f/alpha,
                window_steps=[lo,hi],tracking=tracking,poles=clean(np.asarray(model.s)))


def chunked_steps(duration,dt):
    """Round upward to a multiple of 1024, avoiding padded checkpoint steps."""
    return int(math.ceil(duration/dt/1024))*1024


@contextlib.contextmanager
def exact_checkpoint_tail():
    """Keep padded rematerialization steps from advancing fields/DFT state.

    The product's checkpoint scan pads its last block. The research guard
    preserves its native step on every requested index and makes only indices
    >= requested n_steps no-ops, so physical T rounds by one timestep only.
    """
    import jax
    import jax.numpy as jnp
    import rfx.nonuniform as nu
    original=nu._build_nu_scan
    def build(grid,materials,n_steps,*args,**kw):
        setup=original(grid,materials,n_steps,*args,**kw)
        count=len(setup.probes or []) if kw.get('emit_time_series',True) else 0
        def step(carry,x):
            return jax.lax.cond(x[0]<n_steps,lambda:setup.step_fn(carry,x),
                lambda:(carry,jnp.zeros(count,dtype=carry['fdtd'].ex.dtype)))
        return setup._replace(step_fn=step)
    nu._build_nu_scan=build
    try:yield
    finally:nu._build_nu_scan=original


@contextlib.contextmanager
def energy_capture(stride):
    """Add diagnostic outputs, strip them before native result assembly.

    At native step index n: carry E is E^n; carry H is H^(n-1/2),
    updated H is H^(n+1/2). Thus the requested observable is evaluated at n*dt.
    Its tangent is not requested, so stop_gradient avoids its extra AD work.
    """
    import jax
    import jax.numpy as jnp
    import rfx.nonuniform as nu
    from rfx.core.yee import EPS_0,MU_0,component_e_materials
    original_build,original_assemble=nu._build_nu_scan,nu._assemble_nu_result
    captured=[]
    def build(grid,materials,*args,**kw):
        setup=original_build(grid,materials,*args,**kw)
        dv=grid.dx_arr[:,None,None]*grid.dy_arr[None,:,None]*grid.dz[None,None,:]
        eps,_=component_e_materials(materials)
        ew=tuple(EPS_0*x*dv for x in eps);hw=MU_0*materials.mu_r*dv
        def body(carry,x):
            new,probe=setup.step_fn(carry,x)
            def observe():
                old=carry['fdtd'];nxt=new['fdtd']
                electric=sum(jnp.sum(w*e*e) for w,e in zip(ew,(old.ex,old.ey,old.ez)))
                magnetic=sum(jnp.sum(hw*h*h) for h in (old.hx,old.hy,old.hz))
                cross=sum(jnp.sum(hw*a*b) for a,b in zip((old.hx,old.hy,old.hz),(nxt.hx,nxt.hy,nxt.hz)))
                return jax.lax.stop_gradient(jnp.stack([electric+cross,electric+magnetic]))
            energy=jax.lax.cond(x[0]%stride==0,observe,lambda:jnp.full((2,),jnp.nan))
            return new,jnp.concatenate([probe,energy])
        return setup._replace(step_fn=body)
    def assemble(setup,final,series):
        captured.append(series[::stride,-2:])
        return original_assemble(setup,final,series[:,:-2])
    nu._build_nu_scan,nu._assemble_nu_result=build,assemble
    try:yield captured
    finally:nu._build_nu_scan,nu._assemble_nu_result=original_build,original_assemble
