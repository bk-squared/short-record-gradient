"""Differentiate the matrix pencil on the saved cavity records."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

if __name__ == "__main__":
    import argparse
    from _paths import DEFAULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extrap-pencil-ad-output-root", help="default %(default)s", default=DEFAULTS["extrap-pencil-ad-output-root"])
    parser.add_argument("--extrap-pencil-ad-rfx-checkout", help="default %(default)s", default=DEFAULTS["extrap-pencil-ad-rfx-checkout"])
    parser.add_argument("--extrap-pencil-ad-predecessor-results", help="default %(default)s", default=DEFAULTS["extrap-pencil-ad-predecessor-results"])
    parser.add_argument("--extrap-fd-output-root", help="default %(default)s", default=DEFAULTS["extrap-fd-output-root"])
    parser.add_argument("--extrap-fd-rfx-checkout", help="default %(default)s", default=DEFAULTS["extrap-fd-rfx-checkout"])
    parser.add_argument("--extrap-fd-record-root", help="default %(default)s", default=DEFAULTS["extrap-fd-record-root"])
    parser.add_argument("--extrap-fd-revision-4", help="defaults to EXTRAP_REV")
    parser.parse_args()

from _paths import inputs as _public_inputs
_public_input = _public_inputs(['extrap-pencil-ad-output-root', 'extrap-pencil-ad-rfx-checkout', 'extrap-pencil-ad-predecessor-results'])
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='true')
import csv, gc, hashlib, importlib.util, json, platform, subprocess, sys, time
from pathlib import Path
OUT = Path(_public_input('extrap-pencil-ad-output-root'))
PREV = Path(_public_input('extrap-pencil-ad-predecessor-results'))
PRODUCT = Path(_public_input('extrap-pencil-ad-rfx-checkout'))
sys.path.insert(0, str(PRODUCT))
# Import round35 to preserve its exact product-before-d1 import order; do not run it.
spec = importlib.util.spec_from_file_location('round35', _public_sim/'round35_extrapfd/extrap_fd.py')
x35 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x35)
np,jax,jnp,rd,rj,d1 = x35.np,x35.jax,x35.jnp,x35.rd,x35.rj,x35.d1
from scipy.signal import firwin
from scipy.optimize import linear_sum_assignment


def write_json(name, value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def decimate(y, factors):
    """Centered FIR convolution, stride q, followed by product support trim."""
    for q in factors:
        half = rd._harminv._FIR_HALF_OUTPUT_SAMPLES
        h = jnp.asarray(firwin(2*half*q+1, 1./q, window='hamming'))
        # Product trims boundary outputs: all returned supports are in bounds.
        # Valid convolution starts at input 0, centered at half*q (= output half).
        cols = [jax.lax.conv_general_dilated(y[:,c][None,None,:],
                    h[None,None,::-1], (q,), 'VALID')[0,0] for c in range(y.shape[1])]
        # ceil(N/q)-2*half outputs, including the product's final support convention.
        count = (y.shape[0]+q-1)//q - 2*half
        y = jnp.stack(cols,axis=1)[:count]
    return y


def reduced(y, config):
    yd = decimate(y, config['factors']) / jnp.asarray(config['rms'])
    nd = yd.shape[0]; L=config['L']; M=nd-L; r=config['rank']
    ij=jnp.arange(M)[:,None]+jnp.arange(L)[None,:]
    y0=jnp.concatenate([yd[:,c][ij] for c in range(yd.shape[1])],axis=1).astype(jnp.complex128)
    y1=jnp.concatenate([yd[:,c][ij+1] for c in range(yd.shape[1])],axis=1).astype(jnp.complex128)
    u,sv,vh=jnp.linalg.svd(y0,full_matrices=False)
    return (u[:,:r].conj().T @ y1 @ vh[:r].conj().T)/sv[:r,None]


def make_pencil(y, dt, model):
    yd=rd._decimate(y,model.factors) if model.factors else y
    config=dict(factors=list(model.factors),D=int(model.D),dt=dt,
        rms=np.sqrt(np.mean(abs(yd)**2,axis=0)).tolist(),
        L=int(rd._harminv._pencil_columns(len(yd),rd.PENCIL_PARAMETER)),
        rank=int(model.rank),n_decimated=len(yd))
    z=np.asarray(reduced(jnp.asarray(y),config))
    lam=np.asarray(jnp.linalg.eigvals(jnp.asarray(z)))
    # Match once at nominal; fixed indices only are used in the traced function.
    valid=np.isfinite(lam)&(abs(lam)>0)&(abs(lam)<=1+d1.SPEC.unit_tol)
    if model.D>1 and model.guard is not None:
        valid &= abs(np.angle(lam))<=model.guard*np.pi
    candidates=np.flatnonzero(valid)
    if len(candidates)!=len(model.s):
        raise RuntimeError('Nominal JAX and product kept counts differ')
    mapped=np.log(lam[candidates])/(model.D*dt)
    rows,cols=linear_sum_assignment(abs(model.s[:,None]-mapped[None,:]))
    indices=candidates[cols[np.argsort(rows)]]
    config['kept_indices']=indices.tolist()
    def pencil_poles(y_window):
        eigenvalues=jnp.linalg.eigvals(reduced(y_window,config))
        return jnp.log(eigenvalues[jnp.asarray(indices)])/(model.D*dt)
    sv=model.singular_values; r=model.rank
    config['relative_singular_gap'] = float((sv[r-1]-sv[r])/sv[r-1]) if r<len(sv) else None
    distances=abs(lam[:,None]-lam[None,:]); np.fill_diagonal(distances,np.inf)
    config['min_eigenvalue_separation']=float(distances.min()) if len(lam)>1 else None
    config['min_relative_eigenvalue_separation']=float((distances/np.maximum(abs(lam[:,None]),abs(lam[None,:]))).min()) if len(lam)>1 else None
    return pencil_poles,config


def s11(spectra,dt,f):
    return d1.driven_port_reflection(spectra[:,0],spectra[:,1]*jnp.exp(1j*jnp.pi*jnp.asarray(f)*dt),50.)


def synthetic():
    dt=.01; t=np.arange(80)*dt
    poles=np.array([-1.2+7j,-.7-5j]); dp=np.array([.3+.8j,-.2+.5j])
    c=np.array([[1.,.4],[.3,-.8]],dtype=complex)
    y=np.exp(t[:,None]*poles)@c
    dy=(t[:,None]*np.exp(t[:,None]*poles)*dp)@c
    model=rd.identify(y,dt,0,len(y),freq_max=10.,guard=None)
    fun,config=make_pencil(y,dt,model)
    p,d=jax.jvp(fun,(jnp.asarray(y),),(jnp.asarray(dy),))
    h=1e-7*np.linalg.norm(y)/np.linalg.norm(dy)
    fd=np.asarray((fun(jnp.asarray(y+h*dy))-fun(jnp.asarray(y-h*dy)))/(2*h))
    known=dp[linear_sum_assignment(abs(np.asarray(p)[:,None]-poles[None,:]))[1]]
    error=float(np.linalg.norm(np.asarray(d)-fd)/np.linalg.norm(fd))
    result=dict(poles_real=poles.real.tolist(),poles_imag=poles.imag.tolist(),
        known_pole_tangent_real=known.real.tolist(),known_pole_tangent_imag=known.imag.tolist(),
        jvp_real=np.asarray(d).real.tolist(),jvp_imag=np.asarray(d).imag.tolist(),
        fd_real=fd.real.tolist(),fd_imag=fd.imag.tolist(),relative_step=1e-7,h=float(h),
        relative_error=error,known_tangent_relative_error=float(np.linalg.norm(np.asarray(d)-known)/np.linalg.norm(known)),
        passed=bool(error<=1e-6),config=config)
    return result


def main():
    start=time.monotonic()
    gates=dict(status='running',rows=[],synthetic=None)
    rows=[]
    def save():
        gates['wall_s']=time.monotonic()-start
        write_json('gates.json',gates)
        fields=list(rows[0]) if rows else ['steps','T_ns','channels','g_a_real','g_a_imag','relative_error_a']
        x35.emit_csv.__globals__ # no use of round35 output writer
        with (OUT/'arm_a.csv').open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=fields); w.writeheader(); w.writerows(rows)
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        assert subprocess.check_output(['git','-C',str(PRODUCT),'rev-parse','HEAD'],text=True).strip().startswith(x35.COMMIT)
        assert Path(rd.__file__).resolve()==PRODUCT.resolve()/'rfx/ringdown.py'
        assert jax.config.jax_enable_x64 and all(d.platform=='cpu' for d in jax.devices())
        test=jnp.array([[.8,.1],[-.2,.7]])
        p,t=jax.jvp(jnp.linalg.eigvals,(test,),(jnp.ones_like(test),))
        gates['eig_jvp_supported']=bool(np.all(np.isfinite(t)))
        gates['environment']=dict(product_commit=x35.COMMIT,python=sys.version,jax=jax.__version__,numpy=np.__version__,platform=platform.platform(),devices=[str(d) for d in jax.devices()],threads={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},JAX_PLATFORMS=os.environ['JAX_PLATFORMS'],x64=jax.config.jax_enable_x64,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        gates['synthetic']=synthetic(); save()
        print('SYNTHETIC',json.dumps(gates['synthetic']),flush=True)
        if not gates['synthetic']['passed']: raise RuntimeError('Synthetic tangent gate exceeded 1e-6')
        ms=list(csv.DictReader((PREV/'arm_m_check.csv').open()))
        xs=list(csv.DictReader((PREV/'arm_x.csv').open()))
        path=Path(os.environ.get('CAVITY_ROOT','runs/cavity'))/'board_2'; plan=json.loads((path/'plan.json').read_text()); dt=plan['dt']
        f=np.loadtxt(path/'bins_hz.txt')[[int(xs[0]['bin_index'])]]
        for m in ms:
            tick=time.monotonic(); n=int(m['steps']); C=int(m['n_channels']); a=round(n*.5)
            with np.load(path/f'record_{n}.npz') as z: y,dy=z['y'][:,:C],z['dy0'][:,:C]
            model=d1.identify(y,dt,a,n)
            fun,config=make_pencil(y[a:],dt,model)
            poles=np.asarray(fun(jnp.asarray(y[a:])))
            pole_error=float(np.max(abs(poles-model.s)/abs(model.s)))
            gate=dict(steps=n,channels=m['channels'],configuration=config,pole_max_relative_error=pole_error,pole_passed=bool(pole_error<=1e-7))
            gates['rows'].append(gate); save()
            print('POLE_GATE',n,m['channels'],pole_error,flush=True)
            if not gate['pole_passed']: raise RuntimeError('Pole reproduction gate exceeded 1e-7')
            yy=jnp.asarray(y); s0,mask,status,arg,count=rj.host_poles(lambda _:model.s,yy[a:],len(model.s),dt,f)
            assert int(status)==rj.STATUS_OK
            nominal=np.asarray(s11(rj.completion(yy,dt,f,a,s0,mask,arg),dt,f))[0]
            def arm_a(v):
                s=fun(v[a:])
                return s11(rj.completion(v,dt,f,a,s,mask,arg,mutation='poles_constant'),dt,f)
            primal=np.asarray(arm_a(yy))[0]
            primal_error=float(abs(primal-nominal)/abs(nominal))
            gate.update(primal_relative_error=primal_error,primal_passed=bool(primal_error<=1e-10),product_s11_real=float(nominal.real),product_s11_imag=float(nominal.imag),arm_a_s11_real=float(primal.real),arm_a_s11_imag=float(primal.imag))
            save(); print('PRIMAL_GATE',n,m['channels'],primal_error,flush=True)
            if not gate['primal_passed']: raise RuntimeError('Primal S11 gate exceeded 1e-10')
            primal,tangent=jax.jvp(arm_a,(yy,),(jnp.asarray(dy),))
            g=complex(np.asarray(jax.block_until_ready(tangent))[0])
            if not np.isfinite(g): raise RuntimeError('Nonfinite arm A tangent')
            ref=complex(float(m['reference_real']),float(m['reference_imag']))
            pair=[x for x in xs if x['steps']==str(n) and x['channels']==m['channels']]
            row=dict(steps=n,T_ns=n*dt*1e9,channels=m['channels'],g_a_real=g.real,g_a_imag=g.imag,reference_real=ref.real,reference_imag=ref.imag,relative_error_a=float(abs(g-ref)/abs(ref)),relative_error_m=float(m['relative_error_m']),rank=model.rank,n_kept=len(model.s),relative_singular_gap=config['relative_singular_gap'],min_eigenvalue_separation=config['min_eigenvalue_separation'],min_relative_eigenvalue_separation=config['min_relative_eigenvalue_separation'],wall_m_s=float(m['wall_s']))
            for h,label in [(1e-5,'1e_5'),(1e-6,'1e_6')]:
                x=next(x for x in pair if float(x['h'])==h)
                row['relative_error_x_'+label]=float(x['relative_error_x']); row['same_count_x_'+label]=x['same_count']
            row['wall_s']=time.monotonic()-tick
            rows.append(row); save(); print('ARM_A',json.dumps(row),flush=True)
            del yy,y,dy,model,fun,arm_a
            jax.clear_caches(); gc.collect()
        gates['status']='completed 18 rung/channel rows'; save(); print('COMPLETE',gates['wall_s'],flush=True)
        return 0
    except Exception as exc:
        gates['status']='stopped: '+type(exc).__name__+': '+str(exc); save()
        print(gates['status'],flush=True)
        raise

if __name__=='__main__': raise SystemExit(main())
