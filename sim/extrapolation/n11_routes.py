"""N-11 routes and separable-fit diagnostics on existing records only."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import importlib.util
import os
import resource
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE = Path(__file__).resolve().parent.parent


def load_module(name, path):
    """Import the unchanged historical source without invoking its main."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def historical():
    """Load N-3 and round 36 under the job's pinned source bootstrap."""
    n3 = load_module('n11_n3', BASE/'n3_pencil_robustness/n3_arms.py')
    with patch.object(Path,'home',return_value=Path(os.environ['N11_HISTORY_HOME'])):
        x36 = load_module('n11_round36', BASE/'round36_pencilad/extrap_pencil_ad.py')
    return n3, x36


def linearization(g_frozen, g_raw, reference, same_count):
    """Keep count-mismatched central differences undefined for judged quantities."""
    if not same_count:
        return None
    return float(abs(g_frozen-g_raw)/abs(reference))


def separable_diagnostics(t, y, dy, poles, mode_indices):
    """Compute q and exact implicit LS sensitivity minus the Kaufman step.

    Pole coordinates are s*duration; residues are complex and eliminated by a
    Schur complement of the full real LS Hessian. The residual contraction of
    the prediction's second derivative is retained in both mixed and pole
    blocks. Thus the full sensitivity includes both GP terms and the residual
    Hessian at s0. Results are pole derivatives in inverse seconds per parameter.
    Samples and channels must already have the identification's fixed scaling.
    """
    t, y, dy, poles = map(np.asarray, (t, y, dy, poles))
    duration = float(t[-1]-t[0])
    u = (t-t[0])/duration
    b = np.exp((t-t[0])[:,None]*poles)
    c = np.linalg.lstsq(b, y, rcond=None)[0]
    residual = y-b@c
    mode = b[:,mode_indices]@c[mode_indices]
    q = float(np.linalg.norm(residual)/np.linalg.norm(mode))
    n, channels = y.shape
    k = len(poles)
    d = (u[:,None,None]*b[:,:,None]*c[None,:,:]).transpose(0,2,1).reshape(n*channels,k)
    jc = np.kron(b, np.eye(channels))
    jr = np.concatenate((jc, 1j*jc),axis=1)
    ds = np.concatenate((d, 1j*d),axis=1)
    hcc = (jr.conj().T@jr).real
    hcs = (jr.conj().T@ds).real
    hss = (ds.conj().T@ds).real
    m = k*channels
    for j in range(k):
        v = np.sum(residual.conj()*(u*b[:,j])[:,None],axis=0)
        indices = j*channels+np.arange(channels)
        hcs[indices,j] -= v.real
        hcs[indices,j+k] -= (1j*v).real
        hcs[indices+m,j] -= (1j*v).real
        hcs[indices+m,j+k] -= (-v).real
        curvature = np.sum(residual.conj()*((u*u*b[:,j])[:,None]*c[j]))
        hss[j,j] -= curvature.real
        hss[j,j+k] -= (1j*curvature).real
        hss[j+k,j] -= (1j*curvature).real
        hss[j+k,j+k] -= (-curvature).real
    rhs_c = (jr.conj().T@dy.reshape(-1)).real
    rhs_s = (ds.conj().T@dy.reshape(-1)).real
    eliminated = np.linalg.solve(hcc, np.column_stack((hcs,rhs_c)))
    hessian = hss-hcs.T@eliminated[:,:2*k]
    rhs = rhs_s-hcs.T@eliminated[:,-1]
    full = np.linalg.solve(hessian,rhs)
    projected = (u[:,None,None]*b[:,:,None]*c[None,:,:])
    for j in range(k):
        projected[:,j,:] -= b@np.linalg.lstsq(b,projected[:,j,:],rcond=None)[0]
    a = projected.transpose(0,2,1).reshape(n*channels,k)
    kaufman = np.linalg.lstsq(a,dy.reshape(-1),rcond=None)[0]/duration
    exact = (full[:k]+1j*full[k:])/duration
    return dict(q=q,cond_A=float(np.linalg.cond(a)),pole_sensitivity_full=exact,
                pole_sensitivity_kaufman=kaufman,dropped_term=exact-kaufman,
                dropped_term_tm110=(exact-kaufman)[mode_indices[0]],
                residual_norm=float(np.linalg.norm(residual)),mode_norm=float(np.linalg.norm(mode)),
                reduced_hessian_condition=float(np.linalg.cond(hessian)),
                stationarity_norm=float(np.linalg.norm((ds.conj().T@residual.reshape(-1)).real)),
                duration_s=duration)


def diagnostics(y, dy, dt, start, model, target, alpha, x36):
    """Use all kept poles, decimated samples and fixed channel RMS weights."""
    yd = x36.rd._decimate(y[start:],model.factors) if model.factors else y[start:]
    dyd = x36.rd._decimate(dy[start:],model.factors) if model.factors else dy[start:]
    rms = np.sqrt(np.mean(abs(yd)**2,axis=0))
    if np.any(rms<=0):
        raise ValueError('zero identification channel RMS')
    k = int(np.argmin(abs(model.s.imag/(2*np.pi)-target)))
    if abs(model.s[k].imag/(2*np.pi)-target)>alpha/(4*np.pi):
        return dict(status='undefined',reason='no TM110 pole within half a half-width',n_poles=len(model.s))
    conjugate = int(np.argmin(abs(model.s-model.s[k].conjugate())))
    if abs(model.s[conjugate]-model.s[k].conjugate())>1e-6*abs(model.s[k]):
        raise ValueError('TM110 conjugate absent from retained poles')
    t = np.arange(len(yd))*model.D*dt
    result = separable_diagnostics(t,yd/rms,dyd/rms,model.s,[k,conjugate])
    result.update(status='diagnostic',n_poles=len(model.s),tm110_index=k,
                  mode_indices=[k,conjugate],decimation=list(model.factors),rms=rms)
    return result


def routes(y, dy, dt, frequencies, reference, target, alpha, plan, n3, x36):
    """Compute the imported frozen and pencil routes and raw re-identification FD."""
    import jax
    import jax.numpy as jnp
    began = time.perf_counter()
    arm = dict(n3.DEFAULT,name='default' if y.shape[1]==5 else 'channels_2')
    arm['channels'] = y.shape[1]
    n = len(y)
    start = round(n*.5)
    tm = int(np.argmin(abs(frequencies-target)))
    frozen = frozen_step(y,dy,dt,frequencies,reference,tm,arm,plan,n3)
    if 'failure' in frozen:
        raise RuntimeError(frozen['failure'])
    frequencies = frequencies[[tm]]
    reference = reference[[tm]]
    model,fun,config,yy,poles,nominal,direct,direct_error,pole_error,arm_a = pencil_setup(
        y,dy,dt,frequencies,target,alpha,arm,n3,x36,legacy=True)
    primal,g = jvp_step(dict(arm_a=arm_a,y=yy),dy,legacy=True)
    primal = np.asarray(jax.device_get(jax.block_until_ready(primal)))
    primal_error = float(np.max(abs(primal-nominal)/abs(nominal)))
    formed = primal_error<=1e-10
    pencil_gradient = complex(jax.device_get(g)[0]) if formed else None
    del g
    ref = complex(reference[0])
    gf = complex(frozen['gradient'][tm])
    result = dict(frozen_gradient=gf,frozen_error=float(abs(gf-ref)/abs(ref)),
                  pencil_status='formed' if formed else 'not formed (JVP primal)',
                  pencil_gradient=pencil_gradient,
                  pencil_error=float(abs(pencil_gradient-ref)/abs(ref)) if formed else None,
                  reference=ref,perturbed={},two_window={key:value for key,value in frozen.items()
                  if key.startswith('check') or key in ('witness','early_n_poles','source_ratio_early')},
                  pencil_configuration=config,pole_reproduction_error=pole_error,primal_error=primal_error,
                  direct_error=direct_error,direct_value=direct,primal_value=primal,
                  diagnostics=diagnostics_step(y,dy,dt,start,model,target,alpha,x36,legacy=True))
    for eta,label in [(1e-6,'1e_6'),(1e-5,'1e_5')]:
        plus,op,mp,minus,om,mm = perturbed_step(
            y,dy,dt,frequencies,start,model,gf,ref,eta,x36,legacy=True)
        raw = (plus-minus)/(2*eta)
        same = len(model.s)==op==om
        result['perturbed'][label] = dict(eta=eta,raw_gradient=raw,raw_error=float(abs(raw-ref)/abs(ref)),
             same_count=same,defined=same,judged_status='defined' if same else 'undefined',
             e_lin=linearization(gf,raw,ref,same),order_y=len(model.s),order_plus=op,order_minus=om,
             plus_metadata=mp,minus_metadata=mm)
    jax.clear_caches()
    result.update(wall_s=time.perf_counter()-began,
                  peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    return result


def frozen_step(y, dy, dt, f, reference, tm, arm, plan, n3, *, study=False):
    """Keep the historical call unchanged, or record the study's W2 outcome."""
    if not study:
        return n3.measure_rung(y,dy,dt,f,reference,tm,len(y),arm,plan)
    try:
        row = n3.measure_rung(y,dy,dt,f,reference,tm,len(y),arm,plan,w2='record')
        return dict(status='identification failed' if 'failure' in row else 'formed',
                    reason=row.get('failure'), row=row)
    except Exception as exc:
        return dict(status='identification failed',reason=f'{type(exc).__name__}: {exc}',row={})


def pencil_setup(y, dy, dt, f, target, alpha, arm, n3, x36, stored=None, gate=None, *, legacy=False):
    """Form one cell's model and RN nominal, preserving the first failed check."""
    import jax.numpy as jnp
    if legacy:
        return legacy_pencil_setup(y,dy,dt,f,round(len(y)*.5),arm,n3,x36)
    import n11_rn as rn
    row = dict(status='identification failed',reason=None,checks=[])
    checks = row['checks']
    a = round(len(y)*.5)
    try:
        with n3.settings(arm) as rd:
            model = rd.identify(y,dt,a,len(y),freq_max=12e9,guard=.9,
                                sv_rel=arm['sv_rel'],unit_tol=1e-6)
        row['n_poles'] = len(model.s)
        k = int(np.argmin(abs(model.s.imag/(2*np.pi)-target)))
        if abs(model.s[k].imag/(2*np.pi)-target)>alpha/(4*np.pi):
            raise ValueError('no TM110 pole within half a half-width')
    except Exception as exc:
        row['reason'] = f'{type(exc).__name__}: {exc}'
        return row, None
    context = dict(y=y,dy=dy,a=a,model=model)
    row['status'] = 'pencil not formed'
    try:
        fun,config = x36.make_pencil(y[a:],dt,model)
        context.update(fun=fun,config=config)
        row['configuration'] = config
        kept = np.asarray(config['kept_indices'],dtype=int)
        if stored is not None:
            rn.require(checks,'2a rank kept count factors',int(model.rank)==int(stored['rank'])
                       and len(model.s)==int(stored['n_kept'])
                       and list(model.factors)==gate['configuration']['factors'])
        lam = rn.eager_eigenvalues(y[a:],config,x36)
        row['lambda_nom'] = lam
        rn.finite(lam,'nominal eigenvalues finite',checks)
        rn.require(checks,'2b matching equals K',np.array_equal(rn.nominal_indices(lam,model,dt,x36),kept))
        rn.finite(lam[kept],'kept eigenvalues nonzero',checks,nonzero=True)
        s_fun = np.log(lam[kept])/(config['D']*dt)
        rn.finite(model.s,'model poles denominator',checks,nonzero=True)
        pole_error = float(np.max(abs(np.asarray(fun(jnp.asarray(y[a:])))-model.s)/abs(model.s)))
        row['pole_reproduction_error'] = pole_error
        rn.require(checks,'2c pole gate',np.isfinite(pole_error) and pole_error<=1e-7,value=pole_error)
        yy = jnp.asarray(y)
        poles,mask,status,arg,count = x36.rj.host_poles(lambda _:model.s,yy[a:],len(kept),dt,f)
        rn.require(checks,'2e nominal host status and count',int(status)==x36.rj.STATUS_OK
                   and int(count)==len(kept),status=int(status),count=int(count))
        def arm_a(v):
            """Evaluate round 36's fixed pencil with its original two base points."""
            return x36.s11(x36.rj.completion(v,dt,f,a,fun(v[a:]),mask,arg,
                                           mutation='poles_constant'),dt,f)
        direct = complex(np.asarray(arm_a(yy))[0])
        nominal = complex(np.asarray(x36.s11(x36.rj.completion(yy,dt,f,a,poles,mask,arg),dt,f))[0])
        row.update(direct_value=direct,nominal_value=nominal,
                   direct_error=diagnostic_relative(direct,nominal))
        if stored is not None:
            A36 = complex(gate['arm_a_s11_real'],gate['arm_a_s11_imag'])
            rn.finite(A36,'A36 denominator',checks,nonzero=True)
            reproduction = float(abs(direct-A36)/abs(A36))
            row['reproduction_error'] = reproduction
            rn.require(checks,'2d arm_a gate',np.isfinite(reproduction) and reproduction<=1e-10,
                       value=reproduction)
        context.update(lam=lam,kept=kept,s_fun=s_fun,arm=direct,arm_a=arm_a,
                       nominal=nominal)
        row['status'] = 'formed'
    except Exception as exc:
        row['reason'] = f'{type(exc).__name__}: {exc}'
    return row, context


def jvp_step(context, dy, *, legacy=False):
    """Record JVP failures as undefined p so RN can supply the study value."""
    import jax
    import jax.numpy as jnp
    if legacy:
        return jax.jvp(context['arm_a'],(context['y'],),(jnp.asarray(dy),))
    row = dict(status='undefined',p=None,A=None)
    try:
        primal,tangent = jax.jvp(context['arm_a'],(jnp.asarray(context['y']),),(jnp.asarray(dy),))
        primal,tangent = jax.device_get(jax.block_until_ready((primal,tangent)))
        primal,tangent = complex(np.asarray(primal)[0]),complex(np.asarray(tangent)[0])
        direct = context['arm']
        row.update(primal_value=primal,tangent_value=tangent,
                   primal_error=diagnostic_relative(primal,context['nominal']))
        p = float(abs(primal-direct)/abs(direct))
        if not all(np.isfinite(v) for v in (primal,tangent,p)):
            raise ValueError('non-finite JVP primal, tangent or p')
        row.update(status='formed',p=p,A=tangent)
    except Exception as exc:
        row['reason'] = f'{type(exc).__name__}: {exc}'
    return row


def perturbed_step(y, dy, dt, f, start, model, gf, reference, eta, x36, *, legacy=False):
    """Isolate each eta's host failure and retain independently formed sides."""
    from unittest.mock import patch
    if legacy:
        plus,op,mp = x36.x35.forward(y+eta*dy,dt,f,start)
        minus,om,mm = x36.x35.forward(y-eta*dy,dt,f,start)
        return plus,op,mp,minus,om,mm
    row = dict(eta=eta,defined=False,judged_status='undefined',same_count=None)
    values = {}
    for side,sign in (('plus',1),('minus',-1)):
        original = x36.x35.rj.host_poles
        def checked_host(*args, **kwargs):
            """Expose the status hidden by round 35's generic exception."""
            result = original(*args,**kwargs)
            if int(result[2])!=x36.rj.STATUS_OK:
                raise RuntimeError(f'host_poles on {side}: {int(result[2])}')
            return result
        try:
            with patch.object(x36.x35.rj,'host_poles',checked_host):
                value,count,metadata = x36.x35.forward(y+sign*eta*dy,dt,f,start)
            values[side] = value
            row.update({side+'_value':value,'order_'+side:count,side+'_metadata':metadata})
        except Exception as exc:
            row.update(reason=str(exc),judged_status=f'undefined ({exc})')
            return row
    raw = (values['plus']-values['minus'])/(2*eta)
    same = len(model.s)==row['order_plus']==row['order_minus']
    row.update(raw_gradient=raw,raw_error=float(abs(raw-reference)/abs(reference)),same_count=same,
               defined=same,judged_status='defined' if same else 'undefined (pole count changed)',
               order_y=len(model.s),e_lin=linearization(gf,raw,reference,same))
    return row


def diagnostics_step(y, dy, dt, start, model, target, alpha, x36, *, legacy=False):
    """Simulation input or post-processing routine."""
    if legacy:
        return diagnostics(y,dy,dt,start,model,target,alpha,x36)
    try:
        return diagnostics(y,dy,dt,start,model,target,alpha,x36)
    except Exception as exc:
        return dict(status='not formed',reason=f'{type(exc).__name__}: {exc}',n_poles=len(model.s))


def legacy_pencil_setup(y, dy, dt, frequencies, start, arm, n3, x36):
    """Preserve the original setup's values, check order and raised exceptions."""
    import jax
    import jax.numpy as jnp
    n = len(y)
    with n3.settings(arm) as rd:
        model = rd.identify(y,dt,start,n,freq_max=12e9,guard=.9,sv_rel=1e-6,unit_tol=1e-6)
    fun,config = x36.make_pencil(y[start:],dt,model)
    yy = jnp.asarray(y)
    poles,mask,status,arg,count = x36.rj.host_poles(lambda _:model.s,yy[start:],len(model.s),dt,frequencies)
    if int(status)!=x36.rj.STATUS_OK:
        raise RuntimeError(f'host_poles status={int(status)}')
    nominal_poles = np.asarray(fun(yy[start:]))
    pole_error = float(np.max(abs(nominal_poles-model.s)/abs(model.s)))
    if not pole_error<=1e-7:
        raise RuntimeError(f'round36 nominal pole reproduction failed: {pole_error}')
    def arm_a(v):
        """Use the original fixed pencil with the VP correction disabled."""
        return x36.s11(x36.rj.completion(v,dt,frequencies,start,fun(v[start:]),mask,arg,
                                       mutation='poles_constant'),dt,frequencies)
    nominal = np.asarray(x36.s11(x36.rj.completion(yy,dt,frequencies,start,poles,mask,arg),dt,frequencies))
    direct = np.asarray(jax.device_get(jax.block_until_ready(arm_a(yy))))
    direct_error = float(np.max(abs(direct-nominal)/abs(nominal)))
    if not direct_error<=1e-10:
        raise RuntimeError(f'round36 direct reproduction failed: {direct_error}')
    return model,fun,config,yy,poles,nominal,direct,direct_error,pole_error,arm_a


def diagnostic_relative(value, reference):
    """Keep a diagnostic denominator from changing a study route's outcome."""
    if not np.isfinite(reference) or abs(reference)==0:
        return 'undefined (zero or nonfinite denominator)'
    result = float(abs(value-reference)/abs(reference))
    return result if np.isfinite(result) else 'undefined (nonfinite value)'
