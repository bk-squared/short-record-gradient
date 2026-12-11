"\nNo FDTD and no fitted correction to the law. G2: same current-main public\nHarminv identification/window/channel; capture ALL candidate poles used by its\njoint amplitude fit, then apply E3-prime's frozen Kaufman/Gauss-Newton implicit\nJVP and differentiable residue refit (t_attempt2.py:32-37). Meep: native Harminv\nidentification and complex amplitudes at theta and theta +/- 3e-4 on the SAME\nnominal reference window. Convert residues to record origin before dlnr."

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
C0 = 299792458.
UNIT = 1e-3
H = 3e-4


def pack(x):
    if isinstance(x, complex):
        return {'re': x.real, 'im': x.imag}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return pack(x.item())
    raise TypeError(type(x).__name__)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=pack, allow_nan=False)+'\n')


def implicit_jvp(y, dy, poles, t):
    """E3-prime equations, no pole value refinement; one reference channel.

    Dimensionless ns coordinates avoid ill-scaled seconds. Positive-real poles
    are anchored at window end exactly as public Harminv amplitudes. The column
    scaling changes conditioning, not the least-squares model. No rank retuning.
    """
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    assert jax.default_backend() == 'cpu'
    anchors = np.where(poles.real > 0, t[-1], 0.)
    B = np.exp((t[:, None]-anchors)*poles)
    norms = np.linalg.norm(B, axis=0)
    Bn = B/norms
    Q, _ = np.linalg.qr(Bn, mode='reduced')
    c_scaled = np.linalg.lstsq(Bn, y, rcond=None)[0]
    D = (t[:, None]-anchors)*Bn*c_scaled
    A = D-Q@(Q.conj().T@D)
    # E3-prime uses 1/RMS weights. For one channel it cancels from both sides.
    anorms = np.linalg.norm(A, axis=0)
    inverse = np.linalg.pinv(A/anorms)/anorms[:, None]
    s0 = jnp.asarray(poles)
    tj, anchorsj = jnp.asarray(t), jnp.asarray(anchors)
    invj = jax.lax.stop_gradient(jnp.asarray(inverse))
    def fit(v):
        s = s0+invj@(v-jax.lax.stop_gradient(v))
        b = jnp.exp((tj[:, None]-anchorsj)*s)
        norm = jnp.linalg.norm(b, axis=0)
        q, r = jnp.linalg.qr(b/norm, mode='reduced')
        coef = jnp.linalg.solve(r, q.conj().T@v)/norm
        c = coef*jnp.exp(-anchorsj*s)
        return s, c
    (s,c),(ds,dc) = jax.block_until_ready(jax.jvp(fit,(jnp.asarray(y),),(jnp.asarray(dy),)))
    s,c,ds,dc = map(np.asarray,(s,c,ds,dc))
    # Independent linearized normal-equation check for the residue JVP.
    coef = c*np.exp(anchors*poles)*norms
    dB = (t[:, None]-anchors)*Bn*ds
    resid = y-Bn@coef
    dcoef = np.linalg.solve(Bn.conj().T@Bn, Bn.conj().T@(dy-dB@coef)+dB.conj().T@resid)
    dc_check = (dcoef-coef*anchors*ds)/norms*np.exp(-anchors*poles)
    np.testing.assert_allclose(dc, dc_check, rtol=1e-6, atol=1e-7)
    return s,c,ds,dc,dict(basis_condition=float(np.linalg.cond(Bn)),
        projected_jacobian_condition=float(np.linalg.cond(A/anorms)),
        relative_fit_residual=float(np.linalg.norm(resid)/np.linalg.norm(y)),
        implicit_tangent_relative_residual=float(np.linalg.norm(A@ds-dy)/np.linalg.norm(dy)),
        residue_jvp_check_relative=float(np.linalg.norm(dc-dc_check)/np.linalg.norm(dc)),
        jax_version=jax.__version__,backend=jax.default_backend())


def smoke():
    # Exact conjugate-pair signal with independently known pole and residue JVP.
    t=np.linspace(0,10,1001); s=np.array([-.3+3j,-.3-3j]); ds=np.array([.02+.4j,.02-.4j])
    c=np.array([1+.2j,1-.2j]); dc=np.array([.1+.05j,.1-.05j]); B=np.exp(t[:,None]*s)
    y=(B@c).real; dy=(B@(dc)+(t[:,None]*B)@(ds*c)).real
    ss,cc,dss,dcc,_=implicit_jvp(y,dy,s,t)
    for actual,expected in ((ss,s),(cc,c),(dss,ds),(dcc,dc)):
        np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-10)
    T=np.array([1.,2.,8.]); alpha=.3
    np.testing.assert_allclose(np.exp(-alpha*T)*abs(1+T*ds[0]/(ds[0]/alpha)),(1+alpha*T)*np.exp(-alpha*T))
    print('synthetic implicit pole/residue JVP and residue-free formula checks passed',flush=True)


def g2(a):
    fmeta=json.loads((HERE/'round8_results/g2/frozen_bins.json').read_text())
    spec=importlib.util.spec_from_file_location('round10_reference_harminv',a.g2_source)
    hm=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hm;spec.loader.exec_module(hm)
    captured={};original=hm._fit_mode_amplitudes
    def capture(y,s,dt):
        captured.update(poles=s.copy(),coefficients=original(y,s,dt))
        return captured['coefficients']
    hm._fit_mode_amplitudes=capture
    with np.load(a.g2/'reference.npz') as z:
        dt=float(z['dt']);lo,hi=fmeta['identification']['window_steps'];ch=fmeta['identification']['channel']
        y=np.asarray(z['y'][lo:hi,ch],float);dy=np.asarray(z['dy'][lo:hi,ch],float)
    modes=hm.harminv(y,dt,*fmeta['band_hz']);hm._fit_mode_amplitudes=original
    mode=min(modes,key=lambda m:abs(m.freq-fmeta['mode']['freq']))
    for key in ('freq','decay','amplitude'):
        np.testing.assert_allclose(getattr(mode,key),fmeta['mode'][key],rtol=1e-6)
    poles=captured['poles'];k=int(np.argmin(abs(poles-(-mode.decay+2j*np.pi*mode.freq))))
    s,c,ds,dc,diag=implicit_jvp(y,dy,poles*1e-9,np.arange(len(y))*dt*1e9)
    np.testing.assert_allclose(c,captured['coefficients'],rtol=1e-6,atol=1e-6)
    s,ds=s/1e-9,ds/1e-9;t0=lo*dt
    r=c[k]*np.exp(-s[k]*t0);dlnr=dc[k]/c[k]-t0*ds[k]
    np.savez(a.out/'g2_modes.npz',s=s,c=c,ds=ds,dc=dc,time_origin_s=t0,selected_index=k)
    write(a.out/'g2_identification.json',dict(method='public Harminv + frozen-Jacobian implicit JVP',
        derivative_approximation='E3-prime Kaufman/Gauss-Newton; residual-proportional pole terms omitted',
        source_file=str(a.g2_source),source_sha256=hashlib.sha256(a.g2_source.read_bytes()).hexdigest(),
        source_record=str(a.g2/'reference.npz'),channel=ch,window_steps=[lo,hi],dt_s=dt,
        time_origin_s=t0,record_origin='sample index zero, as E3-prime',all_candidate_poles=len(s),
        reported_modes=[m._asdict() for m in modes],selected_index=k,diagnostics=diag,
        parameter='ln substrate epsilon_r; sigma fixed',s=s[k],ds=ds[k],c_window=c[k],dc_window=dc[k],r_origin=r,dlnr=dlnr,
        residue_observable='raw reference identification probe channel 0; measured error is assembled S11 gradient'))
    rows=[r for r in csv.DictReader((HERE/'round8_results/g2/law.csv').open()) if float(r['offset_halfwidths'])==0]
    return finish(a.out,'g2',s[k],ds[k],dlnr,fmeta['frequency_hz'],rows,'requested_tau_multiple','prediction',dict(numpy_version=np.__version__,jax_version=diag['jax_version']))


def meep(a):
    import meep as mp
    assert mp.__version__=='1.34.0' and np.__version__=='1.26.4'
    f=C0/(2*np.sqrt(2.2))*np.sqrt((1/.024)**2+(1/.023)**2)*UNIT/C0
    har=mp.Harminv(mp.Ez,mp.Vector3(5,3),f,.35*f)
    z=np.load(a.meep);tr=z['trace'];window=[float(tr[-1,0].real/2),float(tr[-1,0].real)]
    fits=[]
    for label in ('trace','trace_plus','trace_minus'):
        trace=z[label];t=trace[:,0].real;y=trace[:,1];mask=(t>=window[0])&(t<=window[1]);tw=t[mask];v=y[mask]
        bands=mp.py_do_harminv(v.tolist(),float(np.median(np.diff(tw))),f-.175*f,f+.175*f,100,
            har.spectral_density,har.Q_thresh,har.rel_err_thresh,har.err_thresh,har.rel_amp_thresh,har.amp_thresh)
        modes=[b for b in bands if b[0].real>0 and b[0].imag<0];assert modes
        b=min(modes,key=lambda b:abs(b[0].real-f))
        # Conjugate Meep's exp(-i omega t) pole/residue for formula exp(+i omega t).
        s=complex(2*np.pi*(b[0].imag+1j*b[0].real));c=complex(b[1]).conjugate();t0=float(tw[0]);r=c*np.exp(-s*t0)
        fits.append(dict(label=label,s=s,c_window=c,r_origin=r,first_sample=t0,last_sample=float(tw[-1]),
            sample_count=len(tw),harminv_error=complex(b[2]),modes=[dict(frequency=complex(x[0]),amplitude=complex(x[1]),error=complex(x[2])) for x in modes]))
    s=fits[0]['s'];sp,sm=[x['s'] for x in fits[1:]];rp,rm=[x['r_origin'] for x in fits[1:]]
    ds=(sp-sm)/(2*H)
    # Central difference of complex log, with the local phase difference unwrapped.
    dlnr=(np.log(abs(rp)/abs(rm))+1j*np.angle(rp/rm))/(2*H)
    rows=[r for r in csv.DictReader((HERE/'round5_results/meep/law.csv').open()) if r['q_d']=='300']
    np.testing.assert_allclose(s.imag/(2*np.pi),float(rows[0]['frequency_hz'])*UNIT/C0,rtol=1e-8)
    np.testing.assert_allclose(-s.real,UNIT/C0/float(rows[0]['tau_s']),rtol=1e-8)
    write(a.out/'meep_identification.json',dict(method='native Meep Harminv frequency and amplitude; central difference of complex log residue',
        source_record=str(a.meep),h=H,parameter='material-grid weight theta=0.5 +/- h',window_meep=window,
        time_origin='native Harminv first retained sample, then r=c exp(-s*t0) to time zero',
        sign='conjugate native negative-frequency pole and residue for positive-frequency formula; ratios invariant under consistent conjugation',
        meep_version=mp.__version__,numpy_version=np.__version__,fits=fits,
        s_meep=s,ds_meep=ds,s_per_s=s*C0/UNIT,ds_per_s=ds*C0/UNIT,dlnr=dlnr,
        signed_log_phase_difference_rad=float(np.angle(rp/rm)),delta_omega_over_alpha=float(abs((sp-sm).imag)/(2*(-s.real)))))
    return finish(a.out,'meep_q300',s*C0/UNIT,ds*C0/UNIT,dlnr,float(rows[0]['frequency_hz']),rows,'tau_multiple','L',dict(meep_version=mp.__version__,numpy_version=np.__version__))


def finish(out,name,s,ds,dlnr,freq,old,multiple,oldlaw,versions):
    alpha=-s.real;omega=2*np.pi*freq;kappa=1/(1+alpha*dlnr/ds);denom=dlnr+ds/(1j*omega-s)
    rows=[]
    for x in old:
        T=float(x['T_s']);full=float(np.exp(-alpha*T)*abs(1+T*ds/denom));measured=float(x['measured']);ratio=measured/full
        rows.append(dict(structure=name,tau_multiple=float(x[multiple]),T_s=T,frequency_hz=freq,
            measured=measured,old_L=float(x[oldlaw]),old_ratio=float(x['ratio']),full_prediction=full,measured_over_full=ratio,
            floor=float(x['floor']),counts=x['counts']=='True',within_bar=.9<=ratio<=1.1,**versions))
    with (out/f'{name}_law.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    result=dict(structure=name,s_per_s=s,ds_per_s=ds,dlnr=dlnr,kappa=kappa,abs_kappa=abs(kappa),
        alpha_per_s=alpha,frequency_hz=freq,detuning_over_alpha=(omega-s.imag)/alpha,
        counting_rungs=sum(x['counts'] for x in rows),within_bar=sum(x['counts'] and x['within_bar'] for x in rows),
        ratio_range=[min(x['measured_over_full'] for x in rows),max(x['measured_over_full'] for x in rows)],
        **versions)
    write(out/f'{name}_summary.json',result);print(name,json.dumps(result,default=pack),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--g2',type=Path,required=True)
    p.add_argument('--g2-source',type=Path,required=True);p.add_argument('--meep',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();smoke();summaries=[g2(a),meep(a)]
    write(a.out/'summary.json',dict(structures=summaries,wall_s=time.monotonic()-start,attempts_per_structure=1,new_fdtd=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,name in zip(axs,('g2','meep_q300')):
        rows=list(csv.DictReader((a.out/f'{name}_law.csv').open()));x=[float(r['tau_multiple']) for r in rows]
        ax.axhspan(.9,1.1,color='green',alpha=.12,label='Declared [0.9, 1.1]')
        ax.plot(x,[float(r['old_ratio']) for r in rows],'s--',label='Measured / L')
        ax.plot(x,[float(r['measured_over_full']) for r in rows],'o-',label='Measured / full')
        ax.set(title=name,xlabel='T / tau (requested)',ylabel='Ratio');ax.grid(alpha=.2);ax.legend()
    fig.savefig(a.out/'full_formula_ratios.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
