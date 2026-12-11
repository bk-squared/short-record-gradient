"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import math
from pathlib import Path
import resource
import time
import numpy as np
from r21_common import write,csvwrite,energy_capture,identify_mode,chunked_steps


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    import jax
    import jax.numpy as jnp
    import h_smoke as hs
    import e4_scene as es
    import e4_run as er
    import e2_run
    from comparator import reference_check,tangent_check
    import s11_analyse as spectra
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    jax.config.update('jax_enable_x64',False)
    sim,info=hs.build(('e4_0p5',(6.,7.5,0.),.5),8402.165)
    grid=sim._build_nonuniform_grid();dt=float(grid.dt)
    f_seed=6.084571923519347e9;tau_seed=2.6289452213176485e-7
    n=chunked_steps(16.5*tau_seed,dt);stride=max(1,math.floor(1/(20*f_seed*dt)))
    eps,sig,fill,_=es.fill_realized(sim,grid)
    smoke_meta=[]
    smoke=e2_run.make_observables(sim,512,np.array([f_seed]),jnp.asarray(eps),jnp.asarray(sig),jnp.asarray(fill),'eps',smoke_meta)
    bare=jax.block_until_ready(smoke(jnp.float32(0)))
    with energy_capture(stride) as saved:
        observed=jax.block_until_ready(smoke(jnp.float32(0)))
        smoke_energy=np.asarray(saved[-1])
    equal=all(np.array_equal(np.asarray(x),np.asarray(z)) for x,z in zip(bare,observed))
    write(a.out/'observer_smoke.json',dict(steps=512,all_native_observables_bit_identical=equal,energy_shape=smoke_energy.shape,finite=bool(np.isfinite(smoke_energy).all())))
    if not equal or not np.isfinite(smoke_energy).all():raise RuntimeError('energy observer smoke failed')
    meta=[];f=e2_run.make_observables(sim,n,np.array([f_seed]),jnp.asarray(eps),jnp.asarray(sig),jnp.asarray(fill),'eps',meta)
    def solve(theta):
        with energy_capture(stride) as energies:
            result=f(theta)
            return result,energies[-1]
    print('ENERGY_STOP_REFERENCE_START',n,dt,stride,flush=True)
    t=time.monotonic();(primal,energy),(tangent,_)=jax.block_until_ready(jax.jvp(solve,(jnp.float32(0),),(jnp.float32(1),)));solve_s=time.monotonic()-t
    pm=e2_run.port_meta(meta[-1][0]);names=[x['name'] for x in info['channels']]
    y=er._channels(np.asarray(primal[0]),names,pm)[0];dy=er._channels(np.asarray(tangent[0]),names,pm)[0]
    energy=np.asarray(energy);et=np.arange(len(energy))*stride*dt
    np.savez(a.out/'reference.npz',y=y,dy=dy,energy=energy,energy_time_s=et,dt=dt,accumulator_S=np.asarray(primal[1]),accumulator_g=np.asarray(tangent[1]))
    write(a.out/'acquisition.json',dict(steps=n,dt_s=dt,stride_steps=stride,energy_columns=['E_integer_squared_plus_H_cross_time','native_sum_diagnostic'],energy_time_origin='step index n*dt; E^n, H^(n-1/2) and H^(n+1/2)',solve_wall_s=solve_s,scene=info,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device_memory=jax.devices()[0].memory_stats()))
    mode=identify_mode(y[:,-3:],dt,f_seed);alpha=mode['alpha_per_s'];tau=mode['tau_s'];f0=mode['f_hz']
    gate=reference_check(np.array([-alpha+2j*np.pi*f0]),n*dt)
    write(a.out/'reference_gate.json',dict(mode=mode,gate=gate))
    if not gate['reference_passed']:raise RuntimeError('energy-stop acquired reference shorter than identified 16 tau; no crossings counted')
    assert stride*dt<=1/(20*f0)
    pulse=es.make_pulse();source_end=float(pulse.t0+pulse.cutoff*pulse.tau)
    cross=energy[:,0].astype(float);running=np.maximum.accumulate(cross)
    ratio=np.divide(cross,running,out=np.zeros_like(cross),where=running>0)
    eligible=(et>source_end)&(running>0)
    stops={}
    for db in [30,40]:
        hits=np.flatnonzero(eligible&(ratio<=10**(-db/10)))
        if not len(hits):raise RuntimeError(f'no -{db} dB energy crossing')
        k=int(hits[0]);stops[db]=(k,int(k*stride))
    cuts=set(v[1] for v in stops.values())|{n,min(n,math.ceil(12*tau/dt))}
    cuts.update(min(n,max(1,math.ceil(x*tau/dt))) for x in np.linspace(.05,16,160))
    spec=spectra.dft(y[:,:2],dy[:,:2],dt,np.array([f0]),cuts)
    vals={k:spectra.wire(*v,np.array([f0]),dt) for k,v in spec.items()}
    sr,gr=(v[0] for v in vals[n]);w12=min(n,math.ceil(12*tau/dt));sw,gw=(v[0] for v in vals[w12])
    gate=reference_check(np.array([-alpha+2j*np.pi*f0]),n*dt,gw,gr)
    rows=[]
    for db,(k,cut) in stops.items():
        s,g=(v[0] for v in vals[cut]);T=cut*dt;law=(1+alpha*T)*np.exp(-alpha*T);ge=abs(g-gr)/abs(gr)
        rows.append(dict(threshold_db=-db,T_s=T,T_over_tau=T/tau,energy_ratio=float(ratio[k]),previous_energy_ratio=float(ratio[k-1]),S11_magnitude_error_db=float(abs(20*np.log10(abs(s)/abs(sr)))),gradient_relative_error=float(ge),estimate=law,measured_over_estimate=ge/law))
    csvwrite(a.out/'stops.csv',rows)
    curve=[]
    for cut in sorted(cuts):
        s,g=(v[0] for v in vals[cut]);T=cut*dt
        curve.append(dict(T_s=T,T_over_tau=T/tau,gradient_relative_error=float(abs(g-gr)/abs(gr)),estimate=(1+alpha*T)*np.exp(-alpha*T)))
    csvwrite(a.out/'gradient_curve.csv',curve)
    # Full-resolution energy stays in NPZ; compact figure table samples every 100th observation and all crossing neighbours.
    ix=np.unique(np.r_[np.arange(0,len(et),100),[j for k,_ in stops.values() for j in (k-1,k,k+1)]])
    csvwrite(a.out/'energy_curve.csv',[dict(t_s=et[j],T_over_tau=et[j]/tau,cross_time_J=cross[j],native_J=float(energy[j,1]),running_max_J=running[j],energy_db=10*np.log10(max(ratio[j],1e-300))) for j in ix])
    write(a.out/'summary.json',dict(mode=mode,reference=gate,tangent=tangent_check(None),source_end_s=source_end,stop_definition='first crossing after pulse, relative to running maximum INCLUDING excitation; explicit energy-stop exception to comparator stop rule',energy_interval_s=stride*dt,S_ref=sr,g_ref=gr,witness_S_absolute=abs(sw-sr),stops=rows,wall_s=time.monotonic()-started))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    ax[0].plot(et[::100]/tau,10*np.log10(np.maximum(ratio[::100],1e-30)));ax[0].set(xlabel='T / tau',ylabel='Domain energy / running maximum (dB)',ylim=(-140,2))
    ax[1].semilogy([r['T_over_tau'] for r in curve],[max(r['gradient_relative_error'],1e-10) for r in curve],label='measured');ax[1].semilogy([r['T_over_tau'] for r in curve],[r['estimate'] for r in curve],'--',label='(1 + alpha T) exp(-alpha T)');ax[1].set(xlabel='T / tau',ylabel='Relative complex sensitivity error');ax[1].legend()
    for row in rows:
        for aa in ax:aa.axvline(row['T_over_tau'],ls=':',label=str(row['threshold_db']))
    fig.savefig(a.out/'check.png',dpi=160);plt.close(fig)
    print('ENERGY_STOP_DONE',rows,flush=True)


if __name__=='__main__':main()
