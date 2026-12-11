"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from theory import complex_tails

PARAMS=('theta_1','theta_2');RUNGS=(1,1.5,2,3,4,5,6,7,8)


def relative(a,b):
    with np.errstate(divide='ignore',invalid='ignore'):
        return abs(a-b)/abs(b)


def quotient(c,g,z0,f,dt):
    half=np.exp(1j*np.pi*f*dt)
    v,i=c[:,0],z0*half*c[:,1];dv,di=g[:,0],z0*half*g[:,1]
    a=v+i;b=v-i
    return b/a,((dv-di)*a-b*(dv+di))/a**2


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);p.add_argument('--references',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    import jax
    import jax.numpy as jnp
    import e3_completion_jax as e3
    jax.config.update('jax_enable_x64',True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    all_summary=[];all_tc=[];all_rungs=[];audits=[]
    for q in (300,1000,3000):
        start=time.monotonic()
        ref=np.load(a.references/f'q{q}'/'reference.npz')
        info=json.loads((a.references/f'q{q}'/'reference.json').read_text())
        with np.load(a.records/f'q{q}'/'e4_record.npz') as d:
            dt=float(d['dt']);n=int(d['n_R']);z0=float(d['port_z0_ohm']);freq=ref['freqs_hz']
            for param in PARAMS:
                def get(name):return ref[f'{name}__{param}']
                meta=info['parameters'][param];slow=meta['tau_s_rule']['primary_largest_over_all_kept'];tau=slow['tau_s_s'];t0=meta['residue_time_origin_s']
                y=jnp.asarray(d[f'primal_series__{param}']);dy=jnp.asarray(d[f'tangent_series__{param}'])
                def plain(y):
                    c=e3.plain_dft(y,dt,freq)
                    return e3.s11_from_spectra(c,z0=z0,freqs=freq,dt=dt),c
                calc=jax.jit(lambda y,dy:jax.jvp(plain,(y,),(dy,)))
                (sr,cr),(gr,gcr)=jax.block_until_ready(calc(y,dy))
                sr,cr,gr,gcr=map(np.asarray,(sr,cr,gr,gcr))
                # Exact same reference pipeline, but save any numerical difference.
                audit=dict(q_d=q,parameter=param,full_R_s11_max_abs_difference=float(abs(sr-get('s11_plain_R')).max()),full_R_gradient_max_abs_difference=float(abs(gr-get('g_plain_R')).max()))
                if not np.allclose(sr,get('s11_plain_R'),rtol=2e-5,atol=2e-7) or not np.allclose(gr,get('g_plain_R'),rtol=2e-5,atol=2e-7):raise RuntimeError(f'plain R mismatch: {audit}')
                audits.append(audit)
                c_ref,gc_ref=get('spectra_reference'),get('spectra_gradient')
                qs,qg=quotient(c_ref,gc_ref,z0,freq,dt)
                audit['reference_quotient_s11_max_abs_difference']=float(abs(qs-get('s11_reference')).max())
                audit['reference_quotient_gradient_max_abs_difference']=float(abs(qg-get('g_reference')).max())
                refs={'s11':(get('s11_reference'),get('g_reference'),get('value_floor_per_bin'),get('gradient_floor_per_bin')),
                      'voltage':(c_ref[:,0],gc_ref[:,0],relative(cr[:,0],c_ref[:,0]),relative(gcr[:,0],gc_ref[:,0]))}
                mask=~get('excluded_prediction_modes');s=get('poles')[mask];c=get('residues_at_window_start')[mask,:2];ds=get('ds_dtheta')[mask];dc=get('dr_dtheta_at_window_start')[mask,:2]
                rows={k:[] for k in refs};resbin=int(np.argmin(abs(freq-slow['f_hz'])))
                for multiple in RUNGS:
                    nc=int(np.ceil(multiple*tau/dt));T=nc*dt
                    if nc>n:continue
                    (sv,cv),(gv,gcv)=jax.block_until_ready(calc(y[:nc],dy[:nc]));sv,cv,gv,gcv=map(np.asarray,(sv,cv,gv,gcv))
                    tail,dtail=complex_tails(2*np.pi*freq,T,s,c,ds,dc,time_origin=t0)
                    ps,pg=quotient(c_ref[:,:2]-tail,gc_ref[:,:2]-dtail,z0,freq,dt)
                    measured={'s11':(sv,gv),'voltage':(cv[:,0],gcv[:,0])}
                    # Subtract quotient of reference spectra, so complex64 assembly
                    # roundoff is not falsely attributed to a predicted modal tail.
                    predicted={'s11':(abs(ps-qs)/abs(get('s11_reference')),abs(pg-qg)/abs(get('g_reference'))),
                               'voltage':(abs(tail[:,0])/abs(c_ref[:,0]),abs(dtail[:,0])/abs(gc_ref[:,0]))}
                    for obs,(vr,gg,fv,fg) in refs.items():
                        mv,mg=measured[obs];ev,eg=relative(mv,vr),relative(mg,gg);pv,pg=predicted[obs]
                        cvmask=np.isfinite(ev)&(ev>=10*fv);cgmask=np.isfinite(eg)&(eg>=10*fg)
                        rv=pv/ev;rg=pg/eg
                        okv=np.isfinite(rv)&(rv>=1/1.5)&(rv<=1.5);okg=np.isfinite(rg)&(rg>=.5)&(rg<=2)
                        for k,f in enumerate(freq):
                            rows[obs].append(dict(q_d=q,parameter=param,observable=obs,tau_multiple=multiple,T_s=T,T_over_tau=T/tau,n_samples=nc,frequency_hz=f,value_measured=ev[k],value_predicted=pv[k],value_floor=fv[k],value_counts=bool(cvmask[k]),value_within_factor_1p5=bool(okv[k]),gradient_measured=eg[k],gradient_predicted=pg[k],gradient_floor=fg[k],gradient_counts=bool(cgmask[k]),gradient_within_factor_2=bool(okg[k])))
                        all_rungs.append(dict(q_d=q,parameter=param,observable=obs,tau_multiple=multiple,value_count=int(cvmask.sum()),value_within=int((cvmask&okv).sum()),gradient_count=int(cgmask.sum()),gradient_within=int((cgmask&okg).sum())))
                        ratio=eg[resbin]/ev[resbin];expected=1+slow['decay_per_s']*T
                        all_tc.append(dict(q_d=q,parameter=param,observable=obs,tau_multiple=multiple,T_s=T,mode_frequency_hz=slow['f_hz'],bin_frequency_hz=freq[resbin],detuning_hz=freq[resbin]-slow['f_hz'],gradient_over_value=ratio,one_plus_alpha_T=expected,ratio_to_prediction=ratio/expected,value_counts=bool(cvmask[resbin]),gradient_counts=bool(cgmask[resbin]),counts=bool(cvmask[resbin]&cgmask[resbin]),within_factor_1p5=bool(1/1.5<=ratio/expected<=1.5)))
                for obs,rr in rows.items():
                    save_csv(a.out/f'q{q}_{param}_{obs}_points.csv',rr)
                    for test,countkey,matchkey in [('T-a','gradient_counts','gradient_within_factor_2'),('T-b','value_counts','value_within_factor_1p5')]:
                        count=sum(r[countkey] for r in rr);within=sum(r[countkey] and r[matchkey] for r in rr)
                        all_summary.append(dict(q_d=q,parameter=param,observable=obs,test=test,counting_points=count,within_factor=within,fraction=within/count if count else float('nan'),required_fraction=.9))
                    tt=[r for r in all_tc if r['q_d']==q and r['parameter']==param and r['observable']==obs];count=sum(r['counts'] for r in tt);within=sum(r['counts'] and r['within_factor_1p5'] for r in tt)
                    all_summary.append(dict(q_d=q,parameter=param,observable=obs,test='T-c',counting_points=count,within_factor=within,fraction=within/count if count else float('nan'),required_fraction=''))
                    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
                    for ax,kind in zip(axs,('value','gradient')):
                        # Faint lines retain every frequency; bold line is the nearest
                        # slow-mode bin. Point CSV carries every individual value/floor.
                        for fi,f in enumerate(freq):
                            subset=[r for r in rr if r['frequency_hz']==f];x=[r['T_over_tau'] for r in subset]
                            ax.semilogy(x,[r[kind+'_measured'] for r in subset],color='C0',alpha=.045,lw=.5)
                            ax.semilogy(x,[r[kind+'_predicted'] for r in subset],color='C1',alpha=.045,lw=.5)
                        sub=[r for r in rr if r['frequency_hz']==freq[resbin]];x=[r['T_over_tau'] for r in sub]
                        ax.semilogy(x,[r[kind+'_measured'] for r in sub],'o-',label='Measured, slow-mode bin',color='C0',ms=3)
                        ax.semilogy(x,[r[kind+'_predicted'] for r in sub],'s--',label='Predicted, slow-mode bin',color='C1',ms=3)
                        ax.semilogy(x,[10*r[kind+'_floor'] for r in sub],':',color='gray',label='10 × per-bin floor')
                        ax.set(xlabel='T / tau_s',ylabel=f'Relative {kind} error');ax.grid(alpha=.2);ax.legend(fontsize=7)
                    fig.suptitle(f'Qd={q}, {param}, {obs}; faint curves: all 251 bins')
                    fig.savefig(a.out/f'q{q}_{param}_{obs}.png',dpi=130);plt.close(fig)
                print(q,param,'done',time.monotonic()-start,flush=True)
                del y,dy
                jax.clear_caches()
        save_csv(a.out/'summary.csv',all_summary);save_csv(a.out/'rung_summary.csv',all_rungs);save_csv(a.out/'T_c_resonance.csv',all_tc)
        (a.out/'audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    (a.out/'method.json').write_text(json.dumps(dict(primary_observable='s11',supplemental_observable='voltage',s11_prediction='continuous V/I modal tails propagated through exact quotient and its derivative',reference_root=str(a.references),record_root=str(a.records),numpy=np.__version__,jax=jax.__version__,rungs=RUNGS),indent=2)+'\n')

if __name__=='__main__':main()
