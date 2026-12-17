"""Reduce openEMS port and Meep field records at signed offsets in half-widths."""
import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv, json
from pathlib import Path
import numpy as np
from round5_common import dft, roundoff_floor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/round30d_results"))
    args = parser.parse_args()
    HERE = args.out
    HERE.mkdir(parents=True, exist_ok=True)
    O2 = args.root / "openems-cavity"
    M4, M5, M6 = [args.root / name for name in ("meep-stage4","meep-stage5","meep-new")]
    DELTAS=(-20,-10,-5,-2,-1,0,1,2,5,10,20);MULTS=(1,2,3,4,5)

    checks={}

    def eps_pred(x,d):return float(np.exp(-x)*abs(1+x*(1+1j*d)))

    def spectra(rec,f,T=None):
        v=dft(rec['u_time'],rec['voltage'],f,T);i=dft(rec['i_time'],rec['current'],f,T);return (v-50*i)/(v+50*i)


    recs={k:dict(np.load(O2/k/'port_record.npz')) for k in ['nominal','h_plus','h_minus','half_plus','half_minus']}
    repro={}
    for k,r in recs.items():
        s=spectra(r,r['freqs_hz']);repro[k]=float(np.max(abs(s-r['S'])/abs(r['S'])))
    checks['openems_S_reproduction_max_relative']=repro
    ref=json.loads((O2/'reference.json').read_text());plan=json.loads((O2/'step_plan.json').read_text())
    h=plan['h'];hh=plan['h_half']


    import e1_completion as ec
    ec.NYQUIST_GUARD=.9
    t=recs['nominal']['u_time'];dt=float(np.median(np.diff(t)));lo,hi=len(t)//2,len(t)
    model=ec.identify(recs['nominal']['voltage'][:,None],dt,lo,hi,f_max=12e9)
    C0=299792458.;target=C0/(2*np.sqrt(2.2))*np.sqrt((1/.024)**2+(1/.023)**2)
    idx=np.flatnonzero((model.s.imag>0)&(model.s.real<0));kk=int(idx[np.argmin(abs(model.s[idx].imag/(2*np.pi)-target))])
    reid=dict(frequency_hz=float(model.s[kk].imag/(2*np.pi)),alpha_per_s=float(-model.s[kk].real),poles=len(model.s),window_steps=[lo,hi])
    checks['openems_identification']=dict(stored=ref,reidentified=reid,rel_diff_f=abs(reid['frequency_hz']/ref['frequency_hz']-1),rel_diff_alpha=abs(reid['alpha_per_s']/ref['alpha_per_s']-1),
        used='stored reference.json (round14 o2_openems.pole on the nominal full record)')
    fres=ref['frequency_hz'];alpha=ref['alpha_per_s'];tau=1/alpha;hw=alpha/(2*np.pi)
    rows=[]
    def ds(p,m,f,step,T=None):return (spectra(p,f,T)-spectra(m,f,T))/(2*step)
    fb=np.array([fres+d*hw for d in DELTAS])
    dref=ds(recs['h_plus'],recs['h_minus'],fb,h);d0=abs(dref[DELTAS.index(0)])
    for x in MULTS:
        T=x*tau;dT=ds(recs['h_plus'],recs['h_minus'],fb,h,T);dTh=ds(recs['half_plus'],recs['half_minus'],fb,hh,T)
        for j,d in enumerate(DELTAS):
            err=abs(dT[j]-dref[j]);r=err/abs(dref[j]);e=eps_pred(x,d);floor=abs(dT[j]-dTh[j]);rel=20*np.log10(abs(dref[j])/d0)
            rows.append(dict(solver='openEMS',structure='cavity_Qd1000',delta_hwhm=d,T_over_tau=x,T_s=T,f_bin_hz=fb[j],r=r,eps=e,r_over_eps=r/e,abs_err=err,
                dS_ref_rel_fres_db=rel,noise_floor_abs=floor,noise_floor_rel=floor/abs(dref[j]),counted=bool(err>10*floor),dominated=bool(rel>=-20),floor_rule='|dS_h(T)-dS_h/2(T)|'))

    boards=json.loads((M5/'references.json').read_text())['boards']
    meep_src={300:(M4/'q300_reference_modes.npz',None,3e-4),1000:(M4/'q1000_reference_modes.npz',None,3e-4),3000:(M5/'q3000_reference_traces.npz',M6/'reference_h3e-05.npz',3e-5)}
    meep_info={}
    for q,(nomp,pmp,H) in meep_src.items():
        with np.load(nomp) as z:tr=z['trace'];tp=z['trace_plus'];tm=z['trace_minus'];vers=(str(z['meep_version']),str(z['numpy_version']))
        if pmp is not None:
            with np.load(pmp) as z:tp=z['trace_plus'];tm=z['trace_minus'];vers2=(str(z['meep_version']),str(z['numpy_version']))
        pole=next(b for b in boards if b['q_d']==q)['pole'];f=pole['frequency_meep'];a=pole['alpha_meep'];tau=1/a;hw=a/(2*np.pi)
        R=min(tp[-1,0].real,tm[-1,0].real)
        meep_info[q]=dict(nominal=str(nomp),plus_minus=str(pmp or nomp),h=H,pole=pole,tau_meep=tau,versions=vers,record_ends=[float(tr[-1,0].real),float(tp[-1,0].real),float(tm[-1,0].real)],
            first_sample_t=float(tp[0,0].real),max_abs_imag_trace=float(max(abs(tp[:,1].imag).max(),abs(tm[:,1].imag).max())))
        fb=np.array([f+d*hw for d in DELTAS])
        def E(trc,T=None):return dft(trc[:,0].real,trc[:,1],fb,T,1)
        Epf,Emf=E(tp),E(tm);dref=(Epf-Emf)/(2*H);d0=abs(dref[DELTAS.index(0)])
        for x in MULTS:
            T=x*tau;assert T<R
            Ep,Em=E(tp,T),E(tm,T);dT=(Ep-Em)/(2*H)
            for j,d in enumerate(DELTAS):
                err=abs(dT[j]-dref[j]);r=err/abs(dref[j]);e=eps_pred(x,d);rel=20*np.log10(abs(dref[j])/d0)
                floor_rel_T=roundoff_floor(Ep[j],Em[j],H,dT[j]);floor=floor_rel_T*abs(dT[j])
                floor_full=roundoff_floor(Epf[j],Emf[j],H,dref[j])*abs(dref[j])
                rows.append(dict(solver='Meep',structure=f'2D_cavity_Qd{q}',delta_hwhm=d,T_over_tau=x,T_s=T,f_bin_hz=fb[j],r=r,eps=e,r_over_eps=r/e,abs_err=err,
                    dS_ref_rel_fres_db=rel,noise_floor_abs=floor,noise_floor_rel=floor/abs(dref[j]),counted=bool(err>10*floor),dominated=bool(rel>=-20),
                    floor_rule='roundoff_floor(E+(T),E-(T),h,dS_T)*|dS_T|',counted_if_full_record_floor=bool(err>10*floor_full)))
    checks['meep']=meep_info
    keys=list(rows[-1].keys())
    with (HERE/'per_pair.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=keys,lineterminator='\n',extrasaction='ignore',restval='');w.writeheader();w.writerows(rows)
    (HERE/'checks.json').write_text(json.dumps(checks,indent=2,default=lambda v:np.asarray(v).tolist())+'\n')

if __name__ == '__main__':
    main()
