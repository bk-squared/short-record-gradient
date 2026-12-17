'MM: existing-record, CPU, fixed-window multimode tail derivative.\n\nFor wire ports use d(Btail/Aref); for two drives use d(Btail @ inv(Aref))\ncolumn 0, output port 1. Aref and its derivative come from the exact native\ncompletion or per-rung renormalization is added. Both signed poles of real\nsignals enter the sum; all passive candidates retained, no amplitude cut.\nTime-zero residues and per-mode complex contributions are saved for audit.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['mm-round17-record-1', 'mm-round17-record-2', 'mm-round17-record-3', 'mm-round17-record-4'])
import argparse,csv,hashlib,importlib.util,json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import comparator as cp
from g2_round10 import write
from round5_common import RUNGS,csvwrite,dft as native_dft
from x16_common import reflected
from s11_analyse import inputs,dft,ROOT
HERE = Path(__file__).resolve().parent
from o2_openems import ec,spectra


def load(p):return json.loads(Path(p).read_text())
def cx(x):return complex(x['re'],x['im'])


def implicit_multi(y,dy,poles,t):
    """Shared-pole, RMS-weighted frozen Kaufman/GN; differentiated LS residues."""
    anchors=np.where(poles.real>0,t[-1],0.)
    B=np.exp((t[:,None]-anchors)*poles);norm=np.linalg.norm(B,axis=0);B/=norm
    Q,_=np.linalg.qr(B,mode='reduced');c=np.linalg.lstsq(B,y,rcond=None)[0]
    residual=y-B@c;rms=np.sqrt(np.mean(abs(y)**2,axis=0));aa=[];rhs=[]
    for j in range(y.shape[1]):
        D=(t[:,None]-anchors)*B*c[:,j];aa.append((D-Q@(Q.conj().T@D))/rms[j]);rhs.append(dy[:,j]/rms[j])
    A=np.concatenate(aa);v=np.concatenate(rhs);an=np.linalg.norm(A,axis=0)
    ds=(np.linalg.pinv(A/an)/an[:,None])@v
    dB=(t[:,None]-anchors)*B*ds
    dc=np.linalg.solve(B.conj().T@B,B.conj().T@(dy-dB@c)+dB.conj().T@residual)
    original=c/norm[:,None]*np.exp(-anchors*poles)[:,None]
    doriginal=(dc-c*(anchors*ds)[:,None])/norm[:,None]*np.exp(-anchors*poles)[:,None]
    return original,ds,doriginal,dict(relative_fit_residual=float(np.linalg.norm(residual)/np.linalg.norm(y)),
      channel_fit_residuals=(np.linalg.norm(residual,axis=0)/np.linalg.norm(y,axis=0)).tolist(),
      basis_condition=float(np.linalg.cond(B)),projected_jacobian_condition=float(np.linalg.cond(A/an)))


def identify(y,dt,lo,hi,fmax,public_band=None):
    if public_band is None:
        model=ec.identify(y,dt,lo,hi,f_max=fmax)
        s=model.s;c=model.c;pred=model.predict(np.arange(lo,hi))
        info=dict(method='unchanged E1 multichannel pencil; rank relative threshold 1e-6; Nyquist guard .9',
                  pencil_rank=model.pencil.rank,decimation=model.D,notes=model.notes)
    else:
        source=Path.cwd()/_public_input('mm-round17-record-1')
        spec=importlib.util.spec_from_file_location('mm_public_harminv',source);hm=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hm;spec.loader.exec_module(hm)
        saved={};orig=hm._fit_mode_amplitudes
        def capture(y,s,dt):
            c=orig(y,s,dt);saved.update(s=s,c=c);return c
        hm._fit_mode_amplitudes=capture
        modes=hm.harminv(y[lo:hi,0],dt,*public_band);hm._fit_mode_amplitudes=orig
        s=saved['s'];c=saved['c'][:,None];pred=np.exp(np.arange(hi-lo)[:,None]*dt*s)@c
        info=dict(method='unchanged G2 public Harminv all joint-fit candidate poles',
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),reported_modes=[m._asdict() for m in modes])
    info.update(window_steps=[lo,hi],window_s=[lo*dt,hi*dt],candidate_poles=len(s),
                growing_or_neutral_excluded=int(sum(s.real>=0)),
                relative_fit_residual=float(np.linalg.norm(y[lo:hi]-pred)/np.linalg.norm(y[lo:hi])))
    return s,c,info


def origin(s,c,ds,dc,t0):
    e=np.exp(-s*t0)[:,None]
    return c*e,(dc-c*(t0*ds)[:,None])*e


def normalization(c,g,dt,f,name,sm=None):
    if name!='notch':
        A=np.array([[(c[0]+50*c[1]*np.exp(1j*np.pi*f*dt))/2]])
        dA=np.array([[(g[0]+50*g[1]*np.exp(1j*np.pi*f*dt))/2]])
    else:
        c=c.reshape(2,4);g=g.reshape(2,4);z=np.array(sm['z0']);scale=np.array(sm['power_scales'])
        A=((c[:,:2]+z*c[:,2:]*np.exp(1j*np.pi*f*dt))*scale/2).T
        dA=((g[:,:2]+z*g[:,2:]*np.exp(1j*np.pi*f*dt))*scale/2).T
    inv=np.linalg.inv(A);return inv[:,0],(-inv@dA@inv)[:,0]


def save_results(out,name,s,r,ds,dr,info,tau,f,ends,gradient,measured,normalizer,ref,gate,baseline=None):
    out.mkdir(parents=True,exist_ok=True);w,dw=normalizer;rows=[];contributions=[]
    def terms(T):
        d=2j*np.pi*f-s;e=np.exp((s-2j*np.pi*f)*T)
        tail=e[:,None]*r/d[:,None]
        dtail=e[:,None]*(dr+r*(ds*(T+1/d))[:,None])/d[:,None]
        return dtail@w+tail@dw
    target=int(np.argmin(abs(s.imag-2*np.pi*f)))
    for mult in RUNGS:
        T=mult*tau;parts=terms(T)/abs(gradient);prediction=float(abs(parts.sum()));actual=measured(T)
        single=float(abs(parts[target]));counts=cp.counting(actual*abs(gradient),ref,gate)
        rows.append(dict(tau_multiple=mult,T_s=T,measured=actual,epsilon_MM=prediction,
          measured_over_MM=actual/prediction,single_mode_same_normalization=single,
          MM_over_single=prediction/single,counts=counts))
        if mult in (1,4,8):
            for k,x in enumerate(parts):contributions.append(dict(pole=k,tau_multiple=mult,normalized_complex_re=float(x.real),normalized_complex_im=float(x.imag),magnitude=float(abs(x))))
    poles=[]
    for k,x in enumerate(s):
        poles.append(dict(pole=k,frequency_hz=float(x.imag/(2*np.pi)),alpha_per_s=float(-x.real),Q=float(abs(x.imag)/(-2*x.real)),
          residue_norm=float(np.linalg.norm(r[k])),residue_per_drive_abs=json.dumps(abs(r[k]).tolist()),
          identification_error_indicator=info['relative_fit_residual'],error_indicator_kind='joint relative reconstruction residual (shared by poles)',
          ds_re=float(ds[k].real),ds_im=float(ds[k].imag)))
    csvwrite(out/'poles.csv',poles);csvwrite(out/'contributions.csv',contributions);csvwrite(out/'law.csv',rows)
    np.savez(out/'modes.npz',s=s,r=r,ds=ds,dr=dr,w=w,dw=dw)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained');xx=[r['tau_multiple'] for r in rows]
    axs[0].semilogy(xx,[r['measured'] for r in rows],'o-',label='measured');axs[0].semilogy(xx,[r['epsilon_MM'] for r in rows],'s-',label='MM');axs[0].legend();axs[0].set(ylabel='Relative gradient error')
    axs[1].plot(xx,[r['measured_over_MM'] for r in rows],'o-');axs[1].axhspan(.8 if name=='notch' else .9,1.25 if name=='notch' else 1.1,alpha=.15,color='green');axs[1].set(ylabel='Measured / MM')
    if min(r['measured_over_MM'] for r in rows)<1e-4:axs[1].set_yscale('log')
    for mult in (1,4,8):
        a=terms(mult*tau)/abs(gradient);axs[2].semilogy(np.arange(len(a)),np.maximum(abs(a),1e-12),'o-',label=f'{mult} tau')
    axs[2].set(xlabel='Pole index',ylabel='Contribution magnitude (display floor 1e-12)');axs[2].legend()
    for ax in axs:ax.grid(alpha=.2)
    for ax in axs[:2]:ax.set_xlabel('T / declared tau')
    fig.suptitle(name+(' — diagnostic' if not any(r['counts'] for r in rows) else ''));fig.savefig(out/'check.png',dpi=150);plt.close(fig)
    report=dict(structure=name,frequency_hz=f,declared_tau_s=tau,identified_passive_poles=len(s),identification=info,
      reference=ref,derivative_gate=gate,reference_gradient=gradient,normalization='d(Btail @ inv(Aref)) output column0; scalar for one port; no incident-tail correction',
      trend=cp.trend(rows,out/'check.png'),single_mode_comparison_range=[min(x['MM_over_single'] for x in rows),max(x['MM_over_single'] for x in rows)],
      stop=cp.stop_metadata('saved port/field traces',None,'No new stopping rule; fixed prefixes of existing records'))
    if baseline:
        report['previous_full_form']=baseline
        report['previous_ratio_relative_changes']=[(x['measured_over_MM']/b-1) for x,b in zip(rows,baseline)]
    write(out/'summary.json',report);print(name,json.dumps(report['trend']),flush=True)


def rfx(name,out):
    key={'patch':'P','notch':'N','cavity':'C'}[name]
    capture=ROOT/_public_input('mm-round17-record-2')
    y,dy,dt,stored_f,f,tau,se,mapper,stored_S,stored_g,src,_=inputs(key,capture)
    sm=None
    if name=='notch':
        sm=load(capture/'reference_broad.json')['save_metadata'][0]
        v=y.reshape(-1,2,4);dv=dy.reshape(-1,2,4)
        b=np.stack([reflected(v[:,j,1],v[:,j,3]*sm['z0'][1]/50,dt,dt/2)*sm['power_scales'][1] for j in range(2)],axis=1)
        db=np.stack([reflected(dv[:,j,1],dv[:,j,3]*sm['z0'][1]/50,dt,dt/2)*sm['power_scales'][1] for j in range(2)],axis=1)
    else:
        b=reflected(y[:,0],y[:,1],dt,dt/2)[:,None];db=reflected(dy[:,0],dy[:,1],dt,dt/2)[:,None]
    if name=='cavity':meta=load(Path(src).parent/'plan.json');lo,hi=meta['identification']['window_steps'];band=None;fmax=10.5e9
    else:
        meta=load(HERE/f'round8_results/{"g2" if name=="patch" else "g3"}/frozen_bins.json');lo,hi=meta['identification']['window_steps'];band=meta['band_hz'] if name=='patch' else None;fmax=7e9
    print(name,'identify',lo,hi,'record',len(y),flush=True)
    s,c,info=identify(b,dt,lo,hi,fmax,band)
    c,ds,dc,diagnostics=implicit_multi(b[lo:hi],db[lo:hi],s*1e-9,np.arange(hi-lo)*dt*1e9);ds/=1e-9
    info['implicit']=diagnostics;info['source_record']=src
    info['pole_derivative_method']='RMS-weighted shared-pole frozen Kaufman/GN; residual-proportional pole terms omitted'
    keep=s.real<0;s,c,ds,dc=s[keep],c[keep],ds[keep],dc[keep]
    r,dr=origin(s,c,ds,dc,lo*dt)
    # Reference duration checked before any ladder DFT, from every passive mode.
    ref=cp.reference_check(s,[(len(y)-1)*dt]);slow=ref['slowest_tau_s'];n=len(y)
    cuts={n};stops={}
    for mult in RUNGS:
        cut=min(int(np.floor(mult*tau/dt))+1,n);cuts.add(cut);stops[mult]=cut
    nw={m:int(np.floor(m*slow/dt))+1 for m in (12,16)}
    for q in nw.values():
        if q<=n:cuts.add(q)
    spec=dft(y,dy,dt,np.array([f]),cuts)
    gg={q:mapper(*x,np.array([f]),dt)[1][0] for q,x in spec.items()}
    ref=cp.reference_check(s,[(n-1)*dt],gg.get(nw[12]),gg.get(nw[16]));gradient=gg[n]
    witness=abs(gg[nw[12]]-gg[nw[16]]) if all(q in gg for q in nw.values()) else None
    gate=cp.tangent_check(None if witness is None else max(witness,64*np.finfo(float).eps*abs(gradient)))
    gate['floor_method']='absolute 12tau-versus-16tau difference; unavailable if either prefix missing'
    k=int(np.argmin(abs(stored_f-f)))
    info['native_gradient_reconstruction_relative_error']=float(abs(gradient-stored_g[k])/abs(stored_g[k]))
    info['native_reference_bin_hz']=float(stored_f[k])
    def measured(T):return float(abs(gg[stops[min(RUNGS,key=lambda m:abs(m*tau-T))]]-gradient)/abs(gradient))
    weights=normalization(spec[n][0][0],spec[n][1][0],dt,f,name,sm)
    baseline=None
    if name=='patch':baseline=[float(x['measured_over_full']) for x in csv.DictReader((HERE/'round16_results/x1/rfx_law.csv').open())]
    save_results(out,name,s,r,ds,dr,info,tau,f,[(n-1)*dt],gradient,measured,weights,ref,gate,baseline)


def openems(out):
    root=ROOT/_public_input('mm-round17-record-3');old=load(HERE/'round14_results/patch/reference.json');h=load(HERE/'round14_results/patch/step_gate.json')['h']
    bounds=load(HERE/'round15_results/identification.json')['fixed_window_s'];labels=['nominal','h_plus','h_minus','half_plus','half_minus'];fits=[];records=[]
    for label in labels:
        z=np.load(root/label/'port_record.npz');rec={k:z[k] for k in z.files};records.append(rec);t=rec['u_time'];dt=float(np.median(np.diff(t)));lo,hi=map(int,np.searchsorted(t,bounds))
        b=reflected(rec['voltage'],rec['current'],dt,float(t[0]-rec['i_time'][0]))[:,None]
        s,c,info=identify(b,dt,lo,hi,3e9);r=c*np.exp(-s*t[lo])[:,None];fits.append((s,r,info))
    s,r,info=fits[0];keep=s.real<0;s=s[keep];r=r[keep];track=[];matched=[]
    for ss,rr,ii in fits[1:]:
        ix,report=cp.track_poles(s,ss);track.append(report);matched.append((ss[ix],rr[ix]))
    ds=(matched[0][0]-matched[1][0])/(2*h);dr=(matched[0][1]-matched[1][1])/(2*h)
    info.update(source_record=str(root),tracking=track,perturbed_identification=[q[2] for q in fits[1:]],fixed_physical_window_s=bounds,h=h,matched_poles=[q[0] for q in matched],matched_origin_residues=[q[1] for q in matched])
    f=old['frequency_hz'];tau=old['tau_s'];ends=[float(z['u_time'][-1]) for z in records];ref=cp.reference_check(s,ends);slow=ref['slowest_tau_s']
    def grad(T=None,half=False):
        a,b=(3,4) if half else (1,2);return (spectra(records[a],[f],T)[0]-spectra(records[b],[f],T)[0])/(h if half else 2*h)
    gradient=grad();g12=grad(12*slow) if min(ends)>=12*slow else None;g16=grad(16*slow) if min(ends)>=16*slow else None
    ref=cp.reference_check(s,ends,g12,g16);target=int(np.argmin(abs(s.imag-2*np.pi*f)));gate=cp.fd_check(gradient,grad(half=True),[x['distance_halfwidths'][target] for x in track[:2]])
    def inc(z):return (native_dft(z['u_time'],z['voltage'],[f])[0]+50*native_dft(z['i_time'],z['current'],[f])[0])/2
    A=inc(records[0]);dA=(inc(records[1])-inc(records[2]))/(2*h);weights=(np.array([1/A]),np.array([-dA/A**2]))
    info['half_step_mode_derivatives']={'ds':(matched[2][0]-matched[3][0])/h,'dr':(matched[2][1]-matched[3][1])/h}
    save_results(out,'openems_patch',s,r,ds,dr,info,tau,f,ends,gradient,lambda T:float(abs(grad(T)-gradient)/abs(gradient)),weights,ref,gate)


def meep(out):
    meta=load(HERE/'round10_results/meep_identification.json');root=ROOT/_public_input('mm-round17-record-4');z=np.load(root);unit=1e-3/299792458.;fits=[];infos=[];ends=[]
    # Reuse every native Harminv mode from the prior SAME-window identification.
    # Include the negative-frequency conjugate for the real saved field signal.
    for label,fit in zip(['trace','trace_plus','trace_minus'],meta['fits']):
        tr=z[label];t=tr[:,0].real*unit;y=tr[:,1].real;mask=(tr[:,0].real>=meta['window_meep'][0])&(tr[:,0].real<=meta['window_meep'][1]);tw=t[mask];yw=y[mask]
        positive=np.array([2*np.pi*(cx(m['frequency']).imag+1j*cx(m['frequency']).real)/unit for m in fit['modes']]);s=np.r_[positive,positive.conj()]
        B=np.exp((tw-tw[0])[:,None]*s);c=np.linalg.lstsq(B,yw,rcond=None)[0];r=c*np.exp(-s*tw[0]);fits.append((s,r[:,None]));ends.append(float(t[-1]));infos.append(dict(relative_fit_residual=float(np.linalg.norm(B@c-yw)/np.linalg.norm(yw)),native_harminv_errors=[abs(cx(m['error'])) for m in fit['modes']]))
    s,r=fits[0];matched=[];track=[]
    for ss,rr in fits[1:]:
        ix,report=cp.track_poles(s,ss);matched.append((ss[ix],rr[ix]));track.append(report)
    h=meta['h'];ds=(matched[0][0]-matched[1][0])/(2*h);dr=(matched[0][1]-matched[1][1])/(2*h);f=float(s[0].imag/(2*np.pi));tau=-1/s[0].real
    def grad(T=None):
        vals=[]
        for label in ('trace_plus','trace_minus'):
            tr=z[label];vals.append(native_dft(tr[:,0].real*unit,tr[:,1].real,[f],T)[0])
        return (vals[0]-vals[1])/(2*h)
    ref=cp.reference_check(s,ends);slow=ref['slowest_tau_s'];gradient=grad();ref=cp.reference_check(s,ends,grad(12*slow) if min(ends)>=12*slow else None,grad(16*slow) if min(ends)>=16*slow else None)
    gate=cp.fd_check(gradient,None,[x['distance_halfwidths'][0] for x in track]);info=dict(source_record=str(root),method='all saved native Meep Harminv modes; conjugate pairs; original-rate LS residue refit',window_meep=meta['window_meep'],tracking=track,perturbed_identification=infos[1:],**infos[0])
    baseline=[float(x['measured_over_full']) for x in csv.DictReader((HERE/'round10_results/meep_q300_law.csv').open())]
    save_results(out,'meep_q300',s,r,ds,dr,info,tau,f,ends,gradient,lambda T:float(abs(grad(T)-gradient)/abs(gradient)),(np.array([1]),np.array([0])),ref,gate,baseline)


def main():
    p=argparse.ArgumentParser();p.add_argument('structure',choices=['patch','notch','cavity','openems','meep']);p.add_argument('--out',type=Path);a=p.parse_args();out=a.out or ROOT/'round17_results'/a.structure;out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if a.structure=='openems':openems(out)
    elif a.structure=='meep':meep(out)
    else:rfx(a.structure,out)
    write(out/'execution.json',dict(wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,numpy=np.__version__,python=sys.version,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),new_FDTD=False,execution='local CPU'))
if __name__=='__main__':main()
