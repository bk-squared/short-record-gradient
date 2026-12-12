'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import importlib
import importlib.util
import sys
import json
import os
from pathlib import Path
import time
import numpy as np

EMPTY_NOTE=''
FORMULAS=dict(r0='c*exp(-s*t_w)',rp='c*exp(s*(t_p-t_w))',ds='(s_plus-s_minus)/(2*h)',dlnr='(r_plus-r_minus)/(2*h*r_nominal)',kappa='1/(1+alpha*dlnr/ds)',F_K='abs(1+kappa0*alpha*T)/(1+alpha*T)',F_D='exp(alpha*t_p)*(1+alpha*T-alpha*t_p)/(1+alpha*T)',F_KD='exp(alpha*t_p)*abs(1+kappap*alpha*(T-t_p))/(1+alpha*T)',R='epsilon_g/((1+alpha*T)*exp(-alpha*T))',floor='abs(g_h-g_h/2)/abs(g_h/2)',normalized_residue='(c_V-50*c_I*exp(s*dt/2))/(DFT(V)+50*DFT(I)*exp(j*omega*dt/2)) for rfx; dt/2=0 for openEMS',P_b='abs(R/F_D-1)<=abs(kappap-1)*alpha*(T-t_p)/(1+alpha*(T-t_p))+0.02')


def write(path,data):
    """Encode complex values explicitly and refuse nonfinite measurements."""
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,complex):return [x.real,x.imag]
        return x
    Path(path).write_text(json.dumps(clean(data),indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def envelope_peak(t,source):
    """Return the zero-padded Hilbert-envelope peak with three-point refinement."""
    from scipy.fft import next_fast_len
    from scipy.signal import hilbert
    t=np.asarray(t,dtype=float);source=np.asarray(source,dtype=float)
    if t.ndim!=1 or source.shape!=t.shape or len(t)<3 or not np.isfinite(t).all() or not np.isfinite(source).all():
        raise ValueError('source waveform requires at least three finite paired samples')
    dt=float(np.median(np.diff(t)))
    if dt<=0 or not np.allclose(np.diff(t),dt,rtol=1e-6,atol=dt*1e-6) or not np.any(source):
        raise ValueError('source waveform requires a uniform increasing grid and nonzero drive')
    n=len(t);padded=np.pad(source,(n,n));nfft=next_fast_len(8*n)
    envelope=abs(hilbert(padded,N=nfft)[n:2*n]);k=int(np.argmax(envelope))
    if k==0 or k==n-1:raise ValueError('source envelope peak must have two neighbouring samples')
    left,centre,right=envelope[k-1:k+2];offset=.5*(left-right)/(left-2*centre+right)
    return dict(source_t_p_s=float(t[k]+offset*dt),source_sample_count=n,source_dt_s=dt,
                source_positive_maximum_s=float(t[np.argmax(source)]),
                source_t_p_definition='argmax abs(analytic signal), zero-padded scipy.signal.hilbert, three-sample parabola',
                source_hilbert_fft_samples=nfft)


def source_timing(folder,meta,name):
    """Reconstruct the frozen rfx drive or read the saved native openEMS drive."""
    if meta['solver']=='openems':
        with np.load(folder/'source_waveform.npz') as wave:
            stored=np.asarray(wave['t'],dtype=float);dt=float(meta['dt_s'])
            if stored.ndim!=1 or len(stored)<3 or not np.isfinite(dt) or dt<=0:
                raise ValueError('openEMS source requires at least three times and positive finite dt_s')
            bad=np.flatnonzero(~np.isfinite(stored))
            if bad.size:raise ValueError('openEMS stored source time disagrees at index '+str(bad[0]))
            if stored[0]!=0:raise ValueError('openEMS stored source time at index 0 must equal zero')
            bad=np.flatnonzero(stored[1:]<=0)+1
            if bad.size:raise ValueError('openEMS stored source time must be positive at index '+str(bad[0]))
            n=np.arange(1,len(stored));units=10.**(np.floor(np.log10(stored[1:]))-5)
            widths=0.5*units*(1+1e-9)
            lower=(stored[1:]-widths)/n;upper=(stored[1:]+widths)/n
            ilo=int(np.argmax(lower));ihi=int(np.argmin(upper));lo=float(lower[ilo]);hi=float(upper[ihi])
            if lo>hi:
                raise ValueError(f'openEMS stored source clock intervals disagree: argmax lo_n index {ilo+1}, argmin hi_n index {ihi+1}, gap {lo-hi:.17g} s')
            metadata_width=0.5*10.**(np.floor(np.log10(dt))-5)
            if dt+metadata_width<lo or dt-metadata_width>hi:
                raise ValueError('openEMS source clock interval disagrees with metadata dt_s')
            dt_clock=(lo+hi)/2;rebuilt=np.arange(len(stored))*dt_clock
            result=envelope_peak(rebuilt,wave['source'])
            result.update(source_time_axis="one uniform clock printed to six significant digits: every stored time's rounding interval contains n·dt_clock",
                          lo=lo,hi=hi,dt_clock=dt_clock,dt_s=dt)
        result['source_waveform_origin']='source_waveform.npz: nominal/excite_signal (shared excitation)'
        return result
    import g8_e1_scene as scene
    scene.REPO_ROOT=Path(os.environ['N2_ACQUISITION']);scene.TUTORIAL=scene.REPO_ROOT/'examples/tutorials/patch_antenna_demo.py'
    sim,_=scene.build_e1_scene(quiet=True);pulse=sim._ports[0].waveform
    with np.load(folder/(name+'.npz')) as record:dt=float(record['dt'])
    t=np.arange(int(np.floor(meta['source_end_s']/dt))+1)*dt
    result=envelope_peak(t,np.asarray(pulse(t)))
    result.update(source_waveform_origin='frozen scene.build_e1_scene()._ports[0].waveform; '+name+'.npz dt',
                  source_t0_s=float(pulse.t0),source_tau_s=float(pulse.tau))
    return result


def rereference(c,s,tw,tp):
    """Return the same fitted mode's residues at the run origin and pulse peak."""
    return c*np.exp(-s*tw),c*np.exp(s*(tp-tw))


def factors(alpha,T,tp,k0,kp):
    'Numerical simulation or post-processing.'
    u=alpha*np.asarray(T);x=alpha*tp
    return dict(K=abs(1+k0*u)/(1+u),D=np.exp(x)*(1+u-x)/(1+u),KD=np.exp(x)*abs(1+kp*(u-x))/(1+u))


def status(error,floor,deviation,bar=.04):
    'Numerical simulation or post-processing.'
    if error<10*floor:return 'not judged'
    if bar<deviation<=bar+floor/error:return 'unresolved'
    return 'resolved inside' if deviation<=bar else 'resolved outside'


def dft(t,y,f):
    """Integrate a native port record at one physical frequency."""
    return np.median(np.diff(t))*np.exp(-2j*np.pi*f*t)@y


def port_data(folder,name,meta):
    """Read physical port channels using the frozen builder's realized metrics."""
    z=np.load(folder/(name+'.npz'))
    if meta['solver']=='openems':return z['u_time'],z['voltage'],z['i_time'],z['current'],None
    rm=json.loads((folder/'reference.json').read_text());info=rm['geometry'];names=[ch['name'] for ch in info['channels']];raw=z['y'];dt=float(z['dt']);t=np.arange(len(raw))*dt
    cells=info['port']['predicted_cells']; grid=info['grid']; scene_root=Path(os.environ['N2_ACQUISITION'])
    import g8_e1_scene as scene
    scene.REPO_ROOT=scene_root;scene.TUTORIAL=scene_root/'examples/tutorials/patch_antenna_demo.py';sim,_=scene.build_e1_scene(quiet=True);g=sim._build_nonuniform_grid();mid=info['port']['predicted_mid'];mi,mj,mk=mid
    lengths=np.asarray(g.dz)[[c[2] for c in cells]];dx=np.asarray(g.dx_arr);dy=np.asarray(g.dy_arr)
    dualx=.5*(dx[mi-1]+dx[mi]);dualy=.5*(dy[mj-1]+dy[mj])
    def vi(a):
        v=-sum(a[:,names.index('port_ez_cell'+str(i))]*dp for i,dp in enumerate(lengths))
        current=(a[:,names.index('port_hy_m')]-a[:,names.index('port_hy_m_minus_x')])*dualy-(a[:,names.index('port_hx_m')]-a[:,names.index('port_hx_m_minus_y')])*dualx
        return v,current
    v,i=vi(raw);dv,di=vi(z['dy'])
    return t,v,t,i,np.stack([dv,di],axis=1)


def fit_record(record,meta,window,target):
    """Identify both terminal channels with default rfx.ringdown settings."""
    import rfx.ringdown as rd
    t,v,ti,i,_=record;dt=float(np.median(np.diff(t)));y=np.stack([v,np.interp(t,ti,i)],axis=1);te=meta['source_end_s'];a0=meta['alpha0_per_s']
    lo,hi=np.searchsorted(t,[te+window[0]/a0,te+window[1]/a0]);model=rd.identify(y,dt,int(lo),int(hi),freq_max=4e9 if meta['solver']=='rfx' else 3e9)
    candidates=np.flatnonzero((model.s.imag>0)&(model.s.real<0))
    if not candidates.size:raise RuntimeError('no passive positive-frequency pole')
    k=int(candidates[np.argmin(abs(model.s[candidates].imag/(2*np.pi)-target))]);s=model.s[k];shift=meta['dt_s']/2 if meta['solver']=='rfx' else 0.;f=meta['frequency_hz']
    incident=dft(t,v,f)+50*dft(ti,i,f)*np.exp(2j*np.pi*f*shift)
    c=(model.c[k,0]-50*model.c[k,1]*np.exp(s*shift))/incident
    r0,rp=rereference(c,s,float(t[lo]),meta['source_t_p_s'])
    prediction=np.real(np.exp((t[lo:hi]-t[lo])[:,None]*model.s[None,:])@model.c)
    return dict(s=s,c=c,r0=r0,rp=rp,window_s=[float(t[lo]),float(t[hi-1])],window_indices=[int(lo),int(hi)],residue_reference_s=dict(c=float(t[lo]),r0=0.,rp=meta['source_t_p_s']),pole_count=len(model.s),model=model,k=k,incident=incident,record=record,fit_relative=float(np.linalg.norm(prediction-y[lo:hi])/np.linalg.norm(y[lo:hi])))


def route_quantity(nominal,plus,minus,h):
    """Differentiate re-referenced residues, matching the nearest frequency pole."""
    s=nominal['s'];ds=(plus['s']-minus['s'])/(2*h);alpha=-s.real
    d0=(plus['r0']-minus['r0'])/(2*h*nominal['r0']);dp=(plus['rp']-minus['rp'])/(2*h*nominal['rp'])
    return dict(s=s,r0=nominal['r0'],rp=nominal['rp'],ds_dp=ds,dlnr0_dp=d0,dlnrp_dp=dp,kappa0=1/(1+alpha*d0/ds),kappap=1/(1+alpha*dp/ds),windows=[{k:x[k] for k in ('window_s','window_indices','residue_reference_s','pole_count','fit_relative')} for x in (nominal,plus,minus)],route='central differences',h=h)


def frozen_precision():
    """Resolve the frozen import and admit only JAX's highest precision object."""
    import jax
    try:
        precision=importlib.import_module('rfx._precision')
    except ModuleNotFoundError as exc:
        if exc.name!='rfx._precision':raise
        precision=importlib.import_module('rfx._internal._precision')
        if precision.HIGHEST is not jax.lax.Precision.HIGHEST:
            raise RuntimeError('frozen helper requires jax.lax.Precision.HIGHEST')
        sys.modules['rfx._precision']=precision
    if precision.HIGHEST is not jax.lax.Precision.HIGHEST:
        raise RuntimeError('frozen helper requires jax.lax.Precision.HIGHEST')
    return precision


def single_route(fit,meta):
    """Apply the manuscript's frozen implicit derivative and residue refit."""
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True)
    frozen_precision()
    spec=importlib.util.spec_from_file_location('n2_frozen_jax',Path(os.environ['N2_ROOT'])/'frozen_ringdown_jax.py');frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    t,v,ti,i,tangent=fit['record'];lo,hi=fit['window_indices'];model=fit['model'];s0=np.asarray(model.s);mask=np.ones(len(s0));dt=float(np.median(np.diff(t)));freq=meta['frequency_hz'];shift=meta['dt_s']/2
    y=np.stack([v,np.interp(t,ti,i)],axis=1)[lo:hi];dy=tangent[lo:hi]
    tail_arg=s0[None,:]*dt-2j*np.pi*freq*dt
    def fun(z):
        _,aux=frozen.completion(z,dt,np.array([freq]),0,jnp.asarray(s0),jnp.asarray(mask),jnp.asarray(tail_arg),return_aux=True)
        return aux['s'],aux['c']
    primal=jnp.asarray(y);record_tangent=jnp.asarray(dy,dtype=primal.dtype)
    (s,c),(ds,dc)=jax.jvp(fun,(primal,),(record_tangent,));s,c,ds,dc=map(np.asarray,(s,c,ds,dc));k=fit['k'];sp=s[k];dsp=ds[k];cp=c[k,0]-50*c[k,1]*np.exp(sp*shift);dcp=dc[k,0]-50*np.exp(sp*shift)*(dc[k,1]+c[k,1]*dsp*shift)
    incident=fit['incident'];dinc=dft(t,tangent[:,0],freq)+50*dft(t,tangent[:,1],freq)*np.exp(2j*np.pi*freq*shift);cn=cp/incident;dlnc=dcp/cp-dinc/incident;tw=float(t[lo]);r0,rp=rereference(cn,sp,tw,meta['source_t_p_s']);d0=dlnc-dsp*tw;dp=dlnc+dsp*(meta['source_t_p_s']-tw)
    return dict(route='single-run frozen _ringdown_jax',s=sp,r0=r0,rp=rp,ds_dp=dsp,dlnr0_dp=d0,dlnrp_dp=dp,kappa0=1/(1-sp.real*d0/dsp),kappap=1/(1-sp.real*dp/dsp),window_s=fit['window_s'],residue_reference_s=fit['residue_reference_s'])


def analyse_patch(root,solver):
    'Numerical simulation or post-processing.'
    folder=root/solver;meta=json.loads((folder/'meta.json').read_text());timings={name:source_timing(folder,meta,name) for name in ('reference','plus','minus')};meta.update(timings['reference']);meta['source_timing_by_run']=timings;records={name:port_data(folder,name,meta) for name in ('reference','plus','minus')};routes=[];singles=[]
    first=fit_record(records['reference'],meta,(0,4),meta['frequency_hz']);meta['alpha0_per_s']=-first['s'].real
    fits=[]
    for window in ((0,4),(1,5)):
        nominal=fit_record(records['reference'],meta,window,meta['frequency_hz']);pm=[fit_record(records[x],dict(meta,**timings[x]),window,nominal['s'].imag/(2*np.pi)) for x in ('plus','minus')]
        routes.append(route_quantity(nominal,*pm,meta['h']));fits.append(nominal)
        if solver=='rfx':singles.append(single_route(nominal,meta))
    route=routes[0];alpha=-route['s'].real;rows=list(csv.DictReader((folder/'law.csv').open()));table=[]
    for row in rows:
        T=float(row['T_s']);error=float(row['measured']);floor=float(row['floor']);R=error/((1+alpha*T)*np.exp(-alpha*T));fm=factors(alpha,T,meta['source_t_p_s'],route['kappa0'],route['kappap']);bound=abs(route['kappap']-1)*alpha*(T-meta['source_t_p_s'])/(1+alpha*(T-meta['source_t_p_s']))
        entry=dict(T_s=T,alphaT=alpha*T,epsilon_g=error,floor=floor,R=R,judged=bool(T>=meta['source_end_s'] and error>=10*floor),bound=float(bound),formulas=FORMULAS,verdict=EMPTY_NOTE)
        for name,value in fm.items():entry['F_'+name]=float(value);entry['R_over_F_'+name]=float(R/value);entry['status_'+name]=status(error,floor,abs(R/value-1)) if T>=meta['source_end_s'] else 'not judged'
        entry['status_b']=status(error,floor,abs(R/fm['D']-1),bound+.02) if T>=meta['source_end_s'] else 'not judged';table.append(entry)
    counts={name:{state:sum(r['status_'+name]==state for r in table) for state in ('not judged','unresolved','resolved inside','resolved outside')} for name in ('K','D','KD','b')}
    p_c=dict(verdict=EMPTY_NOTE)
    if singles:
        repeat=abs(routes[1]['dlnrp_dp']-route['dlnrp_dp'])/max(abs(route['dlnrp_dp']),1e-300);single_repeat=abs(singles[1]['dlnrp_dp']-singles[0]['dlnrp_dp'])/max(abs(singles[0]['dlnrp_dp']),1e-300)
        p_c.update(fd_dlnrp_window_relative=repeat,single_dlnrp_window_relative=single_repeat,repeatability_limit=.1,kappap_difference=float(abs(singles[0]['kappap']-route['kappap'])),comparison_tolerance=float(max(.1*abs(route['kappap']-1),.02)))
    result=dict(solver=solver,meta=meta,routes=routes,single_routes=singles,rows=table,counts=counts,P_c_inputs=p_c,formulas=FORMULAS,verdict=EMPTY_NOTE)
    write(folder/'analysis.json',result)
    for j,fit in enumerate(fits):
        t,v,ti,i,_=fit['record'];lo,hi=fit['window_indices'];model=fit['model'];pred=np.real(np.exp((t[lo:hi]-t[lo])[:,None]*model.s[None,:])@model.c)
        np.savez(folder/('fit_window'+str(j+1)+'.npz'),t=t[lo:hi],measured=np.stack([v[lo:hi],np.interp(t[lo:hi],ti,i)],axis=1),fitted=pred)
    return result


def meep_rows(root):
    """Evaluate stored Meep rows using GaussianSource's unchanged envelope centre."""
    C0=299792458.;eps=2.2;f=C0/(2*np.sqrt(eps))*np.sqrt((1/.024)**2+(1/.023)**2);tp=5/(.3*f);rows=[]
    for file in ('meep_law_round5.csv','meep_law_round6_q3000.csv'):
        for r in csv.DictReader((root/'comparators'/file).open()):
            if r.get('route','saved_trace')!='saved_trace':continue
            q=int(r['q_d'])
            if q not in (300,1000,3000):continue
            alpha=1/float(r['tau_s']);T=float(r['T_s']);fd=float(factors(alpha,T,tp,1,1)['D']);rows.append(dict(q_d=q,T_s=T,alphaT=alpha*T,t_p_s=tp,alpha_t_p=alpha*tp,R=float(r['ratio']),F_D=fd,R_over_F_D=float(r['ratio'])/fd,delay_prediction_R_over_F_K=float(np.exp(alpha*tp)*(1-alpha*tp)),source_settings='xm_meep.py: GaussianSource(f,fwidth=.3*f), default width=1/fwidth, cutoff=5; t_p=5/(.3*f) is the envelope centre',formula=FORMULAS['F_D'],verdict=EMPTY_NOTE))
    write(root/'meep_rows.json',dict(rows=rows,verdict=EMPTY_NOTE));return rows


def main():
    """Refuse downstream interpretation when either comparator did not pass."""
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--meep-only',action='store_true');a=ap.parse_args()
    if a.meep_only:meep_rows(a.root);return
    checks={solver:json.loads((a.root/solver/'comparator.json').read_text()) for solver in ('rfx','openems')};write(a.root/'comparators.json',checks)
    if not all(x['passed'] for x in checks.values()):write(a.root/'stopped.json',dict(reason='comparator check first',comparators=checks,verdict=EMPTY_NOTE));return
    for solver in ('rfx','openems'):analyse_patch(a.root,solver)
    meep_rows(a.root)


if __name__=='__main__':main()
