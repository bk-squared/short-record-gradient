"""NumPy host extraction, identical at both cuts; no fitted-tail completion."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import time
import numpy as np


def channels(raw,scene):
    grid=scene[0]._build_nonuniform_grid();cols=[]
    for start,stop,names in scene[4]:
        x=np.asarray(raw[:,start:stop],dtype=np.float64);nc=len(names)-4
        v=-np.sum(x[:,:nc],axis=1)*float(grid.dz[0])
        current=(x[:,nc]-x[:,nc+1])*float(grid.dy_arr[0])-(x[:,nc+2]-x[:,nc+3])*float(grid.dx_arr[0])
        cols.extend([v,current])
    return np.stack(cols,axis=1)


def dft(data,dt,freq,cuts):
    freq=np.asarray(freq,dtype=np.float64);acc=np.zeros((len(freq),data.shape[1]),np.complex128);last=0;out={}
    for stop in sorted(cuts):
        for lo in range(last,stop,16384):
            hi=min(stop,lo+16384)
            phase=np.exp(-2j*np.pi*freq[:,None]*np.arange(lo,hi)*dt)
            acc+=phase@data[lo:hi]*dt
        out[stop]=acc.copy();last=stop
    return out


def quotient(c,dc,f,dt):
    h=50*np.exp(1j*np.pi*np.asarray(f,dtype=float)*dt)
    a=c[:,0]+h*c[:,1];b=c[:,2]-h*c[:,3]
    da=dc[:,0]+h*dc[:,1];db=dc[:,2]-h*dc[:,3]
    return b/a,(db*a-b*da)/a**2


def peak(y,dt,center,start_linewidth):
    from scipy.signal import zoom_fft
    from scipy.optimize import minimize_scalar
    lo=center-10*start_linewidth;hi=center+10*start_linewidth
    freq=np.linspace(lo,hi,4001)
    c=zoom_fft(y,[lo,hi],m=len(freq),fs=1/dt,endpoint=True,axis=0)*dt
    s,_=quotient(c,np.zeros_like(c),freq,dt);mag=np.abs(s)
    candidates=[0,len(freq)-1]+list(np.flatnonzero((mag[1:-1]>=mag[:-2])&(mag[1:-1]>=mag[2:]))+1)
    results=[(float(freq[k]),float(mag[k])) for k in candidates if k in [0,len(freq)-1]]
    def value(f):
        q=dft(y,dt,[f],[len(y)])[len(y)];v,_=quotient(q,np.zeros_like(q),[f],dt)
        return float(abs(v[0]))
    for k in candidates:
        if k in [0,len(freq)-1]:continue
        # Optimize a frequency offset to avoid relative tolerance tied to 6 GHz.
        result=minimize_scalar(lambda x:-value(center+x),bounds=(freq[k-1]-center,freq[k+1]-center),method='bounded')
        results.append((center+float(result.x),-float(result.fun)))
    best=max(results,key=lambda x:x[1]);return best,freq,s,results


def analyse(out,i,scene,frozen,mode,source):
    from r21_common import write
    from r21_dl1 import s21_record
    start=time.monotonic()
    with np.load(out/f'A_{i:03d}_record.npz') as z:
        raw=z['raw'];draw=z['draw'];dt=float(z['dt']);f=z['bins_hz'].astype(float);S_native=z['S_native'][1,0];dS_native=z['dS_native'][1,0]
    y=channels(raw,scene);dy=channels(draw,scene);N=len(y);Tn=273555
    transforms=dft(np.concatenate([y,dy],axis=1),dt,f,[Tn,N]);vals={}
    for n,c in transforms.items():vals[n]=quotient(c[:,:4],c[:,4:],f,dt)
    St,tT=vals[Tn];Sr,tref=vals[N]
    # Independent attempt-1 primal extraction; report differences, no invented gate.
    witness=s21_record(raw,scene,f)
    pk,pf,ps,candidates=peak(y,dt,mode['f_hz'],2*frozen['HWHM_start_hz'])
    np.savez(out/f'A_{i:03d}_spectra.npz',bins_hz=f,S_T=St,S_ref=Sr,t_T=tT,t_ref=tref,peak_f_hz=pk[0],peak_abs_S=pk[1],peak_grid_f_hz=pf,peak_grid_S=ps,dt=dt,alpha_per_s=mode['alpha_per_s'],f110_hz=mode['f_hz'],T_steps=Tn,ref_steps=N,DFT_T=transforms[Tn],DFT_ref=transforms[N])
    stored=np.load(source/f'A_{i:03d}_truth.npz')['S'][1,0]
    write(out/f'A_{i:03d}_extraction.json',dict(analysis_s=time.monotonic()-start,peak_window_hz=[float(pf[0]),float(pf[-1])],start_linewidth_hz=2*frozen['HWHM_start_hz'],peak_f_hz=pk[0],peak_abs_S=pk[1],peak_candidates=candidates,peak_method='4001-point zoom FFT over declared closed window, direct float64 DFT bounded refinement at every sampled local maximum plus endpoints',host_vs_attempt1_s21_record_max_absolute=float(np.max(abs(Sr-witness))),host_vs_replay_native_S_max_absolute=float(np.max(abs(Sr-S_native))),host_vs_stored_S_max_absolute=float(np.max(abs(Sr-stored))),host_vs_native_tangent_max_absolute=float(np.max(abs(tref-dS_native))),host_vs_native_tangent_max_relative=float(np.max(abs(tref-dS_native)/abs(tref)))))
