"""Multichannel product poles and decision-record-3 fixed-pole S21 fit."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import math,time
import numpy as np
from rfx.ringdown import identify
from r27_tp_common import write
from r27_tp_solve import Solves,s21_record


def poles(raw,dt):
    lo=math.ceil(24e-9/dt);hi=min(len(raw),math.ceil(48e-9/dt))
    model=identify(raw[:,-3:],dt,lo,hi,freq_max=12e9)
    p=np.asarray(model.s);idx=np.where(abs(p.imag/(2*np.pi)-9.4e9)<=50e6)[0];idx=idx[np.argsort(p[idx].imag)]
    info=dict(window_steps=[lo,hi],window_s=[lo*dt,hi*dt],channels='three unchanged DL1 field probes',
              all_identified_poles=p,all_time_channel_amplitudes=model.c,rank=model.rank,
              poles_within_50MHz=[dict(p=p[i],frequency_hz=p[i].imag/(2*np.pi),alpha_per_s=-p[i].real,
                                      time_channel_amplitudes=model.c[i],S21_residue=None) for i in idx],verdict='')
    if len(idx)!=2 or np.any(p[idx].real>=0):raise RuntimeError('required passive pair unavailable: '+str(info))
    p=p[idx];alpha=-p.real;abar=float(np.mean(alpha));wc=float(np.mean(p.imag));delta=float(np.diff(p.imag)[0]/2)
    return p,info,dict(centre_hz=wc/(2*np.pi),omega_c_per_s=wc,alpha_mean_per_s=abar,delta_per_s=delta,delta_over_alpha=delta/abar,
                       tau_s=1/abar,max_tau_s=float(max(1/alpha)),HWHM_hz=abar/(2*np.pi),alpha_minus_per_s=alpha[0],alpha_plus_per_s=alpha[1],
                       omega_minus_per_s=p[0].imag,omega_plus_per_s=p[1].imag)


def fit(raw,scene,p,fc,hwhm):
    f=fc+np.linspace(-6,6,1201)*hwhm;w=2*np.pi*f;wc=float(np.mean(p.imag));z=s21_record(raw,scene,f)
    basis=np.column_stack([1/(1j*w-p[0]),1/(1j*w-p[1]),np.ones(len(w)),w-wc]);norm=np.linalg.norm(basis,axis=0)
    coef=np.linalg.lstsq(basis/norm,z,rcond=None)[0]/norm;pred=basis@coef;r=coef[:2];alpha=-p.real;abar=np.mean(alpha)
    phase=float(abs(np.angle(r[1]/r[0],deg=True)));ratio=float(abs(r[1])/abs(r[0]));err=float(np.max(abs(z-pred))/np.max(abs(z)))
    cond=dict(opposite_residue_phase_deg=phase,opposite_sign=bool(abs(phase-180)<=30),alpha_relative_difference=float(abs(np.diff(alpha)[0])/abar),
              equal_alpha=bool(abs(np.diff(alpha)[0])/abar<=.1),residue_magnitude_ratio=ratio,equal_residue_magnitude=bool(.8<=ratio<=1.25),
              reconstruction_max_relative_error=err,reconstruction=bool(err<=.05),verdict='')
    return dict(residues=r,background_b0=coef[2],background_b1=coef[3],fit_window_hz=[f[0],f[-1]],fit_bins=len(f),conditions=cond),dict(frequency_hz=f,S21=z,fitted_S21=pred,poles=p,residues=r,background=coef[2:])


def failed(cond):return [key for key in ['opposite_sign','equal_alpha','equal_residue_magnitude','reconstruction'] if not cond[key]]


class Measures:
    def __init__(self,scene,out,f):self.scene=scene;self.out=out;self.dt=scene[1]['dt_s'];self.solver=Solves(scene,f,out)
    def truth(self,params,label,tau,fc=None,hwhm=None,gradient=False):
        n=math.ceil(16.5*tau/self.dt);attempts=[]
        for attempt in range(2):
            r=self.solver.run(params,n,gradient=gradient);p,ident,md=poles(r['raw'],self.dt)
            attempts.append(dict(steps=n,T_s=n*self.dt,solve_s=r['solve_s'],reference_over_max_tau=n*self.dt/md['max_tau_s']))
            write(self.out/(label+'_attempts.json'),attempts)
            if n*self.dt>=16*md['max_tau_s']:break
            n=math.ceil(16.5*md['max_tau_s']/self.dt)
        else:raise RuntimeError('same failure twice: long truth below 16 measured tau')
        fit_info,arrays=fit(r['raw'],self.scene,p,md['centre_hz'] if fc is None else fc,md['HWHM_hz'] if hwhm is None else hwhm)
        for item,res in zip(ident['poles_within_50MHz'],fit_info['residues']):item['S21_residue']=res
        row=dict(label=label,s=float(params[0]),u=float(params[1]),steps=n,T_s=n*self.dt,solve_s=r['solve_s'],attempts=attempts,
                 identification=ident,poles=p,**md,**fit_info,verdict='')
        write(self.out/(label+'_truth.json'),row);np.savez(self.out/(label+'_truth.npz'),raw=r['raw'],params=params,dt=self.dt,S21_native=r['S21'])
        np.savez(self.out/(label+'_fit.npz'),**arrays)
        print('R27_TRUTH',label,'steps',n,'tau_ns',md['tau_s']*1e9,'centre_hz',md['centre_hz'],'delta_alpha',md['delta_over_alpha'],'conditions',row['conditions'],flush=True)
        return row
