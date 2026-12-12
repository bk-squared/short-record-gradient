'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import os,time,math,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',False)
import numpy as np
from r27_tp_common import write,clean
from r27_tp_scene import build
from r27_tp_solve import Solves,s21_record
from rfx.ringdown import identify
print('COMMIT',os.environ['RFX_SOURCE_SHA'],'DEVICES',jax.devices(),'JAX',jax.__version__,'X64',jax.config.jax_enable_x64,flush=True)
assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
out=Path(os.environ['R27_OUT']);scene=build();dt=scene[1]['dt_s']
write(out/'scene.json',scene[1])
frozen=dict(verdict='',status='qualification in progress',truths=[],conditions=[],product_commit=os.environ['RFX_SOURCE_SHA'],dt_s=dt,
            qualification_sequence=['(2.2,0)','(2.201,0)','two-point coupling estimate','(2.2,u1)'],tau_initial_estimate_s=85e-9)
write(out/'frozen.json',frozen)
solver=Solves(scene,[9.4e9,9.402e9,9.398e9],out)


def identify_pair(raw):


    lo=math.ceil(24e-9/dt);hi=min(len(raw),math.ceil(48e-9/dt))
    model=identify(raw[:,-3:],dt,lo,hi,freq_max=12e9)
    poles=np.asarray(model.s);near=np.where(np.abs(poles.imag/(2*np.pi)-9.4e9)<=50e6)[0]
    near=near[np.argsort(poles[near].imag)]
    info=dict(window_steps=[lo,hi],window_s=[lo*dt,hi*dt],channels='three unchanged DL1 field probes',
              all_identified_poles=poles,all_time_channel_amplitudes=model.c,
              poles_within_50MHz=[dict(p=poles[i],frequency_hz=poles[i].imag/(2*np.pi),alpha_per_s=-poles[i].real,time_channel_amplitudes=model.c[i],S21_residue=None) for i in near],
              rank=model.rank,verdict='')
    return poles[near],info


def truth(params,label):
    n=math.ceil(16.5*85e-9/dt)
    for attempt in range(2):
        r=solver.run(params,n,gradient=False)
        np.savez(out/(label+'_truth.npz'),raw=r['raw'],params=params,dt=dt,S21_native=r['S21'])
        p,ident=identify_pair(r['raw'])
        row=dict(label=label,s=params[0],u=params[1],steps=n,T_s=n*dt,solve_s=r['solve_s'],identification=ident,verdict='')
        if len(p)==0 or np.any(p.real>=0):
            row['stop_reason']=f'passive pair in 9.4 GHz +/-50 MHz unavailable; identified {len(p)} poles'
            write(out/(label+'_truth.json'),row);return row,None
        tau=max(-1/p.real)
        row['reference_over_max_identified_tau']=n*dt/tau
        if n*dt>=16*tau:break
        n=math.ceil(16.5*tau/dt)
    else:
        row['stop_reason']='same failure twice: long truth shorter than 16 measured tau'
        write(out/(label+'_truth.json'),row);return row,None
    if len(p)!=2:
        row['stop_reason']=f'exactly two passive poles in 9.4 GHz +/-50 MHz required; identified {len(p)} poles'
        write(out/(label+'_truth.json'),row);return row,None
    alpha=-p.real;abar=float(np.mean(alpha));wc=float(np.mean(p.imag));hwhm=abar/(2*np.pi)
    freqs=wc/(2*np.pi)+np.linspace(-6,6,1201)*hwhm
    z=s21_record(r['raw'],scene,freqs);omega=2*np.pi*freqs
    basis=np.column_stack([1/(1j*omega-p[0]),1/(1j*omega-p[1]),np.ones(len(omega)),omega-wc])
    norms=np.linalg.norm(basis,axis=0);coef=np.linalg.lstsq(basis/norms,z,rcond=None)[0]/norms
    residues=coef[:2];fit=basis@coef;error=float(np.max(np.abs(z-fit))/np.max(np.abs(z)))
    phase=float(abs(np.angle(residues[1]/residues[0],deg=True)))
    conditions=dict(opposite_residue_phase_deg=phase,opposite_sign=bool(abs(180-phase)<=30),
                    alpha_relative_difference=float(abs(alpha[1]-alpha[0])/abar),equal_alpha=bool(abs(alpha[1]-alpha[0])/abar<=.1),
                    residue_magnitude_ratio=float(abs(residues[1])/abs(residues[0])),equal_residue_magnitude=bool(.8<=abs(residues[1])/abs(residues[0])<=1.25),
                    reconstruction_max_relative_error=error,reconstruction=bool(error<=.05),verdict='')
    for entry,residue in zip(ident['poles_within_50MHz'],residues):entry['S21_residue']=residue
    row.update(poles=p,residues=residues,background_b0=coef[2],background_b1=coef[3],centre_hz=wc/(2*np.pi),alpha_mean_per_s=abar,
               delta_per_s=float((p[1].imag-p[0].imag)/2),tau_s=1/abar,HWHM_hz=hwhm,reference_over_max_tau=n*dt/tau,
               fit_window_hz=[freqs[0],freqs[-1]],fit_bins=len(freqs),conditions=conditions)
    np.savez(out/(label+'_fit.npz'),frequency_hz=freqs,S21=z,fitted_S21=fit,poles=p,residues=residues,background=coef[2:])
    write(out/(label+'_truth.json'),row)
    return row,conditions


row,conditions=truth([2.2,0.],'base')
frozen['truths'].append(row)
if conditions is None:
    frozen.update(status='stopped',stop_reason=row['stop_reason'])
else:
    frozen['conditions'].append(dict(truth='base',**conditions))
    failed=[k for k in ['opposite_sign','equal_alpha','equal_residue_magnitude','reconstruction'] if not conditions[k]]
    if failed:frozen.update(status='stopped',stop_reason='baseline qualification condition failed: '+', '.join(failed))
    else:frozen.update(status='baseline qualified; remaining qualification not executed by this stage')
write(out/'frozen.json',frozen)
print('R27_QUALIFICATION',json.dumps(clean(frozen)),flush=True)
