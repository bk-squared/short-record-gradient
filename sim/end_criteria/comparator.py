'Numerical reference and finite-record error comparisons.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import numpy as np



def reference_check(poles, ends_s, g12=None, g16=None):
    s = np.asarray(poles, complex)
    passive = s[s.real < 0]
    if not len(passive):
        raise ValueError('no passive reference poles')
    tau = float(np.max(-1 / passive.real))
    ends = np.atleast_1d(ends_s).astype(float)
    witness = None if g12 is None or g16 is None else float(abs(g12-g16)/abs(g16))
    return dict(slowest_tau_s=tau, record_ends_s=ends.tolist(),
                minimum_reference_over_slowest_tau=float(min(ends)/tau),
                reference_passed=bool(np.all(ends >= 16*tau)),
                difference_12tau_16tau_relative=witness,
                witness_available=witness is not None)


def track_poles(nominal, perturbed):
    """Independent nearest signed-frequency passive matches, including DC.

    Duplicate matches are reported (never silently replaced by assignment or
    strongest-amplitude rules). Distances are absolute Hz and nominal HWHM.
    """
    nominal, perturbed = np.asarray(nominal), np.asarray(perturbed)
    available = np.flatnonzero(perturbed.real < 0)
    if not len(available):
        raise ValueError('no passive perturbed poles')
    ix = np.array([available[np.argmin(abs(perturbed[available].imag-s.imag))]
                   for s in nominal])
    distance = abs(perturbed[ix].imag-nominal.imag)
    return ix, dict(indices=ix.tolist(), distance_hz=(distance/(2*np.pi)).tolist(),
                    distance_halfwidths=(distance/(-nominal.real)).tolist(),
                    duplicate_matches=int(len(ix)-len(set(ix.tolist()))))


def fd_check(g_h, g_half, shifts_halfwidths):
    shifts = list(map(float, shifts_halfwidths))
    diff = None if g_half is None else float(abs(g_h-g_half))
    rel = None if diff is None else diff/float(abs(g_half))
    return dict(kind='central_FD', absolute_floor=diff, relative_floor=rel,
                shifts_halfwidths=shifts,
                linewidth_passed=bool(shifts and max(shifts) <= .02),
                half_step_available=g_half is not None,
                fd_passed=bool(rel is not None and rel < .02 and shifts and max(shifts) <= .02))


def tangent_check(absolute_floor):
    return dict(kind='stored_JVP', absolute_floor=None if absolute_floor is None else float(absolute_floor),
                relative_floor=None, fd_passed=True, half_step_available=None,
                reason='h/h2 not applicable to stored forward tangent')


def counting(error_absolute, reference, derivative):
    floor = derivative['absolute_floor']
    return bool(reference['reference_passed'] and reference['witness_available']
                and derivative['fd_passed'] and floor is not None
                and error_absolute >= 10*floor)


def stop_metadata(signal, interval_s, criterion, existing_only=True):
    if 'first crossing' in criterion.lower():
        raise ValueError('first-crossing stopping on a beating signal is forbidden')
    return dict(signal=signal, check_interval_s=interval_s, criterion=criterion,
                existing_records_only=existing_only)


def trend(rows, figure_path):
    ratio = np.array([r['measured_over_MM'] for r in rows])
    return dict(figure_path=str(figure_path), rungs=len(rows),
                counting_rungs=sum(r['counts'] for r in rows),
                ratio_range=[float(ratio.min()),float(ratio.max())],
                ratio_increments=np.diff(ratio).tolist())


def read_modes(poles, residues, omega, tau_res, normalization, reference_value):
    """Simulation input or post-processing routine."""
    s=np.asarray(poles);r=np.asarray(residues);w=np.asarray(normalization)
    if abs(reference_value)==0:
        raise ValueError('read-mode relative threshold undefined at exactly zero reference')
    terms=np.exp((s-1j*omega)*tau_res)/(1j*omega-s)*(r@w)
    ratio=abs(terms)/abs(reference_value)
    keep=(s.real<0)&(ratio>=1e-3)
    return keep,dict(threshold_relative=1e-3,T_s=float(tau_res),reference_magnitude=float(abs(reference_value)),
                    value_tail_magnitudes=abs(terms).tolist(),relative_contributions=ratio.tolist(),
                    read_indices=np.flatnonzero(keep).tolist(),read_count=int(sum(keep)))


def warm_fixed_k(y, times_s, nominal_poles, nominal_origin_residues,
                 max_iterations=30, step_tolerance=1e-9):
    """Fixed-K variable-projection fit with a frozen nominal Kaufman/GN Jacobian.

    Seconds converted to ns. Nominal coefficients define the fixed projected
    Jacobian. Each step refits residues at the current poles. Backtracking
    accepts only non-increasing residual. No re-identification, pole matching,
    new poles, amplitude cutoff, or move clipping. Return failures as data.
    """
    y=np.asarray(y,complex).reshape(len(y),-1);ts=np.asarray(times_s);t=(ts-ts[0])*1e9
    s0=np.asarray(nominal_poles)*1e-9;s=s0.copy()
    c0=np.asarray(nominal_origin_residues)*np.exp(np.asarray(nominal_poles)*ts[0])[:,None]
    B0=np.exp(t[:,None]*s0);norm=np.linalg.norm(B0,axis=0);Bn=B0/norm
    Q,_=np.linalg.qr(Bn,mode='reduced');aa=[]
    for j in range(y.shape[1]):
        D=t[:,None]*B0*c0[:,j];aa.append(D-Q@(Q.conj().T@D))
    A=np.concatenate(aa);an=np.linalg.norm(A,axis=0)
    inverse=np.linalg.pinv(A/an)/an[:,None]
    def fit(ss):
        with np.errstate(over='ignore',invalid='ignore'):
            B=np.exp(t[:,None]*ss)
        if not np.all(np.isfinite(B)):return None,None,float('inf')
        bn=np.linalg.norm(B,axis=0)
        if np.any(~np.isfinite(bn)) or np.any(bn==0):return None,None,float('inf')
        c=np.linalg.lstsq(B/bn,y,rcond=None)[0]/bn[:,None];res=y-B@c
        return c,res,float(np.linalg.norm(res))
    c,res,obj=fit(s);history=[];converged=False;reason='iteration_limit'
    for iteration in range(max_iterations):
        step=inverse@res.T.reshape(-1);scaled=float(max(abs(step)/(-s0.real)))
        if scaled<=step_tolerance:
            converged=True;reason='step_tolerance';break
        accepted=False
        for backtrack in range(16):
            fraction=2.**(-backtrack);trial=s+fraction*step;cc,rr,value=fit(trial)
            if value<=obj:
                s,c,res,obj=trial,cc,rr,value;accepted=True;break
        history.append(dict(iteration=iteration+1,step_halfwidths=scaled,accepted=accepted,
                            fraction=fraction,relative_residual=obj/float(np.linalg.norm(y))))
        if not accepted:reason='no_decreasing_step';break
    poles=s/1e-9;r=c*np.exp(-poles*ts[0])[:,None]
    move=abs(poles-np.asarray(nominal_poles))/(-np.asarray(nominal_poles).real)
    frequency_move=abs((poles-nominal_poles).imag)/(-np.asarray(nominal_poles).real)
    return poles,r,dict(K=len(s),converged=converged,termination=reason,iterations=len(history),
                       frozen_jacobian=True,relative_fit_residual=obj/float(np.linalg.norm(y)),
                       complex_move_halfwidths=move.tolist(),frequency_move_halfwidths=frequency_move.tolist(),
                       move_passed=bool(np.all(move<=.1) and np.all(poles.real<0)),
                       history=history)


def apply_move_gate(derivative_gate, fits):
    result=dict(derivative_gate)
    result['warm_fit_move_passed']=bool(all(x['move_passed'] for x in fits))
    result['warm_fit_converged']=bool(all(x['converged'] for x in fits))
    result['fd_passed']=bool(result['fd_passed'] and result['warm_fit_move_passed'] and result['warm_fit_converged'])
    return result
