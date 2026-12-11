"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'round29_results'))
import r29_common as c29  # noqa: E402

load_ringdown, clean, write, fit, bins, objective = c29.load_ringdown, c29.clean, c29.write, c29.fit, c29.bins, c29.objective
KS = c29.KS
C0 = 299792458.; EPS0 = 8.8541878128e-12
EPS_FILL = 2.2; QD = 4201.0825
R_MM = 12.; CENTRE_MM = (12., 12.); H_MM = 8.; DX_MM = 0.5
DOMAIN_MM = (24., 24., 8.)
F_TM110 = 3.8317*C0/(2*math.pi*R_MM*1e-3*math.sqrt(EPS_FILL))
KAPPA = 2*math.pi*F_TM110*EPS0*EPS_FILL/QD
INSERT_MM = ((8., 8., 2.), (16., 16., 6.))
PORTS = [dict(name='port1', number=1, xy=(6., 12.), z=(0., .5), excite=True), dict(name='port2', number=2, xy=(12., 18.), z=(0., .5), excite=False)]
PROBES = [dict(name='ez_a', kind='E', component='z', position=(17., 9., 4.)), dict(name='ez_b', kind='E', component='z', position=(8.5, 15.5, 4.)),
          dict(name='hy_c', kind='H', component='y', position=(13., 3.5, 6.))]
WINDOW_S = c29.WINDOW_S
FREQ_MAX = 15e9
BAND_REL = 0.03
U_QG2, U_QC, U_QL = 0.0, 0.02, (0.008, 0.032)
U_RANGE = (0., 0.1)
DA_LO, DA_HI, DA_MID, N_SCAN = 0.7, 3.2, 1.5, 18
S_DFDS = (2.20, 2.21)


def sigma_block(ix, iy):
    return 1 if (ix < 2) == (iy < 2) else -1


def blocks(s, u):
    (x0, y0, z0), (x1, y1, z1) = INSERT_MM; wx = (x1-x0)/4; wy = (y1-y0)/4; out = []
    for ix in range(4):
        for iy in range(4):
            out.append(dict(index=ix*4+iy, ix=ix, iy=iy, sigma_b=sigma_block(ix, iy), start=(x0+ix*wx, y0+iy*wy, z0),
                            stop=(x0+(ix+1)*wx, y0+(iy+1)*wy, z1), eps_r=float(s+u*sigma_block(ix, iy))))
    return out


def tau_bound(s, u):
    return 2*EPS0*max(EPS_FILL, s+abs(u))/KAPPA


def wall_boxes(disk):
    """disk: (nx, ny) bool cell mask. One PEC box per maximal run of non-disk cells along x in each y row (mm, node planes)."""
    nx, ny = disk.shape; out = []
    for j in range(ny):
        i = 0
        while i < nx:
            if disk[i, j]: i += 1; continue
            k = i
            while k < nx and not disk[k, j]: k += 1
            out.append(((i*DX_MM, j*DX_MM, 0.), (k*DX_MM, (j+1)*DX_MM, H_MM))); i = k
    return out


def boxes_to_mask(boxes, shape):
    """Cells whose centre lies inside any box (re-rasterization of the box list, for the equality assertion)."""
    m = np.zeros(shape, bool); xc = (np.arange(shape[0])+.5)*DX_MM; yc = (np.arange(shape[1])+.5)*DX_MM
    for (a, b) in boxes:
        m |= ((xc[:, None] > a[0]) & (xc[:, None] < b[0])) & ((yc[None, :] > a[1]) & (yc[None, :] < b[1]))
    return m



PAIR_RULE = 'pair-plus-floor rule'
ALPHA_PAIR = 1.13e7                 # rfx pair alpha
LONG_LIVED_ALPHA = 2*ALPHA_PAIR     # long-lived: alpha <= 2 x 1.13e7 1/s
FLOOR_REL = 1e-3                    # extra pole: within +-3 % and amplitude >= 1e-3 of the stronger pair pole


def pole_amplitudes(Y, dt, lo, hi, s):
    """As r32_reident.amplitudes: least squares of the channels Y[lo:hi] with exp(s t) for all poles s (imag > 0) and their
    conjugates, t = 0 at the window start; amplitude = norm of the pole's channel residue vector."""
    t = np.arange(hi-lo)*dt; V = np.exp(np.outer(t, s)); V = np.hstack([V, np.conj(V)])
    c, *_ = np.linalg.lstsq(V, np.asarray(Y)[lo:hi].astype(complex), rcond=None)
    return np.linalg.norm(c[:len(s)], axis=1)


def pair_plus_floor(Y, dt, lo, hi, p, f_ref):
    """ on identified poles p (all of model.s) of channels Y over samples [lo, hi).
    Returns index arrays into p (pair sorted by imag; extras) and one row per pole within +-3 % of f_ref."""
    p = np.asarray(p); sidx = np.flatnonzero(p.imag > 0); s = p[sidx]
    A = pole_amplitudes(Y, dt, lo, hi, s); f = s.imag/(2*np.pi); alpha = -s.real
    band = np.flatnonzero(abs(f-f_ref) <= BAND_REL*f_ref)
    cand = band[(alpha[band] > 0) & (alpha[band] <= LONG_LIVED_ALPHA)]; cand = cand[np.argsort(-A[cand])]
    pair = cand[:2] if len(cand) >= 2 else np.array([], int)
    ref = A[pair[0]] if len(pair) else (A[cand[0]] if len(cand) else None)
    extra = np.array([i for i in band if i not in pair and A[i] >= FLOOR_REL*A[pair[0]]], int) if len(pair) else np.array([], int)
    rows = []
    for i in band[np.argsort(f[band])]:
        role = 'pair' if i in pair else ('extra' if i in extra else ('below_floor' if len(pair) else 'no_pair'))
        rows.append(dict(p=s[i], frequency_hz=f[i], alpha_per_s=alpha[i], amplitude=A[i], amplitude_rel_to_stronger=None if ref is None else A[i]/ref,
                         long_lived=bool(alpha[i] <= LONG_LIVED_ALPHA), passive=bool(alpha[i] > 0), role=role))
    pair = pair[np.argsort(s[pair].imag)] if len(pair) else pair
    return dict(pair_index=sidx[pair], extra_index=sidx[extra], pair_exists=bool(len(pair) == 2), n_extra_poles=int(len(extra)), rows=rows,
                amplitude_reference=('stronger pair pole' if len(pair) else ('largest long-lived passive pole (no pair)' if ref is not None else None)),
                pair_rule=PAIR_RULE, long_lived_alpha_per_s=LONG_LIVED_ALPHA, floor_rel=FLOOR_REL)


def poles(identify, Y, dt, f_ref, fallback=True, rule=None):
    """r29_common.poles with the band +-3 % of f_ref and freq_max 15 GHz.
    rule=PAIR_RULE: the pair is the two largest-amplitude long-lived passive poles in band (pair_plus_floor);
    rule=None: unchanged (exactly two passive poles, else the two least-damped passive poles when fallback)."""
    lo = math.ceil(WINDOW_S[0]/dt); hi = min(len(Y), math.ceil(WINDOW_S[1]/dt))
    rms = np.sqrt(np.mean(np.asarray(Y[lo:hi], float)**2, axis=0)); live = np.flatnonzero(np.isfinite(rms) & (rms > 0))
    model = identify(np.asarray(Y)[:, live], dt, lo, hi, freq_max=FREQ_MAX)
    p = np.asarray(model.s); f = p.imag/(2*np.pi)
    idx = np.where(abs(f-f_ref) <= BAND_REL*f_ref)[0]; idx = idx[np.argsort(p[idx].imag)]
    every = idx.copy(); strict = bool(len(idx) == 2 and np.all(p[idx].real < 0)); dr5 = None
    if rule == PAIR_RULE:
        dr5 = pair_plus_floor(np.asarray(Y)[:, live], dt, lo, hi, p, f_ref); idx = dr5['pair_index']
    elif rule is not None:
        raise ValueError('unknown pair rule '+repr(rule))
    elif not strict and fallback:
        passive = idx[p[idx].real < 0]; idx = passive[np.argsort(-p[passive].real)][:2]; idx = idx[np.argsort(p[idx].imag)]
    info = dict(window_s=[lo*dt, hi*dt], sample_dt_s=dt, f_ref_hz=f_ref, band_hz=[f_ref*(1-BAND_REL), f_ref*(1+BAND_REL)], channels_used=[PROBES[i]['name'] for i in live],
                all_identified_poles=p, rank=model.rank,
                poles_within_band=[dict(p=p[i], frequency_hz=f[i], alpha_per_s=-p[i].real, S21_residue=None) for i in idx],
                every_pole_within_band=[dict(p=p[i], frequency_hz=f[i], alpha_per_s=-p[i].real, selected_as_pair=bool(i in idx)) for i in every],
                n_poles_in_band=int(len(every)), strict_round28_rule_exactly_two=strict,
                pair_selection=PAIR_RULE if dr5 is not None else ('exact-two-passive-pole rule' if strict else ('two least-damped passive poles within band (fallback)' if fallback else 'none')))
    if dr5 is not None:
        info.update(pair_rule=PAIR_RULE, pair_exists=dr5['pair_exists'], n_extra_poles=dr5['n_extra_poles'], poles_in_band_dr5=dr5['rows'],
                    amplitude_reference=dr5['amplitude_reference'], long_lived_alpha_per_s=dr5['long_lived_alpha_per_s'], floor_rel=dr5['floor_rel'])
    if len(idx) != 2 or np.any(p[idx].real >= 0):
        return None, info, None
    p = p[idx]; alpha = -p.real; abar = float(np.mean(alpha)); wc = float(np.mean(p.imag)); delta = float(np.diff(p.imag)[0]/2)
    md = dict(centre_hz=wc/(2*np.pi), omega_c_per_s=wc, alpha_mean_per_s=abar, delta_per_s=delta, delta_over_alpha=delta/abar, tau_s=1/abar,
              max_tau_s=float(max(1/alpha)), HWHM_hz=abar/(2*np.pi), alpha_minus_per_s=alpha[0], alpha_plus_per_s=alpha[1],
              omega_minus_per_s=p[0].imag, omega_plus_per_s=p[1].imag)
    return p, info, md


def qg2(identify, Y, dt):
    lo = math.ceil(WINDOW_S[0]/dt); hi = min(len(Y), math.ceil(WINDOW_S[1]/dt))
    model = identify(np.asarray(Y), dt, lo, hi, freq_max=FREQ_MAX)
    p = np.asarray(model.s); f = p.imag/(2*np.pi); idx = np.where(abs(f-F_TM110) <= BAND_REL*F_TM110)[0]; idx = idx[np.argsort(f[idx])]
    near = [dict(p=p[i], frequency_hz=f[i], alpha_per_s=-p[i].real) for i in idx]
    out = dict(closed_form_hz=F_TM110, window_s=[lo*dt, hi*dt], poles_within_3pct=near, n_poles=len(near), all_identified_poles=p, bar_split_over_alpha=0.05)
    if len(near) >= 1:
        out['centre_hz'] = float(np.mean([x['frequency_hz'] for x in near])); out['centre_rel_to_closed_form'] = out['centre_hz']/F_TM110-1
        out['max_tau_s'] = float(max(1/x['alpha_per_s'] for x in near if x['alpha_per_s'] > 0))
    if len(near) == 2:
        a = np.mean([x['alpha_per_s'] for x in near]); out['split_over_alpha'] = float((near[1]['frequency_hz']-near[0]['frequency_hz'])*np.pi/a)
    elif len(near) == 1:
        out['split_over_alpha'] = None; out['note'] = 'single pole within +-3 %: split not resolved'
    return out


def area_radius(disk):
    return math.sqrt(disk.sum()*DX_MM**2/math.pi)


def ql_line(r1, r2):
    """delta/alpha and centre linear in u through the two QL runs."""
    u1, u2 = r1['u'], r2['u']; d1, d2 = r1['delta_over_alpha'], r2['delta_over_alpha']
    slope = (d2-d1)/(u2-u1); ulo = u1+(DA_LO-d1)/slope; uhi = u1+(DA_HI-d1)/slope
    inside = bool(U_RANGE[0] <= min(ulo, uhi) and max(ulo, uhi) <= U_RANGE[1])
    us = np.linspace(ulo, uhi, N_SCAN); targets = np.linspace(DA_LO, DA_HI, N_SCAN); im = int(np.argmin(abs(targets-DA_MID)))
    fslope = (r2['centre_hz']-r1['centre_hz'])/(u2-u1); lw = 2*np.mean([r1['HWHM_hz'], r2['HWHM_hz']])
    move = abs(fslope*(uhi-ulo))/lw
    return dict(u_runs=[u1, u2], delta_over_alpha_runs=[d1, d2], centre_hz_runs=[r1['centre_hz'], r2['centre_hz']], HWHM_hz_runs=[r1['HWHM_hz'], r2['HWHM_hz']],
                slope_per_u=slope, u_lo=ulo, u_hi=uhi, inside_0_0p1=inside, u_line=us, targets=targets, mid_index=im, u_m=float(us[im]),
                centre_slope_hz_per_u=fslope, centre_move_over_line_linewidths=float(move), s_correction_needed=bool(move > 0.3))


def s_law(line, f_s0, f_s1):
    dfds = (f_s1-f_s0)/(S_DFDS[1]-S_DFDS[0]); um = line['u_m']; fs = line['centre_slope_hz_per_u']
    return dfds, (lambda u: float(EPS_FILL-fs*(u-um)/dfds))
