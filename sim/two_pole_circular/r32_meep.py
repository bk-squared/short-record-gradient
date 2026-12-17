"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import numpy as np
import scipy
from scipy import signal
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/'round29_results'))
import r32_common as cm
import r32_meep_scene as sc
import r32_openems as oe
import r29_openems as ro

Z0 = 50.
PORT_FORM = 'C: two-sample mean of V including V(0)=0'
PROBE_SI_FACTORS = np.array([1., 1., cm.EPS0*cm.C0])
M2_READ_STEPS = tuple(range(20, 2001, 20))
TUTORIAL_URL = 'https://meep.readthedocs.io/en/latest/Python_Tutorials/Adjoint_Solver/'


def versions():
    import meep as mp
    if mp.is_single_precision(): raise RuntimeError('M2 requires double-precision Meep fields/materials')
    v = dict(meep_version=mp.__version__, numpy_version=np.__version__, scipy_version=scipy.__version__)
    if v != dict(meep_version='1.34.0', numpy_version='1.26.4', scipy_version='1.11.4'):
        raise RuntimeError('environment differs from declared pins: '+repr(v))
    return v


def write(path, data):
    cm.write(path, dict(data, versions=versions(), port_form=PORT_FORM))


def build(u, s, source_position=(6,12,.25), *, f0=10e9, fc=5e9, courant=.5, **scene_options):
    import meep as mp
    scene = sc.EdgeScene(u, s, **scene_options)
    end = 18/(2*np.pi*fc)/sc.TIME_S
    src = mp.CustomSource(lambda t: sc.gauss_current(t*sc.TIME_S, f0, fc), start_time=0,
                          end_time=end, is_integrated=False, center_frequency=f0*sc.TIME_S,
                          fwidth=fc*sc.TIME_S)
    # E_unit=1 V/m, J_unit=eps0*c/a. A point source is an integrated
    # current density: I*dz/(eps0*c*a^2). Meep multiplies by resolution^3:
    # v1.34.0 src/sources.cpp:478–484. Thus J is nonzero on ONE Ez edge.
    amplitude = cm.DX_MM/(cm.EPS0*cm.C0*sc.A_M)
    # A plain function is required: Simulation assigns callback attributes
    # (v1.34.0 python/simulation.py:2015–2018); bound methods reject them.
    sim = mp.Simulation(cell_size=mp.Vector3(*cm.DOMAIN_MM),
                        geometry_center=mp.Vector3(12,12,4), dimensions=3,
                        resolution=2, Courant=courant, boundary_layers=[],
                        eps_averaging=False, material_function=lambda point: scene.material_function(point),
                        extra_materials=[mp.Medium(epsilon=2.2, D_conductivity=1)],
                        sources=[mp.Source(src, component=mp.Ez,
                                           center=mp.Vector3(*source_position), amplitude=amplitude)])
    sim.init_sim()
    return sim, scene


def grid_check(sim):
    """metadata are voxel centres; derive node planes by subtracting D/2.

    Meep v1.34.0 python/simulation.py get_array_metadata and get_array;
    src/meep/vec.hpp:1132–1140 defines the native component shifts.
    Also check component-specific slice corners (no interpolation inference).
    """
    import meep as mp
    axes = sim.get_array_metadata(center=mp.Vector3(12,12,4), size=mp.Vector3(23.5,23.5,7.5))[:3]
    out = {}
    for j, axis in enumerate(axes):
        axis = np.asarray(axis)
        expected = (np.arange(sc.SHAPE[j])+.5)*cm.DX_MM
        if len(axis) != len(expected) or not np.allclose(axis, expected, rtol=0, atol=1e-12):
            raise RuntimeError('metadata cell centres do not match declared planes: '+repr(axis))
        out['xyz'[j]] = axis
    for name in ('Ex','Ey','Ez'):
        dims, lo, hi = sim.get_array_slice_dimensions(getattr(mp,name))
        # The returned extrema are actual component grid locations, source
        # python/simulation.py:get_array_slice_dimensions (cgrid=component).
        d = ('Ex','Ey','Ez').index(name)
        for j in range(3):
            shift = .25 if j == d else 0.
            for v in (lo[j], hi[j]):
                if abs((v-shift)/.5-round((v-shift)/.5)) > 1e-10:
                    raise RuntimeError('native '+name+' grid is displaced')
        out[name] = dict(dimensions=dims, first=list(lo), last=list(hi))
    return out


def port_spectra(rec, f, T=None):
    dt = rec['v1_t'][1] - rec['v1_t'][0]
    rec = sc.port_voltage_form_c(rec, dt)
    I = ro.dft(rec['i_src_t'], rec['i_src'], f, T)
    V1 = ro.dft(rec['v1_t'], rec['v1'], f, T)
    V2 = ro.dft(rec['v2_t'], rec['v2'], f, T)
    return 2*V1/(Z0*I)-1, 2*V2/(Z0*I)


def s21_host(rec, f, T=None):
    return port_spectra(rec, f, T)[1]


def end_energy(rec):
    """: every port's late energy relative to the DRIVE peak
    (largest port energy anywhere in the record), not to its own peak, so an
    undriven port is not judged by noise over noise. Same energy and late
    window (last 2 ns) as r29_openems.end_energy; the self-normalised values go to meta separately."""
    e = {}
    for p in ('1', '2'):
        u = rec['u'+p]; tu = rec['u'+p+'_t']; i = np.interp(tu, rec['i'+p+'_t'], rec['i'+p])
        e[p] = (u*u/Z0+Z0*i*i, tu >= tu[-1]-2e-9)
    drive = max(float(x.max()) for x, _ in e.values())
    out = {'port'+p: float(10*np.log10(max(float(x[late].max())/drive, 1e-300))) for p, (x, late) in e.items()}
    return out


def passivity(rec):
    n = len(rec['v1']); nfft = 1 << math.ceil(math.log2(2*n))
    dt = rec['v1_t'][1] - rec['v1_t'][0]
    rec = sc.port_voltage_form_c(rec, dt)
    f, V1 = ro.fft_spectra(rec['v1_t'], rec['v1'], nfft)
    _, V2 = ro.fft_spectra(rec['v2_t'], rec['v2'], nfft)
    _, I = ro.fft_spectra(rec['i_src_t'], rec['i_src'], nfft)
    band = (f > 1e9) & (f < 15e9)
    power = abs(I)**2
    excited = band & (power >= .01*power[band].max())
    with np.errstate(divide='ignore', invalid='ignore'):
        total = abs(2*V1/(Z0*I)-1)**2+abs(2*V2/(Z0*I))**2
    k = np.flatnonzero(excited); j = k[np.argmax(total[k])]
    return dict(definition='|S11|^2+|S21|^2, full-rate Norton port records, 2x zero-padded FFT',
                excited_rule='source-current power >= 1% of peak within 1–15 GHz (openEMS rule)',
                max_sum=float(total[j]), at_hz=float(f[j]), bar=1.001,
                bin_spacing_hz=float(f[1]-f[0]), excited_bins=len(k),
                excited_band_hz=[float(f[k[0]]),float(f[k[-1]])],
                bins_above_bar=int(np.count_nonzero(total[k] > 1.001)))


def run_cavity(out, label, u, s, tau=None, dft_freqs=None, *,
               f0=10e9, fc=5e9, record_s=None, courant=.5, **scene_options):
    import meep as mp
    dest = Path(out)/label; (dest/'long').mkdir(parents=True, exist_ok=True)
    sim, scene = build(u, s, f0=f0, fc=fc, courant=courant, **scene_options); grid = grid_check(sim)
    dt = float(sim.fields.dt); dt_s = dt*sc.TIME_S
    if courant == .25 and abs(dt_s/(0.5*8.339102379953802e-13)-1) > 1e-9:
        raise RuntimeError(f'p2 solver dt is not half the reference: {dt_s!r}')
    tau = max(cm.tau_bound(s,u), tau or 0.)
    nrts = (math.ceil((24*tau+18/(2*np.pi*fc))/dt_s)+1 if record_s is None
            else math.ceil(record_s/dt_s)+1)
    monitor = None
    if dft_freqs is not None:
        monitor = sim.add_dft_fields([mp.Ez], np.asarray(dft_freqs)*sc.TIME_S,
                                    center=mp.Vector3(12,18,.25), size=mp.Vector3(),
                                    yee_grid=True, decimation_factor=1)
        # DFT objects added after init are initialized by run, before stepping.
    data = np.empty((nrts, 6), dtype=np.float64)
    times = np.empty(nrts, dtype=np.float64)
    probes = [(mp.Ez if p['kind']=='E' else mp.Hy, mp.Vector3(*p['position'])) for p in cm.PROBES]
    p1, p2 = mp.Vector3(6,12,.25), mp.Vector3(12,18,.25)
    count = 0
    def save(sim):
        nonlocal count
        # run invokes callbacks at t=0 as well; no DFT update has happened there.
        if sim.round_time() == 0 or count == nrts: return
        t = sim.meep_time()*sc.TIME_S
        times[count] = t
        # Meep H is eta0*H_SI; convert at recording, before identification.
        data[count,:3] = np.asarray([sim.get_field_point(c,p).real for c,p in probes])*PROBE_SI_FACTORS
        data[count,3:5] = [-sim.get_field_point(mp.Ez,p).real*cm.DX_MM*sc.A_M for p in (p1,p2)]
        # Electric current updates D at the E half-step, src/step.cpp.
        data[count,5] = sc.gauss_current(t-dt_s/2, f0, fc)
        count += 1
    start = time.monotonic()
    sim.run(save, until=nrts*dt)
    wall = time.monotonic()-start
    if count != nrts: raise RuntimeError(f'full-rate record length {count} != {nrts}')
    rec = {}
    for j, name in enumerate(('ez_a','ez_b','hy_c','v1','v2','i_src')):
        rec[name] = data[:,j]
        rec[name+'_t'] = times-(dt_s/2 if name in ('hy_c','i_src') else 0)
    # Legacy aliases support record readers/end-energy only. S uses i_src
    # directly on its own times; no interpolated current enters a DFT.
    rec.update(u1=rec['v1'], u2=rec['v2'], u1_t=times, u2_t=times,
               i1=np.interp(times,rec['i_src_t'],rec['i_src'])-rec['v1']/Z0,
               i2=-rec['v2']/Z0, i1_t=times, i2_t=times,
               et=rec['i_src'], et_t=rec['i_src_t'])
    if not all(np.isfinite(v).all() for v in rec.values()): raise RuntimeError('nonfinite record')
    record_metadata = dict(f0=f0, fc=fc, probe_units=dict(ez_a='V/m',ez_b='V/m',hy_c='A/m'),
                           hy_c_meep_to_A_per_m=float(PROBE_SI_FACTORS[2]))
    np.savez(dest/'long'/'raw_record.npz', **rec, metadata_json=json.dumps(record_metadata))
    if monitor is not None:
        native = np.array([np.asarray(sim.get_dft_array(monitor,mp.Ez,i)).squeeze().item()
                           for i in range(len(dft_freqs))])
        # v1.34.0 src/dft.cpp:225,271: dt/sqrt(2*pi), exp(+i*w*t).
        # Convert E in Meep time units to V in SI seconds, host negative sign.
        native = np.conj(native)*math.sqrt(2*np.pi)*sc.TIME_S*(-cm.DX_MM*sc.A_M)
        np.savez(dest/'native_dft.npz', frequency_hz=dft_freqs, v2=native)
    tp = ro.pulse_peak(rec); tp['definition'] = 'time of max |source current|, full-rate half-step record'
    tp['envelope_centre_s'] = 9/(2*np.pi*fc)
    meta = dict(label=label,u=u,s=s,f0=f0,fc=fc,record_s=record_s,courant=courant,nrts=nrts,solver='meep',port_form=PORT_FORM,solver_dt_s=dt_s,
                nrts_rule=('ceil((24*max(tau_bound,qualification_tau)+pulse_duration)/dt)+1'
                           if record_s is None else 'ceil(record_s/dt)+1'),
                tau_bound_s=tau,wall_s=wall,wall_s_per_1e5_steps=wall/nrts*1e5,threads=1,
                record_end_s=times[-1],port_sample_dt_s=dt_s,probe_sample_dt_s=dt_s,
                end_port_energy_db=end_energy(rec),end_port_energy_db_self_normalised_reported=ro.end_energy(rec),
                end_port_energy_reference='drive peak',pulse_peak=tp,grid=grid,
                material_query_counts=scene.query_counts,raw_record=str(dest/'long'/'raw_record.npz'))
    write(dest/'meta.json',meta); sim.reset_meep()
    return rec,meta,dest


def _solve(job):
    out,label,u,s,tau,freqs,courant = job
    versions()
    return str(run_cavity(out,label,u,s,tau,freqs,courant=courant)[2])


def solve_many(a, jobs, tau=None, freqs=None, *, courant=.5):
    # spawn + max_tasks_per_child=1: no Meep state or threads reused between points.
    with ProcessPoolExecutor(max_workers=min(a.parallel,16,len(jobs)),
                             mp_context=multiprocessing.get_context('spawn'),
                             max_tasks_per_child=1) as ex:
        fut = {lab:ex.submit(_solve,(a.out,lab,u,s,tau,freqs,courant)) for lab,u,s in jobs}
        return {lab:Path(f.result()) for lab,f in fut.items()}


def probes_decimated(rec, stages):
    Y,dt = oe.probe_matrix(rec)
    for q in stages: Y = signal.decimate(Y,q,ftype='fir',axis=0,zero_phase=True)
    return Y,dt*math.prod(stages)


def identify_only(rec,meta,ident,f_ref,stages=(3,3)):
    Y,dt = probes_decimated(rec,stages)
    p,info,md = cm.poles(ident,Y,dt,f_ref,fallback=True,rule=cm.PAIR_RULE)
    row = dict(label=meta['label'],u=meta['u'],s=meta['s'],identification=info,
               record_end_s=meta['record_end_s'],end_port_energy_db=meta['end_port_energy_db'],
               wall_s=meta['wall_s'],versions=versions(),port_form=PORT_FORM,
               sampling=dict(stages=list(stages),zero_phase=True,filter='FIR',full_rate_ports=True))
    if p is None: row['failure']='required pair-plus-floor pair unavailable'; return row
    row.update(md); row['poles']=p
    row['record_over_max_tau']=meta['record_end_s']/md['max_tau_s']
    return row


def analyse(rec,meta,ident,f_ref,mid=None):
    row=identify_only(rec,meta,ident,f_ref)
    if 'failure' in row: return row
    q = dict(fc_hz=row['centre_hz'],alpha_q_per_s=row['alpha_mean_per_s'],
             tau_q_s=row['tau_s'],HWHM_q_hz=row['HWHM_hz']) if mid is None else mid
    fit,arrays=cm.fit(lambda f:s21_host(rec,f),row['poles'],q['fc_hz'],q['HWHM_q_hz'])
    for item,r in zip(row['identification']['poles_within_band'],fit['residues']): item['S21_residue']=r
    row.update(fit); row['q']=q
    row['centre_minus_fc_linewidths']=(row['centre_hz']-q['fc_hz'])/(2*q['HWHM_q_hz'])
    bins=cm.bins(q['fc_hz'],q['HWHM_q_hz']); jt=[]
    for k in cm.KS:
        T=meta['pulse_peak']['t_peak_s']+k*q['tau_q_s']
        if T>meta['record_end_s']: raise RuntimeError('T beyond record')
        z=s21_host(rec,bins,T); J,P=cm.objective(z)
        jt.append(dict(k=k,T_from_pulse_peak_s=k*q['tau_q_s'],T_absolute_s=T,J=J,S21=z,
                       power_c=P[0],power_plus=P[1],power_minus=P[2]))
    row['J_T']=jt; row['bins_hz']=bins
    row['long_record_S21_bins']=s21_host(rec,bins)
    row['long_record_J']=cm.objective(row['long_record_S21_bins'])[0]
    fl=q['fc_hz']+np.linspace(-10,10,2001)*q['HWHM_q_hz']
    row['_long_curve']=(fl,s21_host(rec,fl)); row['_fit_arrays']=arrays
    return row


def g5_pass(c):
    return all(c[k] for k in ('residue_phase_in_150_180','alpha_difference_le_0p1',
                             'residue_ratio_in_0p8_1p25','reconstruction_le_0p05'))


def qg2(rec,ident):
    Y,dt=probes_decimated(rec,(2,17)); lo=math.ceil(400e-9/dt); hi=min(len(Y),lo+4096)
    model=ident(Y,dt,lo,hi,freq_max=cm.FREQ_MAX)
    dr5=cm.pair_plus_floor(Y,dt,lo,hi,model.s,10.4e9)
    g=dict(dr5,window='W2',window_s=[lo*dt,hi*dt],rank=model.rank,
           sampling=dict(stages=[2,17],filter='FIR',zero_phase=True,cap=4096),
           sample_dt_s=dt,bar_split_over_alpha=.05)
    g['passes_bar']=False
    if dr5['pair_exists']:
        pair=np.asarray(model.s)[dr5['pair_index']]; abar=-pair.real.mean()
        g.update(f_ref_hz=pair.imag.mean()/(2*np.pi),split_over_alpha=np.diff(pair.imag)[0]/(2*abar),
                 alpha_mean_per_s=abar,max_tau_s=max(-1/pair.real),pair=pair)
        g['passes_bar']=bool(g['split_over_alpha']<.05 and dr5['n_extra_poles']==0)
        g['E1']=dict(predicted_hz=10.39810e9,measured_hz=g['f_ref_hz'],bar_hz=.1e6,
                     absolute_difference_hz=abs(g['f_ref_hz']-10.39810e9))
    return g


def require_gates(a):
    path=Path(a.gates) if a.gates else a.out.parents[1]/'m_gates_meep'/'results'/'m_gates.json'
    gates=json.loads(path.read_text())
    if gates.get('stopped_at') is not None or not all(gates.get(k,{}).get('passes',False) for k in ('M0','M1','M2')):
        raise RuntimeError('m_gates missing or failed: '+str(path))


def mode_qual(a):
    require_gates(a); rd=cm.load_ringdown(a.product)
    gj=dict(solver='meep',port_form=PORT_FORM,pair_rule=cm.PAIR_RULE)
    def dump(): write(a.out/'qual.json',gj)
    d=solve_many(a,[('qg2_u0',0.,cm.EPS_FILL)])['qg2_u0']; rec,meta=oe.reload(d)
    g=qg2(rec,rd.identify)
    g.update(record_end_s=meta['record_end_s'],end_port_energy_db=meta['end_port_energy_db'])
    if g.get('max_tau_s'):
        g['record_over_max_tau']=meta['record_end_s']/g['max_tau_s']
    write(d/'point.json',dict(g,label='qg2_u0',u=0.,s=cm.EPS_FILL))
    gj['QG2']=g; dump()
    if not g['passes_bar']: gj['stopped_at']='QG2'; dump(); return 3
    f_ref=g['f_ref_hz']; gj['f_ref_hz']=f_ref
    d=solve_many(a,[('qc_u0.02',cm.U_QC,cm.EPS_FILL)],g['max_tau_s'])['qc_u0.02']
    rec,meta=oe.reload(d); row=identify_only(rec,meta,rd.identify,f_ref); idn=row['identification']
    qc=dict(n_poles_in_band=idn['n_poles_in_band'],every_pole_within_band=idn['every_pole_within_band'],
            pair_rule=cm.PAIR_RULE,pair_exists=idn['pair_exists'],n_extra_poles=idn['n_extra_poles'],
            poles_in_band_dr5=idn['poles_in_band_dr5'],G3=passivity(rec),passes=False)
    if 'failure' not in row:
        fi,arr=cm.fit(lambda f:s21_host(rec,f),row['poles'],row['centre_hz'],row['HWHM_hz'])
        np.savez(d/'qc_fit.npz',**arr); rr=np.abs(fi['residues'])
        qc.update(centre_hz=row['centre_hz'],delta_over_alpha=row['delta_over_alpha'],residues=fi['residues'],
                  residue_magnitude_min_over_max=min(rr)/max(rr),conditions=fi['conditions'],
                  record_over_max_tau=row['record_over_max_tau'],end_port_energy_db=row['end_port_energy_db'])
        qc['passes']=bool(qc['pair_exists'] and qc['n_extra_poles']==0 and min(rr)/max(rr)>=.5 and g5_pass(fi['conditions']))
    else: qc['failure']=row['failure']
    write(d/'point.json',row); gj['QC']=qc; dump()
    if not qc['passes']: gj['stopped_at']='QC'; dump(); return 3
    jobs=[('ql_u%g'%u,u,cm.EPS_FILL) for u in cm.U_QL]
    res=solve_many(a,jobs,max(g['max_tau_s'],row['max_tau_s'])); rows=[]
    for lab,_,_ in jobs:
        rec,meta=oe.reload(res[lab]); r=identify_only(rec,meta,rd.identify,f_ref)
        write(res[lab]/'point.json',r); rows.append(r)
    if any('failure' in r or r['identification']['n_extra_poles'] for r in rows):
        gj.update(QL=dict(runs=rows,passes=False),stopped_at='QL (pair or extra pole)'); dump(); return 3
    line=cm.ql_line(*rows); line.update(runs=rows,pair_rule=cm.PAIR_RULE,
                                     passes=line['inside_0_0p1'],f_ref_hz=f_ref,
                                     max_tau_s=max(g['max_tau_s'],*(r['max_tau_s'] for r in rows)))
    gj.update(QL=line,line=line,stopped_at=None if line['passes'] else 'QL (line outside [0, 0.1])')
    gj['E2']=dict(slope_per_u=line['slope_per_u'],reference=80.,relative_difference=abs(line['slope_per_u']/80.-1),bar=.01)
    dump(); return 0 if line['passes'] else 3


def mode_p2(a):
    require_gates(a)
    qual=json.loads(Path(a.line).read_text()); rd=cm.load_ringdown(a.product)
    label='qc_u0.02_courant0.25'
    d=solve_many(a,[(label,cm.U_QC,cm.EPS_FILL)],qual['QG2']['max_tau_s'],
                 courant=.25)[label]
    rec,meta=oe.reload(d)
    # The worker must have run at Courant 0.25: check what the run recorded, not the argument.
    if meta.get('courant')!=.25 or abs(meta['solver_dt_s']/4.169551189976901e-13-1)>1e-9:
        raise RuntimeError(f"p2 ran at courant={meta.get('courant')!r}, dt={meta['solver_dt_s']!r}")
    row=identify_only(rec,meta,rd.identify,f_ref=qual['f_ref_hz'],stages=(2,3,3))
    write(d/'point.json',row)
    idn=row['identification']
    summary=dict(solver='meep',port_form=PORT_FORM,courant=meta['courant'],solver_dt_s=meta['solver_dt_s'],
                 record_end_s=meta['record_end_s'],end_port_energy_db=meta['end_port_energy_db'],
                 identification={key:idn[key] for key in
                                 ('n_poles_in_band','every_pole_within_band','poles_within_band',
                                  'pair_exists','n_extra_poles','poles_in_band_dr5')})
    if 'failure' in row:
        summary['failure']=row['failure']
    else:
        summary.update({key:row[key] for key in
                        ('centre_hz','delta_over_alpha','alpha_mean_per_s')})
    write(a.out/'p2.json',summary)
    return 3 if 'failure' in row else 0


def scan_point(d, i, im, mid, rd, f_ref):
    rec,meta=oe.reload(d); row=analyse(rec,meta,rd.identify,f_ref,None if i==im else mid)
    if 'failure' in row: return row
    native=np.load(d/'native_dft.npz'); host=ro.dft(rec['v2_t'],rec['v2'],native['frequency_hz'])
    rel=abs(host-native['v2'])/np.maximum(abs(native['v2']),np.finfo(float).tiny)
    g4=dict(definition='host DFT of saved V2 vs native Meep DFT on port-2 Ez edge',
            max_relative_difference=float(rel.max()),bar=1e-6,frequency_hz=native['frequency_hz'],
            frequency_source='same-duration mid-design identification pilot, 241 bins over +/-6 HWHM plus 3 objective bins')
    np.savez(d/'g4.npz',f=native['frequency_hz'],host=host,native=native['v2'])
    row.update(G3=passivity(rec),G4m=g4,pulse_peak=meta['pulse_peak'],solver_dt_s=meta['solver_dt_s'],
               nrts=meta['nrts'],port_sample_dt_s=meta['port_sample_dt_s'],probe_sample_dt_s=meta['probe_sample_dt_s'],index=i)
    oe.save_row(d,row)
    return row


def point_summary(lab,u,s,row,meta):
    g4=row['G4m']
    return dict(label=lab,u=u,s=s,d_a=row['delta_over_alpha'],n_band=row['identification']['n_poles_in_band'],
                n_extra=row['identification']['n_extra_poles'],drift_linewidths=row['centre_minus_fc_linewidths'],
                over_tau=row['record_over_max_tau'],G3=row['G3']['max_sum'],G4m=g4['max_relative_difference'],
                energy=row['end_port_energy_db'],wall=meta['wall_s'])


def mode_scan(a):
    rd=cm.load_ringdown(a.product); qual=json.loads(Path(a.line).read_text()); line=qual['line']
    if qual.get('stopped_at') is not None or not line['passes']: raise RuntimeError('qualification failed')
    us=list(line['u_line']); im=line['mid_index']; um=line['u_m']; f_ref=line['f_ref_hz']
    if len(us)!=18: raise RuntimeError('scan requires exactly 18 points')
    out=dict(solver='meep',port_form=PORT_FORM,line_source=str(a.line),pair_rule=cm.PAIR_RULE)
    def dump(): write(a.out/'scan.json',out)
    tau=line['max_tau_s']
    if line['s_correction_needed']:
        jobs=[('dfds_s%.2f'%s,um,s) for s in cm.S_DFDS]; res=solve_many(a,jobs,tau); pair=[]
        for lab,_,_ in jobs:
            rec,meta=oe.reload(res[lab]); row=identify_only(rec,meta,rd.identify,f_ref)
            write(res[lab]/'point.json',row)
            if 'failure' in row: raise RuntimeError('df/ds pair unavailable')
            pair.append(row)
        dfds,s_of_u=cm.s_law(line,pair[0]['centre_hz'],pair[1]['centre_hz'])
        out['centre_law']=dict(dfds_hz=dfds,runs=pair,s_line=[s_of_u(u) for u in us])
    else:
        s_of_u=lambda u:cm.EPS_FILL; out['centre_law']=dict(note='s = 2.2 held (QL centre move <= 0.3 linewidth)')
    # Determine the mid design's own bins before adding native DFT monitors.
    # This pilot is a full-length separate process; final mid record is made
    
    lab='mid_identification'; d=solve_many(a,[(lab,um,s_of_u(um))],tau)[lab]
    rec,meta=oe.reload(d); r=identify_only(rec,meta,rd.identify,f_ref)
    if 'failure' in r: raise RuntimeError(r['failure'])
    mid=dict(fc_hz=r['centre_hz'],alpha_q_per_s=r['alpha_mean_per_s'],tau_q_s=r['tau_s'],HWHM_q_hz=r['HWHM_hz'])
    fw=np.concatenate([mid['fc_hz']+np.linspace(-6,6,241)*mid['HWHM_q_hz'],cm.bins(mid['fc_hz'],mid['HWHM_q_hz'])])
    # Keep the same duration as the pilot, so the mid identification's
    # decimated array and sample interval are reproduced exactly.
    jobs=[('u%.6f'%u,u,s_of_u(u)) for u in us]; res=solve_many(a,jobs,tau,fw)
    out['scan_dirs']={k:str(v) for k,v in res.items()}; dump(); points=[]
    for i in [im]+[j for j in range(18) if j!=im]:
        lab,u,s=jobs[i]; d=res[lab]; row=scan_point(d,i,im,mid,rd,f_ref)
        if 'failure' in row: write(d/'point.json',row); out['stopped_at']='identification at '+lab; dump(); return 3
        meta=json.loads((d/'meta.json').read_text())
        if i==im:
            mid=row['q']
            write(a.out/'mid.json',dict(mid,s=s,u=u,t_peak_s=meta['pulse_peak']['t_peak_s']))
        points.append(point_summary(lab,u,s,row,meta))
        if i==im:
            out['G5_mid']=dict(row['conditions'],record_over_max_tau=row['record_over_max_tau'])
            if not g5_pass(row['conditions']): out['stopped_at']='G5'; dump(); return 3
    out['points']=points
    out['points_with_extra_pole_reported_not_dropped']=[p['label'] for p in points if p['n_extra']>0]
    bad=[p for p in points if p['G3']>1.001 or p['G4m']>1e-6 or p['over_tau']<16 or max(p['energy'].values())> -80]
    out['points_failing_G3_G4m_16tau_80dB']=bad
    out['max_abs_drift_linewidths']=max(abs(p['drift_linewidths']) for p in points)
    out['drift_flag_gt_0p3']=out['max_abs_drift_linewidths']>.3
    out['stopped_at']=None if not bad else 'per-point gate (see list)'; dump()
    return 0 if not bad else 3


def _scan_rest_point(d, i, im, mid, product, f_ref, out):
    # Modules cannot cross a spawn queue; load the unchanged product in the worker.
    rd=cm.load_ringdown(product)
    row=scan_point(d,i,im,mid,rd,f_ref)
    if 'failure' in row: write(d/'point.json',row)
    cm.write(d/'analysed_in.json',dict(mode='scan_rest',utc=datetime.now(timezone.utc).isoformat(),
                                    versions=versions(),port_form=PORT_FORM,out=str(out)))
    return row


def mode_scan_rest(a):
    qual=json.loads(Path(a.line).read_text()); line=qual['line']
    if qual.get('stopped_at') is not None or not line['passes']: raise RuntimeError('qualification failed')
    us=list(line['u_line']); im=line['mid_index']; um=line['u_m']; f_ref=line['f_ref_hz']
    if len(us)!=18: raise RuntimeError('scan requires exactly 18 points')
    if line['s_correction_needed']: raise RuntimeError('scan_rest does not support s correction')
    s_of_u=lambda u:cm.EPS_FILL
    jobs=[('u%.6f'%u,u,s_of_u(u)) for u in us]
    scan=Path(a.scan)
    out=dict(solver='meep',port_form=PORT_FORM,line_source=str(a.line),pair_rule=cm.PAIR_RULE,
             centre_law=dict(note='s = 2.2 held (QL centre move <= 0.3 linewidth)'),
             scan_dirs={lab:str(scan/lab) for lab,_,_ in jobs},scan_source=str(a.scan),
             analysed_here=[],already_done=[])
    def dump(): write(a.out/'scan.json',out)
    missing=[str(scan/lab/name) for lab,_,_ in jobs
             for name in ('long/raw_record.npz','meta.json') if not (scan/lab/name).is_file()]
    if missing:
        out.update(missing=missing,stopped_at='missing records'); dump()
        print('scan_rest missing records:',json.dumps(missing),flush=True); return 3
    rows={}; todo=[]
    for i,(lab,_,_) in enumerate(jobs):
        path=scan/lab/'point.json'
        try: row=json.loads(path.read_text()) if path.exists() else None
        except json.JSONDecodeError: row=None   # truncated by the cap kill: analyse again
        if row is not None and 'failure' not in row:
            rows[i]=row; out['already_done'].append(lab)
        else: todo.append(i)
    if im not in rows:
        out['stopped_at']='mid not analysed'; dump()
        print('mid not analysed',flush=True); return 3
    mid_row=rows[im]; mid=mid_row['q']
    out['G5_mid']=dict(mid_row['conditions'],record_over_max_tau=mid_row['record_over_max_tau'])
    if todo:
        with ProcessPoolExecutor(max_workers=min(a.parallel,len(todo),6),
                                 mp_context=multiprocessing.get_context('spawn'),
                                 max_tasks_per_child=1) as ex:
            futures={i:ex.submit(_scan_rest_point,scan/jobs[i][0],i,im,mid,a.product,f_ref,a.out)
                     for i in todo}
            for i,future in futures.items():
                rows[i]=future.result(); out['analysed_here'].append(jobs[i][0])
    failures={jobs[i][0]:rows[i] for i in todo if 'failure' in rows[i]}
    points=[]
    for i in [im]+[j for j in range(18) if j!=im]:
        lab,u,s=jobs[i]; row=rows[i]
        # Failed identifications have no numerical summary; retain their full rows separately.
        if 'failure' in row: continue
        meta=json.loads((scan/lab/'meta.json').read_text())
        points.append(point_summary(lab,u,s,row,meta))
    out['points']=points
    out['points_with_extra_pole_reported_not_dropped']=[p['label'] for p in points if p['n_extra']>0]
    bad=[p for p in points if p['G3']>1.001 or p['G4m']>1e-6 or p['over_tau']<16 or max(p['energy'].values())> -80]
    out['points_failing_G3_G4m_16tau_80dB']=bad
    out['max_abs_drift_linewidths']=max(abs(p['drift_linewidths']) for p in points)
    out['drift_flag_gt_0p3']=out['max_abs_drift_linewidths']>.3
    out['stopped_at']=None if not bad else 'per-point gate (see list)'
    if failures: out.update(failures=failures,stopped_at='identification (see failures)')
    dump(); return 0 if not bad and not failures else 3


def gate_m1_case(out, label):
    import meep as mp
    eps,sigma = (1.,0.) if label == 'lossless' else (cm.EPS_FILL,cm.KAPPA)
    sim,scene=build(0,eps,source_position=(5.5,7,3.25),walls=False,insert=False,
                    ports=False,fill_eps=eps,fill_sigma=sigma)
    grid=grid_check(sim); dt=float(sim.fields.dt)*sc.TIME_S
    D=cm.DX_MM*sc.A_M
    spatial=np.sin(np.pi*D/.024/2)**2*2/D**2
    expected=np.arcsin(cm.C0*dt*math.sqrt(spatial/eps))*2/dt/(2*np.pi)
    h=mp.Harminv(mp.Ez,mp.Vector3(9.5,11,4.25),expected*sc.TIME_S,.1*expected*sc.TIME_S)
    sim.run(mp.after_sources(h),until_after_sources=24*cm.tau_bound(cm.EPS_FILL,0)/sc.TIME_S)
    if not h.modes: raise RuntimeError('M1 '+label+': Harminv returned no mode')
    m=min(h.modes,key=lambda m:abs(m.freq/sc.TIME_S-expected))
    frequency=m.freq/sc.TIME_S; alpha=-2*np.pi*m.decay/sc.TIME_S
    alpha_expected=sigma/(2*cm.EPS0*eps)
    row=dict(case=label,grid=grid,meep_dt_s=dt,frequency_hz=frequency,
             yee_frequency_hz=expected,frequency_relative_error=abs(frequency/expected-1),
             alpha_per_s=alpha,expected_alpha_per_s=alpha_expected,
             alpha_relative_error=abs(alpha/alpha_expected-1) if sigma else None,
             source_position_mm=[5.5,7,3.25],probe_position_mm=[9.5,11,4.25],
             harminv_error=m.err)
    row['passes']=bool(row['frequency_relative_error']<=1e-5 if not sigma else row['alpha_relative_error']<=1e-3)
    sim.reset_meep()
    return row


def native_edge_points(data):
    import meep as mp
    xyz=np.stack(np.meshgrid(*data['axes'],indexing='ij'),axis=-1)
    return xyz,[mp.Vector3(*p) for p in xyz.reshape(-1,3)]


def metal_field_ratios(fields, edges):
    """All-edge maximum: one all-edge maximum across all components on this read step."""
    peak=max(float(np.max(np.abs(values))) for values in fields.values())
    # All-zero fields satisfy 0 <= 1e-12 * 0, without a 0/0 diagnostic.
    return {name:float(np.max(np.abs(values[edges[name]['metal']]),initial=0))/peak if peak else 0.
            for name,values in fields.items()}


def gate_m2(out):
    import meep as mp
    sim,scene=build(.02,cm.EPS_FILL); grid=grid_check(sim)
    result=dict(grid=grid,meep_dt_s=float(sim.fields.dt)*sc.TIME_S,steps=2000,
                read_steps=M2_READ_STEPS,read_step_count=len(M2_READ_STEPS))
    checked=0; mismatches=0; maxrel=0.; mixed=[]; pointsets={}; metal_points={}; active={}; saved={}
    # get_field_point uses fields::get_field(component, vec), monitor.cpp:33–40,
    # interpolation on that component only. At its midpoint weight is exactly 1.
    # get_array instead interpolates onto voxel centres and cannot judge PEC
    # edges. Array coordinates below derive from get_array_metadata's centres
    # and native component offsets, verified by grid_check above.
    for name,data in scene.edges.items():
        xyz,points=native_edge_points(data); pointsets[name]=points
        #: Meep's chunks do not own points on the low-side outer planes (vec.cpp:454),
        # so get_chi1inv returns the outside-cell default 1.0 there (monitor.cpp:151-153). Those edges are
        # held by Meep's metallic cell boundary and judged by the field ratio only.
        owned=data['metal'] & np.all(xyz>0,axis=-1)
        metal_points[name]=[mp.vec(*p) for p in xyz[owned]]
        result.setdefault('chi1inv_low_side_boundary_edges_field_ratio_only',{})[name]=int(np.count_nonzero(data['metal'] & ~owned))
        active[name]=np.zeros(data['metal'].shape,bool)
        saved[name]=np.lib.format.open_memmap(out/('M2_'+name+'.npy'),mode='w+',dtype='float64',
                                             shape=(len(M2_READ_STEPS),)+data['metal'].shape)
        d=('Ex','Ey','Ez').index(name)
        boundary=(np.isin(xyz[...,0],[8,10,12,14,16]) |
                  np.isin(xyz[...,1],[8,10,12,14,16]) | np.isin(xyz[...,2],[2,6]))
        # Only insert boundary rectangles, not infinite planes through walls.
        inside=np.all((xyz>=cm.INSERT_MM[0]) & (xyz<=cm.INSERT_MM[1]),axis=-1)
        for index in np.argwhere(boundary & inside):
            idx=tuple(index); p=mp.vec(*xyz[idx])
            # Simulation has no get_chi1inv wrapper in 1.34.0. The bound
            # fields method returns this component: src/monitor.cpp:160–169.
            inv=complex(sim.fields.get_chi1inv(getattr(mp,name),(mp.X,mp.Y,mp.Z)[d],p))
            target=1/data['eps'][idx]
            rel=abs(inv-target)/abs(target); checked+=1; mismatches+=int(rel>1e-12); maxrel=max(maxrel,rel)
            mixed.append((d,*xyz[idx],complex(sim.get_epsilon_point(mp.Vector3(*xyz[idx]))).real,data['eps'][idx]))
    np.savez(out/'M2_material_readback.npz',get_epsilon_point_reported_only=np.asarray(mixed))
    result['component_inverse_permittivity']=dict(count_checked=checked,mismatches=mismatches,
                                                  max_relative_difference=maxrel,bar=1e-12)
    np.savez(out/'M2_coordinates.npz',**{name+'_'+axis:data['axes'][j]
                                      for name,data in scene.edges.items() for j,axis in enumerate('xyz')})
    worst_ratio={name:0. for name in scene.edges}
    worst_inv={name:0. for name in scene.edges}; field_wall=0.; read_wall=0.; read_index=0
    # chi1inv is static: read once.
    for name in scene.edges:
        direction=(mp.X,mp.Y,mp.Z)[('Ex','Ey','Ez').index(name)]
        worst_inv[name]=max((abs(complex(sim.fields.get_chi1inv(getattr(mp,name),direction,p)))
                             for p in metal_points[name]),default=0.)
    for step in range(1,2001):
        t=time.monotonic(); sim.fields.step(); field_wall+=time.monotonic()-t
        if step not in M2_READ_STEPS: continue
        t=time.monotonic(); fields={}
        for name,data in scene.edges.items():
            values=np.fromiter((sim.get_field_point(getattr(mp,name),p).real for p in pointsets[name]),
                               dtype=float,count=len(pointsets[name])).reshape(data['metal'].shape)
            fields[name]=values
            saved[name][read_index]=values
            active[name] |= values!=0
        for name,ratio in metal_field_ratios(fields,scene.edges).items():
            worst_ratio[name]=max(worst_ratio[name],ratio)
        read_index+=1; read_wall+=time.monotonic()-t
        if step%100==0: print('M2_SAVED_STEP',step,flush=True)
    for arr in saved.values(): arr.flush()
    zero_inside={}
    for name,data in scene.edges.items():
        # Every nonmetal edge in this scene is inside the realized disk.
        zero_inside[name]=int(np.count_nonzero(~data['metal'] & ~active[name]))
    # Reconstruct cells from their four horizontal edges at interior z=4.
    # A metal cell has all four metal. Every disk cell has at least one
    # nonmetal boundary edge; compare the whole mask and count, not count only.
    ex=scene.edges['Ex']['metal'][:,:,8]; ey=scene.edges['Ey']['metal'][:,:,8]
    reconstructed=~(ex[:,:-1] & ex[:,1:] & ey[:-1,:] & ey[1:,:])
    np.save(out/'M2_disk_from_edges.npy',reconstructed)
    port_edges=np.argwhere(scene.edges['Ez']['sigma']-cm.KAPPA>1)
    ports_ok=port_edges.tolist()==[[12,24,0],[24,36,0]] and all(
        scene.edges['Ez']['sigma'][tuple(p)]==cm.KAPPA+40 for p in port_edges)
    result.update(metal_field_worst_ratio=worst_ratio,metal_field_ratio_bar=1e-12,
                  metal_field_ratio_definition='max |E_component| on metal / max |E| over all component edges, each read step; all-zero step ratio = 0',
                  metal_chi1inv_worst_abs=worst_inv,metal_chi1inv_bar=1e-19,
                  metal_chi1inv_max_abs=max(worst_inv.values()),
                  nonmetal_identically_zero_edges=zero_inside,
                  disk_cells=int(reconstructed.sum()),disk_equal_declared=bool(np.array_equal(reconstructed,sc.DISK)),
                  extra_conductance_edges=port_edges,extra_conductance_S_per_m=40.,ports_exactly_one_edge_each=bool(ports_ok),
                  wall_s_per_1e5_steps=field_wall/2000*1e5,
                  field_step_wall_s=field_wall,snapshot_read_wall_s=read_wall,
                  timing_definition='sum of fields.step wall time / 2000 * 1e5; excludes snapshot point reads and disk writes',
                  material_query_counts=scene.query_counts)
    result['passes']=bool(all(v<=1e-12 for v in worst_ratio.values()) and
                          all(v<=1e-19 for v in worst_inv.values()) and not sum(zero_inside.values()) and
                          reconstructed.sum()==1804 and result['disk_equal_declared'] and not mismatches and ports_ok)
    sim.reset_meep()
    return result


def gate_m2_port_sign(out):
    # Empty-box check: same empty lossless box and Norton formulas, source in judged band.
    rec,meta,dest=run_cavity(out,'M2_port_sign',0,1.,f0=2.5e9,fc=1.5e9,record_s=20e-9,
                            walls=False,insert=False,ports=True,fill_eps=1.,fill_sigma=0.)
    f=np.linspace(1e9,4e9,301,endpoint=False); s11,_=port_spectra(rec,f)
    s11_short,_=port_spectra(rec,f,T=13.3e-9)
    zin=Z0*(1+s11)/(1-s11)
    # Report only: place each adjacent-voltage mean at its exact midpoint.
    mean_t=(rec['v1_t'][:-1]+rec['v1_t'][1:])/2
    mean_v=(rec['v1'][:-1]+rec['v1'][1:])/2
    s11_mean=2*ro.dft(mean_t,mean_v,f)/(Z0*ro.dft(rec['i_src_t'],rec['i_src'],f))-1
    np.savez(dest/'port_sign.npz',frequency_hz=f,S11=s11,Z_in=zin,
             S11_13p3ns=s11_short,S11_adjacent_mean=s11_mean,v1_adjacent_mean_t=mean_t)
    energy=meta['end_port_energy_db']
    settled=all(energy[k]<=-80 for k in ('port1','port2'))
    sign=dict(max_abs_S11_minus_one=float(np.max(abs(abs(s11)-1))),
              max_abs_S11_minus_one_13p3ns=float(np.max(abs(abs(s11_short)-1))),
              max_abs_S11_difference_13p3ns_vs_20ns=float(np.max(abs(s11_short-s11))),
              adjacent_mean_report_only=dict(max_abs_S11_minus_one=float(np.max(abs(abs(s11_mean)-1))),
                  time_array='(rec["v1_t"][:-1] + rec["v1_t"][1:])/2; saved as v1_adjacent_mean_t in port_sign.npz',
                  source_time_array='rec["i_src_t"] unchanged, full record'),
              predicted_max_abs_S11_minus_one=2e-4,
              f0=2.5e9,fc=1.5e9,record_s=20e-9,short_record_s=13.3e-9,
              end_port_energy_db=energy,end_port_energy_bar_db=-80,
              max_imag_Z_in_ohm=float(zin.imag.max()),bar=1e-3,frequency_hz=[f[0],f[-1]],
              passes=bool(settled and np.max(abs(abs(s11)-1))<=1e-3 and np.all(zin.imag<0)))
    if not settled: sign['verdict_reason']='cannot judge: record not settled'
    return sign


def _gate_task(out, section):
    """One fresh process per solve; inherited thread limits are set before NumPy."""
    start=time.monotonic()
    try:
        versions()
        if section.startswith('M1_'): row=gate_m1_case(out,section[3:])
        elif section=='M2_port_sign': row=gate_m2_port_sign(out)
        elif section=='M2_edges': row=gate_m2(out)
        else: raise ValueError(section)
    except Exception as exc:
        row=dict(passes=False,error=repr(exc))
    row.update(wall_s=time.monotonic()-start,threads=1)
    write(out/(section+'.json'),row)
    return row


def mode_m_gates(a):
    out=dict(solver='meep',port_form=PORT_FORM,stopped_at='M0',section_wall_s={})
    def dump(): write(a.out/'m_gates.json',out)
    only=getattr(a,'only',None)
    prior_path=getattr(a,'prior',None)
    if only == 'M2':
        if prior_path is None: raise ValueError('--only M2 requires --prior')
        prior_path=Path(prior_path)
        prior=json.loads(prior_path.read_text())
        if not all(prior.get(k,{}).get('passes',False) for k in ('M0','M1')):
            raise RuntimeError('--only M2 requires passing M0 and M1 in prior: '+str(prior_path))
        for name in ('M0','M1'):
            out[name]=dict(prior[name],from_prior=str(prior_path))
            out[name].setdefault('versions',prior.get('versions',{}))
            out[name].setdefault('result_path',str(prior_path))
        sections=('M2_port_sign',)
    else:
        if prior_path is not None: raise ValueError('--prior requires --only M2')
        dump(); tutorial=a.out/'M0_tutorial'; tutorial.mkdir(parents=True,exist_ok=True)
        # M0 runs in its own process before build() or EdgeScene is ever called.
        start=time.monotonic()
        if a.tutorial is None:
            receipt=HERE.parent/'meep_2d'/'inputs'/'tutorial.json'
            write(tutorial/'tutorial.json',dict(json.loads(receipt.read_text()),receipt=str(receipt.relative_to(HERE.parent.parent))))
            rc=0
        else:
            command=[sys.executable,str(HERE.parent/'meep_2d'/'tutorial_meep.py'),'--out',str(tutorial),'--tutorial',str(a.tutorial.resolve())]
            rc=subprocess.run(command,cwd=tutorial).returncode
        out['section_wall_s']['M0']=time.monotonic()-start
        path=tutorial/'tutorial.json'
        m0=json.loads(path.read_text()) if path.exists() else dict(passed=False,error='tutorial result missing')
        m0.update(name='Official Meep binary-grating adjoint/FD tutorial, resolution 200',
                  source_url=TUTORIAL_URL,run_path=str(tutorial),passes=bool(rc==0 and m0.get('passed')))
        write(path,m0)  # Include all three pinned versions in the tutorial result too.
        out['M0']=m0; dump(); print('M0',json.dumps(cm.clean(m0)),flush=True)
        if not m0['passes']: return 3
        sections=('M1_lossless','M1_lossy','M2_port_sign')
    out['stopped_at']='M2' if only else 'M1/M2(e)'; dump()
    with ProcessPoolExecutor(max_workers=len(sections),mp_context=multiprocessing.get_context('spawn'),
                             max_tasks_per_child=1) as ex:
        futures={name:ex.submit(_gate_task,a.out,name) for name in sections}
        rows={name:f.result() for name,f in futures.items()}
    out['section_wall_s'].update({name:r['wall_s'] for name,r in rows.items()})
    if not only:
        out['M1']=dict(runs=[rows[name] for name in sections[:2]],
                       passes=all(rows[name]['passes'] for name in sections[:2]),
                       frequency_bar=1e-5,decay_bar=1e-3)
    out['M2']=dict(port_sign=rows['M2_port_sign'],passes=False)
    dump()
    if not out['M1']['passes']: out['stopped_at']='M1'; dump(); return 3
    out['stopped_at']='M2'; dump()
    edges=_gate_task(a.out,'M2_edges')
    out['section_wall_s']['M2_edges']=edges['wall_s']
    out['M2']=dict(edges,port_sign=rows['M2_port_sign'],
                   passes=bool(edges['passes'] and rows['M2_port_sign']['passes']))
    dump()
    if not out['M2']['passes']: return 3
    out.update(stopped_at=None,meep_dt_s=out['M2']['meep_dt_s'],
               wall_s_per_1e5_steps=out['M2']['wall_s_per_1e5_steps'])
    dump(); return 0


def parse_args(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['m_gates','qual','scan','scan_rest','p2'])
    p.add_argument('--out',type=Path,required=True); p.add_argument('--product',required=True)
    p.add_argument('--scan',type=Path)
    p.add_argument('--line'); p.add_argument('--gates'); p.add_argument('--parallel',type=int,default=16)
    p.add_argument('--only',choices=['M2']); p.add_argument('--prior',type=Path)
    p.add_argument('--tutorial',type=Path)
    a=p.parse_args(argv)
    if (a.only or a.prior) and a.mode != 'm_gates': p.error('--only/--prior require --mode m_gates')
    if bool(a.only) != bool(a.prior): p.error('--only M2 and --prior are required together')
    if a.mode == 'p2' and (not a.line or not a.gates): p.error('--mode p2 requires --line and --gates')
    if a.mode == 'scan_rest' and (not a.line or not a.scan): p.error('--mode scan_rest requires --line and --scan')
    return a


def main():
    a=parse_args()
    if not 1<=a.parallel<=16: raise ValueError('parallel must be 1..16')
    a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=True)
    print('VERSIONS',json.dumps(versions()),flush=True)
    return dict(m_gates=mode_m_gates,qual=mode_qual,scan=mode_scan,scan_rest=mode_scan_rest,p2=mode_p2)[a.mode](a)


if __name__=='__main__': sys.exit(main())
