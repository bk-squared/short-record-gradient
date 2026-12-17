"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import math
import os
import resource
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import r29_openems_scene as sc
import r29_common as cm

Z0 = 50.


def capture(fdtd, sim_path, threads, **run_kw):
    """xo_openems.capture with optional Run keywords (debug_material for the preflight only)."""
    path = Path(sim_path).resolve(); path.mkdir(parents=True, exist_ok=True)
    log = path/'_openems_stdout.log'
    saved_out, saved_err = os.dup(1), os.dup(2)
    read_fd, write_fd = os.pipe()
    def reader():
        with log.open('wb') as f:
            while True:
                data = os.read(read_fd, 65536)
                if not data: break
                f.write(data); f.flush(); os.write(saved_out, data)
        os.close(read_fd)
    t = threading.Thread(target=reader); t.start()
    sys.stdout.flush(); sys.stderr.flush(); cwd = os.getcwd()
    try:
        os.dup2(write_fd, 1); os.dup2(write_fd, 2); os.close(write_fd)
        fdtd.Run(str(path), cleanup=True, verbose=1, numThreads=threads, **run_kw)
    finally:
        os.chdir(cwd)
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(saved_out, 1); os.dup2(saved_err, 2)
        t.join(); os.close(saved_out); os.close(saved_err)
    return log.read_text()


def rss():
    return dict(self_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                children_maxrss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024)


def read_table(path):
    header = [l for l in Path(path).read_text().splitlines()[:8] if l.startswith('%')]
    data = np.loadtxt(path, comments='%')
    return header, data


def dft(t, y, freqs, T=None):
    """round5_common.dft: host float64 DFT on the samples' own times, truncated at t <= T."""
    t = np.asarray(t, float); y = np.asarray(y, float); freqs = np.atleast_1d(np.asarray(freqs, float))
    keep = np.ones(len(t), bool) if T is None else t <= T
    tt = t[keep]; yy = y[keep]; dt = float(np.median(np.diff(t)))
    out = np.zeros(len(freqs), complex)
    for s in range(0, len(tt), 4096):
        out += np.exp(-2j*np.pi*freqs[:, None]*tt[None, s:s+4096])@yy[s:s+4096]
    return dt*out


def s21_host(rec, f, T=None):
    v1 = dft(rec['u1_t'], rec['u1'], f, T); i1 = dft(rec['i1_t'], rec['i1'], f, T)
    v2 = dft(rec['u2_t'], rec['u2'], f, T); i2 = dft(rec['i2_t'], rec['i2'], f, T)
    return (v2-Z0*i2)/(v1+Z0*i1)


def fft_spectra(t, y, nfft):
    # openEMS prints times with 12 significant digits: late samples deviate from t0 + n dt by up to ~1e-6 dt.
    # The grid spacing is the end-to-end mean: the median of printed differences is quantised and drifts over 2.4e5 samples.
    t = np.asarray(t, float); dt = float((t[-1]-t[0])/(len(t)-1))
    dev = float(np.max(abs(t-(t[0]+np.arange(len(t))*dt)))/dt)
    if dev > 1e-3: raise RuntimeError('nonuniform sample times: max deviation %g dt' % dev)
    f = np.fft.rfftfreq(nfft, dt)
    return f, dt*np.exp(-2j*np.pi*f*t[0])*np.fft.rfft(np.asarray(y, float), n=nfft)


def passivity(rec):
    """|S11|^2+|S21|^2 on every bin of a 2x zero-padded FFT grid where the excitation spectrum is within 20 dB of its peak."""
    n = max(len(rec['u1']), len(rec['i1']), len(rec['u2']), len(rec['i2'])); nfft = 1 << int(math.ceil(math.log2(2*n)))
    f, V1 = fft_spectra(rec['u1_t'], rec['u1'], nfft); fi, I1 = fft_spectra(rec['i1_t'], rec['i1'], nfft)
    _, V2 = fft_spectra(rec['u2_t'], rec['u2'], nfft); _, I2 = fft_spectra(rec['i2_t'], rec['i2'], nfft)
    if not np.allclose(f, fi): raise RuntimeError('voltage and current sample intervals differ')
    band = (f > 1e9) & (f < 15e9)
    E = dft(rec['et_t'], rec['et'], f[band]); Pe = abs(E)**2
    excited = np.zeros(len(f), bool); excited[np.flatnonzero(band)[Pe >= .01*Pe.max()]] = True
    a1 = (V1+Z0*I1)/2; b1 = (V1-Z0*I1)/2; b2 = (V2-Z0*I2)/2
    tot = (abs(b1)**2+abs(b2)**2)/abs(a1)**2
    k = np.flatnonzero(excited); j = k[np.argmax(tot[k])]
    Pinc = abs(a1)**2; exc_inc = Pinc >= .01*Pinc[band].max()
    return dict(definition='(|b1|^2+|b2|^2)/|a1|^2 = |S11|^2+|S21|^2, port 1 excited, Z_ref 50 ohm, host FFT of the full record (2x zero padded)',
                bin_spacing_hz=float(f[1]-f[0]), excited_bins=int(excited.sum()), excited_band_hz=[float(f[k[0]]), float(f[k[-1]])],
                excited_rule='excitation signal (openEMS et file) power spectrum >= 1% (-20 dB) of its peak',
                max_sum=float(tot[j]), at_hz=float(f[j]), bar=1.001,
                bins_above_bar=int(np.sum(tot[k] > 1.001)), incident_rule_bins=int(np.sum(exc_inc & band)),
                max_sum_incident_rule=float(tot[exc_inc & band].max()))


def pulse_peak(rec):
    et = np.asarray(rec['et']); t = np.asarray(rec['et_t'])
    return dict(t_peak_s=float(t[np.argmax(abs(et))]), definition='time of max |excitation signal| (openEMS et file); equals the Gaussian envelope centre',
                excitation_length_s=float(t[-1]), envelope_centre_s=float(t[-1]/2))


def load_record(simdir):
    simdir = Path(simdir); rec = {}; headers = {}
    for k, name in [('u1', 'port_ut_1'), ('i1', 'port_it_1'), ('u2', 'port_ut_2'), ('i2', 'port_it_2')]:
        h, d = read_table(simdir/name); headers[name] = h; rec[k+'_t'] = d[:, 0]; rec[k] = d[:, 1]
    d = np.loadtxt(simdir/'et', comments='%'); rec['et_t'] = d[:, 0]; rec['et'] = d[:, 1]
    for pr in sc.PROBES:
        h, d = read_table(simdir/pr['name']); headers[pr['name']] = h
        col = 1+'xyz'.index(pr['component']) if d.shape[1] >= 4 else 1
        rec[pr['name']+'_t'] = d[:, 0]; rec[pr['name']] = d[:, col]; rec[pr['name']+'_all'] = d[:, 1:]
    for k, v in rec.items():
        if not np.all(np.isfinite(v)): raise RuntimeError('nonfinite record '+k)
    return rec, headers


def probe_matrix(rec):
    # H probes sit half a step later than E probes; the pencil uses the sample index on one dt (as rfx's raw columns).
    t = rec[sc.PROBES[0]['name']+'_t']
    n = min(len(rec[pr['name']]) for pr in sc.PROBES)
    Y = np.stack([rec[pr['name']][:n] for pr in sc.PROBES], axis=1)
    return Y, float(np.median(np.diff(t)))


def end_energy(rec):
    out = {}
    for p in ('1', '2'):
        u = rec['u'+p]; tu = rec['u'+p+'_t']; i = np.interp(tu, rec['i'+p+'_t'], rec['i'+p])
        e = u*u/Z0+Z0*i*i; late = tu >= tu[-1]-2e-9
        out['port'+p] = float(10*np.log10(max(e[late].max()/e.max(), 1e-300)))
    return out


class Gate:
    def __init__(self, maker): self.maker = maker
    def solver(self, log, wall): return self.maker._solver_run_summary(log, wall)


def run_cavity(maker, out, label, s, u, threads):
    """Smoke (200 steps), then the fixed-NrTS long record; raw records stay in the openEMS run folder."""
    dest = Path(out)/label
    fd, ports, lines, _ = sc.build(s, u, 200)
    log = capture(fd, dest/'smoke', threads)
    maker._gate._scan_stdout_for_bad_patterns(log, label+'_smoke')
    dt = maker._solver_run_summary(log, 0.)['dt_s']
    nrts = int(math.ceil(17*sc.tau_bound(s, u)/dt))+1
    fd, ports, lines, _ = sc.build(s, u, nrts)
    t0 = time.monotonic(); log = capture(fd, dest/'long', threads); wall = time.monotonic()-t0
    maker._gate._scan_stdout_for_bad_patterns(log, label)
    rec, headers = load_record(dest/'long')
    np.savez(dest/'long'/'raw_record.npz', **rec)
    meta = dict(label=label, s=s, u=u, nrts=nrts, nrts_rule='ceil(17 * 2 eps0 eps_max / kappa / dt_solver) + 1; EndCriteria 1e-30',
                tau_bound_s=sc.tau_bound(s, u), solver_dt_s=dt, wall_s=wall, solver=maker._solver_run_summary(log, wall),
                truncated_by_step_cap=bool(maker._gate._log_indicates_truncation(log)), file_headers=headers,
                record_end_s=float(min(rec['u1_t'][-1], rec['i1_t'][-1], rec['u2_t'][-1], rec['i2_t'][-1])),
                port_sample_dt_s=float(np.median(np.diff(rec['u1_t']))), probe_sample_dt_s=float(np.median(np.diff(rec[sc.PROBES[0]['name']+'_t']))),
                excitation_sample_dt_s=float(np.median(np.diff(rec['et_t']))), samples=dict(port_u=len(rec['u1']), probe=len(rec[sc.PROBES[0]['name']])),
                end_port_energy_db=end_energy(rec), pulse_peak=pulse_peak(rec), raw_record=str(dest/'long'/'raw_record.npz'),
                raw_files=sorted(p.name for p in (dest/'long').iterdir()), rss=rss())
    return rec, ports, meta, dest


def native_s21(ports, simdir, f):
    p1, p2 = ports
    p1.CalcPort(str(simdir), f); p2.CalcPort(str(simdir), f)
    return np.asarray(p2.uf_ref/p1.uf_inc), np.asarray(p1.uf_ref/p1.uf_inc)


def g4(rec, ports, simdir, f):
    native, s11n = native_s21(ports, simdir, f); host = s21_host(rec, f)
    rel = abs(host-native)/abs(native)
    return dict(definition='S21 = (V2 - 50 I2)/(V1 + 50 I1): host float64 DFT of the full port records on their own sample times vs openEMS CalcPort uf_ref(2)/uf_inc(1)',
                bins=len(f), band_hz=[float(f[0]), float(f[-1])], max_relative_difference=float(rel.max()),
                at_hz=float(f[np.argmax(rel)]), bar=1e-6, min_abs_S21=float(abs(native).min())), host, native


def analyse(rec, meta, ident_fn, mid=None, fallback=False):
    """Poles, residues, J_T. mid=None means this IS the mid design (defines f_c, alpha_q, tau_q, HWHM_q)."""
    Y, dtp = probe_matrix(rec)
    p, info, md = cm.poles(ident_fn, Y, dtp, fallback=fallback)
    row = dict(label=meta['label'], s=meta['s'], u=meta['u'], identification=info, record_end_s=meta['record_end_s'])
    if p is None:
        row['failure'] = 'required passive pair unavailable (exactly two passive poles within +-50 MHz of 9.4 GHz)'
        return row
    row.update(md); row['record_over_max_tau'] = meta['record_end_s']/md['max_tau_s']
    q = dict(fc_hz=md['centre_hz'], alpha_q_per_s=md['alpha_mean_per_s'], tau_q_s=md['tau_s'], HWHM_q_hz=md['HWHM_hz']) if mid is None else mid
    fit_info, arrays = cm.fit(lambda f: s21_host(rec, f), p, q['fc_hz'], q['HWHM_q_hz'])
    for item, r in zip(info['poles_within_50MHz'], fit_info['residues']): item['S21_residue'] = r
    row.update(fit_info); row['q'] = q
    row['centre_minus_fc_linewidths'] = (md['centre_hz']-q['fc_hz'])/(2*q['HWHM_q_hz'])
    tp = meta['pulse_peak']['t_peak_s']; b = cm.bins(q['fc_hz'], q['HWHM_q_hz']); jt = []
    for k in cm.KS:
        T = tp+k*q['tau_q_s']
        if T > meta['record_end_s']: raise RuntimeError('T beyond record')
        z = s21_host(rec, b, T); J, P = cm.objective(z)
        jt.append(dict(k=k, T_from_pulse_peak_s=k*q['tau_q_s'], T_absolute_s=T, J=J, S21=z, power_c=P[0], power_plus=P[1], power_minus=P[2]))
    row['J_T'] = jt; row['bins_hz'] = b
    zl = s21_host(rec, b); row['long_record_S21_bins'] = zl; row['long_record_J'] = cm.objective(zl)[0]
    fl = q['fc_hz']+np.linspace(-10, 10, 2001)*q['HWHM_q_hz']; row['_long_curve'] = (fl, s21_host(rec, fl))
    row['_fit_arrays'] = arrays
    
    return row


def save_row(dest, row):
    fl, zl = row.pop('_long_curve'); arrays = row.pop('_fit_arrays', None)
    np.savez(Path(dest)/'long_curve.npz', frequency_hz=fl, S21=zl)
    if arrays is not None: np.savez(Path(dest)/'fit.npz', **arrays)
    cm.write(Path(dest)/'point.json', row)


def tutorial(maker, out, threads):
    """Simulation input or post-processing routine."""
    image = maker._tutorial_source_in_image(); refusal = maker._tutorial_source_refusal(image)
    if refusal: raise RuntimeError(refusal)
    if not maker._copy_proof_a()['matches']: raise RuntimeError('tutorial builder source differs')
    record, meta = maker._run_stage_a(sim_root=str(out/'tutorial'), threads=threads, sf=maker._gate.load_spectral_features())
    res = record['resonance']; check = maker.stage_a_gate_verdict(res['refined_f_ghz']*1e9, res['depth_db'])
    s11max = float(np.max(np.asarray(record['s11_mag']))); k = int(np.argmax(np.asarray(record['s11_mag'])))
    f = np.asarray(record.get('freqs_ghz', []), float)*1e9
    g1 = dict(documented=maker.STAGE_A_DOCUMENTED.get('f_dip_hz'), reproduced_hz=res['refined_f_ghz']*1e9, depth_db=res['depth_db'], agreement=check,
              frequency_bar='within 1 % of documented 2.430 GHz', tutorial_passivity_max_abs_S11=s11max,
              tutorial_passivity_at_hz=float(f[k]) if len(f) == len(record['s11_mag']) else None, tutorial_passivity_guard_bar=1.001,
              tutorial_passivity_guard_fired=bool(s11max > 1.001), openems=meta.get('openems'), log=str(out/'tutorial'))
    cm.write(out/'tutorial.json', dict(documented=maker.STAGE_A_DOCUMENTED, reproduction=record, meta=meta, agreement=check))
    return g1, meta.get('openems')


def load_maker():
    import xo_openems as xo
    maker = xo.load_maker(); maker._gate._run_openems_capturing_stdout = xo.capture
    return maker


def versions():
    import openEMS, CSXCAD
    return dict(openEMS=getattr(openEMS, '__version__', None), CSXCAD=getattr(CSXCAD, '__version__', None),
                build_commit=os.environ.get('RFX_OPENEMS_COMMIT'), numpy=np.__version__, python=sys.version)


def preflight(a):
    t0 = time.monotonic(); v = versions(); print('VERSIONS', json.dumps(v), flush=True)
    rd = cm.load_ringdown(a.product); print('RINGDOWN', rd.__file__, 'jax stub', getattr(sys.modules.get('jax'), '__r29_stub__', False), flush=True)
    # Selection check on a synthetic two-pole, three-channel record at a 10 ps sample interval (known poles).
    ts = time.monotonic(); dts = 1e-11; tt = np.arange(250000)*dts
    ptrue = np.array([-8.86e6+2j*np.pi*9.405e9, -8.87e6+2j*np.pi*9.418e9])
    Ys = np.stack([np.real(x*np.exp(ptrue[0]*tt)+y*np.exp(ptrue[1]*tt)) for x, y in [(1, .7), (.3, 1), (1j, .5)]], 1)
    ps, _, mds = cm.poles(rd.identify, Ys, dts)
    synth = dict(true_poles=ptrue, identified=ps, max_abs_error_per_s=None if ps is None else float(np.max(abs(ps-ptrue))),
                 delta_over_alpha_true=float((ptrue[1].imag-ptrue[0].imag)/2/np.mean(-ptrue.real)), delta_over_alpha=None if mds is None else mds['delta_over_alpha'],
                 wall_s=time.monotonic()-ts)
    print('SYNTHETIC_IDENTIFY', json.dumps(cm.clean(synth)), flush=True)
    fd, ports, lines, bl = sc.build(cm.S_LINE, cm.U_MID, 200)
    scene = sc.realized(lines, cm.S_LINE, cm.U_MID); cm.write(a.out/'scene_preflight.json', scene)
    print('REALIZED', json.dumps(dict(cells=scene['mesh_cells'], insert=scene['insert'], ports=scene['ports'], probes=scene['probes'])), flush=True)
    log = capture(fd, a.out/'preflight_run', a.threads, debug_material=True)
    files = sorted((p.name, p.stat().st_size) for p in (a.out/'preflight_run').iterdir())
    print('FILES', files, flush=True)
    rec, headers = load_record(a.out/'preflight_run')
    print('HEADERS', json.dumps(headers), flush=True)
    try:
        import vtk; print('VTK_PYTHON', vtk.vtkVersion.GetVTKVersion(), flush=True)
    except Exception as exc:
        print('VTK_PYTHON unavailable', type(exc).__name__, flush=True)
    cm.write(a.out/'preflight.json', dict(versions=v, ringdown=rd.__file__, synthetic_identify=synth, files=files, headers=headers, wall_s=time.monotonic()-t0,
                                          solver=load_maker()._solver_run_summary(log, time.monotonic()-t0), rss=rss()))


def gates(a):
    maker = load_maker(); rd = cm.load_ringdown(a.product); gj = dict(versions=versions())
    def dump(): cm.write(a.out/'gates.json', gj)
    g1, ver = tutorial(maker, a.out, a.threads); gj['G1'] = g1; dump()
    if not g1['agreement']['passed']:
        gj['stopped_at'] = 'G1 frequency'; dump(); return 3
    if g1['tutorial_passivity_guard_fired']:
        gj['G1']['note'] = 'tutorial-scene passivity guard fired; tutorial frequency gate passed, so G2 runs'
    # G2 homogeneous box
    rec, ports, meta, dest = run_cavity(maker, a.out, 'g2_homogeneous', 2.2, 0.0, a.threads)
    cm.write(dest/'meta.json', meta)
    Y, dtp = probe_matrix(rec); p, info, md = cm.poles(rd.identify, Y, dtp)
    near = [x for x in info['poles_within_50MHz']]
    cf = sc.C0/(2*math.sqrt(2.2))*math.sqrt(5)/0.024
    centre = float(np.mean([x['frequency_hz'] for x in near])) if near else None
    gj['G2'] = dict(closed_form_hz=cf, formula='c/(2 sqrt(2.2)) sqrt(5)/0.024 m (TM120/TM210)', poles_within_50MHz=near, n_poles=len(near),
                    pair_centre_hz=centre, relative_difference=None if centre is None else abs(centre/cf-1), bar=0.003,
                    record_end_s=meta['record_end_s'], max_tau_s=None if md is None else md['max_tau_s'],
                    record_over_max_tau=None if md is None else meta['record_end_s']/md['max_tau_s'],
                    end_port_energy_db=meta['end_port_energy_db'], wall_s=meta['wall_s'], solver=meta['solver'], rss=meta['rss'])
    cm.write(dest/'identification.json', info); dump()
    if centre is None or abs(centre/cf-1) > 0.003:
        gj['stopped_at'] = 'G2'; dump(); return 3
    gj['G3_g2'] = passivity(rec); dump()
    fw = np.linspace(9.35e9, 9.48e9, 1301)
    g4r, host, native = g4(rec, ports, dest/'long', fw); gj['G4_g2'] = g4r; dump()
    np.savez(dest/'g4.npz', f=fw, host=host, native=native)
    if gj['G3_g2']['max_sum'] > 1.001: gj['stopped_at'] = 'G3 (G2 run)'; dump(); return 3
    if g4r['max_relative_difference'] > 1e-6: gj['stopped_at'] = 'G4 (G2 run)'; dump(); return 3
    # mid design
    rec, ports, meta, dest = run_cavity(maker, a.out, 'u0.016', cm.S_LINE, cm.U_MID, a.threads)
    cm.write(dest/'meta.json', meta)
    row = analyse(rec, meta, rd.identify)
    if 'failure' in row:
        cm.write(dest/'point.json', row); gj['stopped_at'] = 'mid design identification: '+row['failure']; dump(); return 3
    mid = row['q']; cm.write(a.out/'mid.json', dict(**mid, s=cm.S_LINE, u=cm.U_MID, t_peak_s=meta['pulse_peak']['t_peak_s']))
    gj['G3_mid'] = passivity(rec)
    g4r, host, native = g4(rec, ports, dest/'long', np.concatenate([fw, row['bins_hz']])); gj['G4_mid'] = g4r
    np.savez(dest/'g4.npz', f=np.concatenate([fw, row['bins_hz']]), host=host, native=native)
    for jt in row['J_T']:
        z = s21_host(rec, row['bins_hz'], jt['T_absolute_s']); assert np.array_equal(z, jt['S21'])
    gj['G5_mid'] = dict(row['conditions'], record_over_max_tau=row['record_over_max_tau'], end_port_energy_db=meta['end_port_energy_db'])
    gj['mid'] = dict(mid, pulse_peak=meta['pulse_peak'], delta_over_alpha=row['delta_over_alpha'], wall_s=meta['wall_s'], rss=meta['rss'])
    row['G3'] = gj['G3_mid']; save_row(dest, row); dump()
    c = row['conditions']
    if gj['G3_mid']['max_sum'] > 1.001: gj['stopped_at'] = 'G3 (mid)'; dump(); return 3
    if g4r['max_relative_difference'] > 1e-6: gj['stopped_at'] = 'G4 (mid)'; dump(); return 3
    if not (c['residue_phase_in_150_180'] and c['alpha_difference_le_0p1'] and c['residue_ratio_in_0p8_1p25'] and c['reconstruction_le_0p05']):
        gj['stopped_at'] = 'G5'; dump(); return 3
    if row['record_over_max_tau'] < 16 or max(meta['end_port_energy_db'].values()) > -80:
        gj['stopped_at'] = 'mid record below 16 tau or port energy above -80 dB'; dump(); return 3
    gj['stopped_at'] = None; dump(); return 0


def scan_one(a, u, maker, rd, mid, stored=None):
    if stored is None:
        rec, ports, meta, dest = run_cavity(maker, a.out, 'u%.3f' % u, cm.S_LINE, u, a.threads)
        cm.write(dest/'meta.json', meta)
    else:  # re-analysis of a stored openEMS record (no new solve)
        src = Path(stored); rec = dict(np.load(src/'long'/'raw_record.npz')); meta = json.loads((src/'meta.json').read_text())
        dest = Path(a.out)/src.name; dest.mkdir(parents=True, exist_ok=True); meta['reanalysed_from'] = str(src); cm.write(dest/'meta.json', meta)
    row = analyse(rec, meta, rd.identify, mid, fallback=True)
    row['G3'] = passivity(rec); row['end_port_energy_db'] = meta['end_port_energy_db']; row['wall_s'] = meta['wall_s']; row['pulse_peak'] = meta['pulse_peak']
    if 'failure' in row: cm.write(dest/'point.json', row); return row
    save_row(dest, row)
    print('R29_POINT', json.dumps(cm.clean(dict(u=u, delta_over_alpha=row['delta_over_alpha'], centre_hz=row['centre_hz'], J=[x['J'] for x in row['J_T']],
                                                 over_tau=row['record_over_max_tau'], G3=row['G3']['max_sum'], wall=meta['wall_s']))), flush=True)
    return row


def scan(a):
    maker = load_maker(); rd = cm.load_ringdown(a.product)
    mid = json.loads(Path(a.mid).read_text())
    us = [float(x) for x in a.u.split(',')] if a.u else []
    stored = sorted(p for p in Path(a.reanalyse).glob('u0.0*') if (p/'long'/'raw_record.npz').exists()) if a.reanalyse else []
    tasks = [(a, float(p.name[1:]), mid, str(p)) for p in stored]+[(a, u, mid, None) for u in us]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max(1, a.parallel)) as ex:
        futs = [ex.submit(_scan_worker, t) for t in tasks]
        rows = []
        for t, fu in zip(tasks, futs):
            try: rows.append(fu.result())
            except Exception as exc: rows.append(dict(u=t[1], failure='exception: %r' % exc)); print('R29_POINT_FAILED', t[1], repr(exc), flush=True)
    us = [t[1] for t in tasks]
    fails = [r['u'] for r in rows if 'failure' in r]
    cm.write(a.out/('scan_summary_%s.json' % a.tag), dict(u=us, failures=fails, rss=rss()))
    return 3 if fails else 0


def _scan_worker(args):
    a, u, mid, stored = args
    return scan_one(a, u, load_maker(), cm.load_ringdown(a.product), mid, stored)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['preflight', 'gates', 'scan'], required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--threads', type=int, default=16)
    p.add_argument('--product', required=True); p.add_argument('--mid'); p.add_argument('--u'); p.add_argument('--parallel', type=int, default=1)
    p.add_argument('--tag', default='scan'); p.add_argument('--reanalyse')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if not os.environ.get('RFX_OPENEMS_COMMIT'): raise RuntimeError('source-built image has no openEMS commit stamp')
    rc = dict(preflight=lambda: preflight(a) or 0, gates=lambda: gates(a), scan=lambda: scan(a))[a.mode]()
    sys.exit(rc)


if __name__ == '__main__':
    main()
