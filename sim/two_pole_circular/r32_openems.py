"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent/'round29_results'))
import r32_common as cm
import r32_openems_scene as sc
import r29_openems as ro


def load_record(simdir):
    simdir = Path(simdir); rec = {}; headers = {}
    for k, name in [('u1', 'port_ut_1'), ('i1', 'port_it_1'), ('u2', 'port_ut_2'), ('i2', 'port_it_2')]:
        h, d = ro.read_table(simdir/name); headers[name] = h; rec[k+'_t'] = d[:, 0]; rec[k] = d[:, 1]
    d = np.loadtxt(simdir/'et', comments='%'); rec['et_t'] = d[:, 0]; rec['et'] = d[:, 1]
    for pr in cm.PROBES:
        h, d = ro.read_table(simdir/pr['name']); headers[pr['name']] = h; col = 1+'xyz'.index(pr['component']) if d.shape[1] >= 4 else 1
        rec[pr['name']+'_t'] = d[:, 0]; rec[pr['name']] = d[:, col]; rec[pr['name']+'_all'] = d[:, 1:]
    for k, v in rec.items():
        if not np.all(np.isfinite(v)): raise RuntimeError('nonfinite record '+k)
    return rec, headers


def probe_matrix(rec):
    t = rec[cm.PROBES[0]['name']+'_t']; n = min(len(rec[pr['name']]) for pr in cm.PROBES)
    return np.stack([rec[pr['name']][:n] for pr in cm.PROBES], axis=1), float(np.median(np.diff(t)))


def run_cavity(maker, out, label, u, s, threads):
    dest = Path(out)/label
    fd, ports, lines, _ = sc.build(u, s, 200); log = ro.capture(fd, dest/'smoke', threads)
    maker._gate._scan_stdout_for_bad_patterns(log, label+'_smoke'); dt = maker._solver_run_summary(log, 0.)['dt_s']
    nrts = int(math.ceil(17*cm.tau_bound(s, u)/dt))+1
    fd, ports, lines, _ = sc.build(u, s, nrts)
    t0 = time.monotonic(); log = ro.capture(fd, dest/'long', threads); wall = time.monotonic()-t0
    maker._gate._scan_stdout_for_bad_patterns(log, label)
    rec, headers = load_record(dest/'long'); np.savez(dest/'long'/'raw_record.npz', **rec)
    meta = dict(label=label, s=s, u=u, nrts=nrts, nrts_rule='ceil(17 * 2 eps0 max(2.2, s+|u|) / kappa / dt_solver) + 1; EndCriteria 1e-30', tau_bound_s=cm.tau_bound(s, u),
                solver_dt_s=dt, wall_s=wall, threads=threads, solver=maker._solver_run_summary(log, wall), truncated_by_step_cap=bool(maker._gate._log_indicates_truncation(log)),
                file_headers=headers, record_end_s=float(min(rec['u1_t'][-1], rec['i1_t'][-1], rec['u2_t'][-1], rec['i2_t'][-1])),
                port_sample_dt_s=float(np.median(np.diff(rec['u1_t']))), probe_sample_dt_s=float(np.median(np.diff(rec[cm.PROBES[0]['name']+'_t']))),
                end_port_energy_db=ro.end_energy(rec), pulse_peak=ro.pulse_peak(rec), raw_record=str(dest/'long'/'raw_record.npz'),
                scene=sc.realized(lines, s, u), rss=ro.rss())
    cm.write(dest/'meta.json', meta)
    return rec, ports, meta, dest


def _solve(args):
    out, label, u, s, threads = args
    return label, str(run_cavity(ro.load_maker(), out, label, u, s, threads)[3])


def solve_many(a, jobs, parallel, threads):
    with ProcessPoolExecutor(max(1, parallel)) as ex:
        futs = [ex.submit(_solve, (a.out, lab, u, s, threads)) for lab, u, s in jobs]; res = {}
        for (lab, *_), fu in zip(jobs, futs):
            try: res[lab] = fu.result()[1]
            except Exception as exc: res[lab] = None; print('R32_SOLVE_FAILED', lab, repr(exc), flush=True)
    return res


def reload(dest):
    dest = Path(dest); return dict(np.load(dest/'long'/'raw_record.npz')), json.loads((dest/'meta.json').read_text())


def identify_only(rec, meta, ident, f_ref, rule=None):
    Y, dtp = probe_matrix(rec); p, info, md = cm.poles(ident, Y, dtp, f_ref, fallback=True, rule=rule)
    row = dict(label=meta['label'], s=meta['s'], u=meta['u'], identification=info, record_end_s=meta['record_end_s'], end_port_energy_db=meta['end_port_energy_db'],
               wall_s=meta['wall_s'])
    if p is None: row['failure'] = 'required passive pair unavailable within +-3 %% of %.6e Hz' % f_ref; return row
    row.update(md); row['poles'] = p; row['record_over_max_tau'] = meta['record_end_s']/md['max_tau_s']; return row


def analyse(rec, meta, ident, f_ref, mid=None, rule=None):
    row = identify_only(rec, meta, ident, f_ref, rule=rule)
    if 'failure' in row: return row
    p = row['poles']; q = dict(fc_hz=row['centre_hz'], alpha_q_per_s=row['alpha_mean_per_s'], tau_q_s=row['tau_s'], HWHM_q_hz=row['HWHM_hz']) if mid is None else mid
    fit_info, arrays = cm.fit(lambda f: ro.s21_host(rec, f), p, q['fc_hz'], q['HWHM_q_hz'])
    for item, r in zip(row['identification']['poles_within_band'], fit_info['residues']): item['S21_residue'] = r
    row.update(fit_info); row['q'] = q; row['centre_minus_fc_linewidths'] = (row['centre_hz']-q['fc_hz'])/(2*q['HWHM_q_hz'])
    tp = meta['pulse_peak']['t_peak_s']; b = cm.bins(q['fc_hz'], q['HWHM_q_hz']); jt = []
    for k in cm.KS:
        T = tp+k*q['tau_q_s']
        if T > meta['record_end_s']: raise RuntimeError('T beyond record')
        z = ro.s21_host(rec, b, T); J, P = cm.objective(z)
        jt.append(dict(k=k, T_from_pulse_peak_s=k*q['tau_q_s'], T_absolute_s=T, J=J, S21=z, power_c=P[0], power_plus=P[1], power_minus=P[2]))
    row['J_T'] = jt; row['bins_hz'] = b; zl = ro.s21_host(rec, b); row['long_record_S21_bins'] = zl; row['long_record_J'] = cm.objective(zl)[0]
    fl = q['fc_hz']+np.linspace(-10, 10, 2001)*q['HWHM_q_hz']; row['_long_curve'] = (fl, ro.s21_host(rec, fl)); row['_fit_arrays'] = arrays
    return row


def save_row(dest, row):
    fl, zl = row.pop('_long_curve'); arrays = row.pop('_fit_arrays', None)
    np.savez(Path(dest)/'long_curve.npz', frequency_hz=fl, S21=zl)
    if arrays is not None: np.savez(Path(dest)/'fit.npz', **arrays)
    cm.write(Path(dest)/'point.json', row)


def mode_preflight(a):
    t0 = time.monotonic(); v = ro.versions(); print('VERSIONS', json.dumps(v), flush=True)
    rd = cm.load_ringdown(a.product); print('RINGDOWN', rd.__file__, 'jax stub', getattr(sys.modules.get('jax'), '__r29_stub__', False), flush=True)
    fd, ports, lines, bl = sc.build(cm.U_QC, cm.EPS_FILL, 200); scene = sc.realized(lines, cm.EPS_FILL, cm.U_QC)
    print('REALIZED', json.dumps(cm.clean({k: scene[k] for k in ['mesh_cells', 'n_metal_boxes', 'metal_cells_per_layer', 'disk_cells', 'metal_cells_equal_not_rfx_disk', 'area_equivalent_radius_mm']})), flush=True)
    if not scene['metal_cells_equal_not_rfx_disk']: raise RuntimeError('openEMS metal cells differ from NOT rfx disk')
    log = ro.capture(fd, a.out/'preflight_run', a.threads, debug_material=True, debug_pec=True)
    files = sorted((p.name, p.stat().st_size) for p in (a.out/'preflight_run').iterdir()); print('FILES', files, flush=True)
    rec, headers = load_record(a.out/'preflight_run'); scene['files'] = files; scene['headers'] = headers
    cm.write(a.out/'scene_preflight.json', scene)
    cm.write(a.out/'preflight.json', dict(versions=v, ringdown=rd.__file__, wall_s=time.monotonic()-t0, rss=ro.rss())); return 0


def mode_qual(a):
    pf = Path(a.out).parents[1]/'preflight_openems'/'exit_code.txt'
    if not pf.exists() or pf.read_text().strip() != '0':
        print('R32_QUAL_REFUSED preflight_openems exit code missing or nonzero:', pf.read_text().strip() if pf.exists() else None, flush=True); return 4
    maker = ro.load_maker(); rd = cm.load_ringdown(a.product); gj = dict(versions=ro.versions(), solver='openEMS')
    def dump(): cm.write(a.out/'qual.json', gj)
    rec, ports, meta, dest = run_cavity(maker, a.out, 'qg2_u0', cm.U_QG2, cm.EPS_FILL, a.threads)
    if not meta['scene']['metal_cells_equal_not_rfx_disk']: gj['stopped_at'] = 'wall mask'; dump(); return 3
    Y, dtp = probe_matrix(rec); g = cm.qg2(rd.identify, Y, dtp)
    g.update(record_end_s=meta['record_end_s'], record_over_max_tau=None if not g.get('max_tau_s') else meta['record_end_s']/g['max_tau_s'], end_port_energy_db=meta['end_port_energy_db'],
             wall_s=meta['wall_s'], G3=ro.passivity(rec), passes_bar=bool(g.get('split_over_alpha') is not None and g['split_over_alpha'] < 0.05))
    gj['QG2'] = g; dump(); print('R32_QG2', json.dumps(cm.clean({k: g.get(k) for k in ['centre_hz', 'split_over_alpha', 'n_poles', 'record_over_max_tau', 'wall_s']})), flush=True)
    if not g['passes_bar']: gj['stopped_at'] = 'QG2'; dump(); return 3
    f_ref = g['centre_hz']; gj['f_ref_hz'] = f_ref
    rec, ports, meta, dest = run_cavity(maker, a.out, 'qc_u0.02', cm.U_QC, cm.EPS_FILL, a.threads)
    row = identify_only(rec, meta, rd.identify, f_ref)
    qc = dict(n_poles_in_band=row['identification']['n_poles_in_band'], every_pole_within_band=row['identification']['every_pole_within_band'], G3=ro.passivity(rec))
    if 'failure' not in row:
        fi, arr = cm.fit(lambda f: ro.s21_host(rec, f), row['poles'], row['centre_hz'], row['HWHM_hz']); np.savez(dest/'qc_fit.npz', **arr)
        rr = [abs(x) for x in fi['residues']]; c = fi['conditions']
        qc.update(centre_hz=row['centre_hz'], delta_over_alpha=row['delta_over_alpha'], residues=fi['residues'], residue_magnitude_min_over_max=float(min(rr)/max(rr)), conditions=c,
                  record_over_max_tau=row['record_over_max_tau'], end_port_energy_db=row['end_port_energy_db'])
        qc['passes'] = bool(qc['n_poles_in_band'] == 2 and min(rr)/max(rr) >= .5 and c['residue_phase_in_150_180'] and c['alpha_difference_le_0p1'] and c['residue_ratio_in_0p8_1p25'] and c['reconstruction_le_0p05'])
    else: qc['passes'] = False; qc['failure'] = row['failure']
    gj['QC'] = qc; dump(); print('R32_QC', json.dumps(cm.clean({k: qc.get(k) for k in ['n_poles_in_band', 'delta_over_alpha', 'residue_magnitude_min_over_max', 'passes']})), flush=True)
    if not qc['passes']: gj['stopped_at'] = 'QC'; dump(); return 3
    jobs = [('ql_u%g' % u, u, cm.EPS_FILL) for u in cm.U_QL]; res = solve_many(a, jobs, 2, a.threads); rows = []
    for lab, *_ in jobs:
        if res[lab] is None: gj['stopped_at'] = 'QL solve '+lab; dump(); return 3
        rec, meta = reload(res[lab]); r_ = identify_only(rec, meta, rd.identify, f_ref); cm.write(Path(res[lab])/'point.json', r_); rows.append(r_)
    nb = [r_['identification']['n_poles_in_band'] for r_ in rows]
    if any('failure' in r_ for r_ in rows) or any(n != 2 for n in nb):
        gj['QL'] = dict(n_poles_in_band=nb, runs=rows, passes=False); gj['stopped_at'] = 'QL (pole count or identification)'; dump(); return 3
    line = cm.ql_line(rows[0], rows[1]); line['runs'] = [{k: r_.get(k) for k in ['label', 'u', 's', 'centre_hz', 'delta_over_alpha', 'alpha_mean_per_s', 'HWHM_hz', 'record_over_max_tau', 'end_port_energy_db', 'wall_s']}
                                                         | dict(every_pole_within_band=r_['identification']['every_pole_within_band']) for r_ in rows]
    line['n_poles_in_band'] = nb; line['passes'] = line['inside_0_0p1']; gj['QL'] = line; gj['line'] = dict(line, f_ref_hz=f_ref)
    gj['stopped_at'] = None if line['passes'] else 'QL (line outside [0, 0.1])'; dump(); return 0 if line['passes'] else 3


def qg2_from_reident(path):
    """: openEMS QG2 judged on the decision-record-4 re-identification (window W2) stored in reident.json.
    Pair = two largest-amplitude long-lived passive poles; extra = any other in-band pole with amplitude >= 1e-3 of the stronger."""
    import hashlib
    raw = Path(path).read_bytes(); w = json.loads(raw)['openems']['windows']['W2']; rows = w['in_band']
    cand = sorted([r for r in rows if 0 < r['alpha'] <= cm.LONG_LIVED_ALPHA], key=lambda r: -r['amp'])
    g = dict(source=str(path), source_sha256=hashlib.sha256(raw).hexdigest(), window='W2', window_s=w['window_s'], rank=w['rank'],
             band_in_source='+-3 % of 10.4 GHz (r32_reident.py)', pair_rule=cm.PAIR_RULE, bar_split_over_alpha=0.05)
    if len(cand) < 2:
        g.update(pair_exists=False, passes_bar=False); return g
    pair = sorted(cand[:2], key=lambda r: r['f_hz']); strong = max(r['amp'] for r in pair); others = [r for r in rows if r not in pair]
    abar = float(np.mean([r['alpha'] for r in pair])); split = float((pair[1]['f_hz']-pair[0]['f_hz'])*np.pi/abar)
    ll = [r['amp']/strong for r in others if r['long_lived'] and r['alpha'] > 0]; fast = [r['amp']/strong for r in others if not (r['long_lived'] and r['alpha'] > 0)]
    n_extra = sum(r['amp'] >= cm.FLOOR_REL*strong for r in others)
    g.update(pair_exists=True, pair=[dict(frequency_hz=r['f_hz'], alpha_per_s=r['alpha'], amplitude_rel_to_stronger=r['amp']/strong) for r in pair],
             f_ref_hz=float(np.mean([r['f_hz'] for r in pair])), alpha_mean_per_s=abar, split_over_alpha=split, n_other_poles_in_band=len(others),
             split_definition='pi*(f2-f1)/alpha_mean = delta/alpha_mean, as r32_common.qg2', split_2pi_df_over_alpha_reported_only=2*split,
             max_other_long_lived_rel=max(ll, default=None), max_other_fast_rel=max(fast, default=None), n_extra_poles=int(n_extra),
             passes_bar=bool(split < 0.05 and n_extra == 0))
    return g


def mode_qual_from_qc(a):
    """: QG2 not re-run (read from reident.json W2); QC and QL as mode_qual with "n_poles_in_band == 2" replaced by
    "pair exists and n_extra_poles == 0" (pair = cm.PAIR_RULE)."""
    pf = Path(a.out).parents[1]/'preflight_openems'/'exit_code.txt'
    if not pf.exists() or pf.read_text().strip() != '0':
        print('R32_QUAL_REFUSED preflight_openems exit code missing or nonzero:', pf.read_text().strip() if pf.exists() else None, flush=True); return 4
    maker = ro.load_maker(); rd = cm.load_ringdown(a.product); gj = dict(versions=ro.versions(), solver='openEMS', pair_rule=cm.PAIR_RULE)
    def dump(): cm.write(a.out/'qual.json', gj)
    old = Path(a.out).parents[1]/'qual_openems'/'results'/'qual.json'
    gj['QG2_original'] = dict(source=str(old), QG2=json.loads(old.read_text()).get('QG2')) if old.exists() else dict(source=str(old), QG2=None, note='not found')
    g = qg2_from_reident(HERE/'reident.json'); gj['QG2'] = g; dump()
    print('R32_PAIR_CHECK', json.dumps(cm.clean({k: g.get(k) for k in ['f_ref_hz', 'split_over_alpha', 'max_other_long_lived_rel', 'max_other_fast_rel', 'n_extra_poles', 'passes_bar']})), flush=True)
    if not g['passes_bar']: gj['stopped_at'] = 'QG2'; dump(); return 3
    f_ref = g['f_ref_hz']; gj['f_ref_hz'] = f_ref
    rec, ports, meta, dest = run_cavity(maker, a.out, 'qc_u0.02', cm.U_QC, cm.EPS_FILL, a.threads)
    row = identify_only(rec, meta, rd.identify, f_ref, rule=cm.PAIR_RULE); idn = row['identification']
    qc = dict(n_poles_in_band=idn['n_poles_in_band'], every_pole_within_band=idn['every_pole_within_band'], pair_rule=cm.PAIR_RULE, pair_exists=idn['pair_exists'],
              n_extra_poles=idn['n_extra_poles'], poles_in_band_dr5=idn['poles_in_band_dr5'], G3=ro.passivity(rec))
    if 'failure' not in row:
        fi, arr = cm.fit(lambda f: ro.s21_host(rec, f), row['poles'], row['centre_hz'], row['HWHM_hz']); np.savez(dest/'qc_fit.npz', **arr)
        rr = [abs(x) for x in fi['residues']]; c = fi['conditions']
        qc.update(centre_hz=row['centre_hz'], delta_over_alpha=row['delta_over_alpha'], residues=fi['residues'], residue_magnitude_min_over_max=float(min(rr)/max(rr)), conditions=c,
                  record_over_max_tau=row['record_over_max_tau'], end_port_energy_db=row['end_port_energy_db'])
        qc['passes'] = bool(qc['pair_exists'] and qc['n_extra_poles'] == 0 and min(rr)/max(rr) >= .5 and c['residue_phase_in_150_180'] and c['alpha_difference_le_0p1'] and c['residue_ratio_in_0p8_1p25'] and c['reconstruction_le_0p05'])
    else: qc['passes'] = False; qc['failure'] = row['failure']
    gj['QC'] = qc; dump(); print('R32_QC', json.dumps(cm.clean({k: qc.get(k) for k in ['n_poles_in_band', 'n_extra_poles', 'delta_over_alpha', 'residue_magnitude_min_over_max', 'passes']})), flush=True)
    if not qc['passes']: gj['stopped_at'] = 'QC'; dump(); return 3
    jobs = [('ql_u%g' % u, u, cm.EPS_FILL) for u in cm.U_QL]; res = solve_many(a, jobs, 2, a.threads); rows = []
    for lab, *_ in jobs:
        if res[lab] is None: gj['stopped_at'] = 'QL solve '+lab; dump(); return 3
        rec, meta = reload(res[lab]); r_ = identify_only(rec, meta, rd.identify, f_ref, rule=cm.PAIR_RULE); cm.write(Path(res[lab])/'point.json', r_); rows.append(r_)
    nb = [r_['identification']['n_poles_in_band'] for r_ in rows]; ne = [r_['identification']['n_extra_poles'] for r_ in rows]
    if any('failure' in r_ for r_ in rows) or any(n != 0 for n in ne):
        gj['QL'] = dict(n_poles_in_band=nb, n_extra_poles=ne, runs=rows, passes=False); gj['stopped_at'] = 'QL (pair or extra pole)'; dump(); return 3
    line = cm.ql_line(rows[0], rows[1]); line['runs'] = [{k: r_.get(k) for k in ['label', 'u', 's', 'centre_hz', 'delta_over_alpha', 'alpha_mean_per_s', 'HWHM_hz', 'record_over_max_tau', 'end_port_energy_db', 'wall_s']}
                                                         | dict(every_pole_within_band=r_['identification']['every_pole_within_band'], poles_in_band_dr5=r_['identification']['poles_in_band_dr5']) for r_ in rows]
    line['n_poles_in_band'] = nb; line['n_extra_poles'] = ne; line['pair_rule'] = cm.PAIR_RULE; line['passes'] = line['inside_0_0p1']; gj['QL'] = line; gj['line'] = dict(line, f_ref_hz=f_ref)
    gj['stopped_at'] = None if line['passes'] else 'QL (line outside [0, 0.1])'; dump(); return 0 if line['passes'] else 3


def mode_scan(a):
    rd = cm.load_ringdown(a.product); line = json.loads(Path(a.line).read_text())['line']; us = list(line['u_line']); um = line['u_m']; im = line['mid_index']; f_ref = line['f_ref_hz']
    out = dict(versions=ro.versions(), solver='openEMS', line_source=a.line)
    def dump(): cm.write(a.out/'scan.json', out)
    if line['s_correction_needed']:
        res = solve_many(a, [('dfds_s%.2f' % s, um, s) for s in cm.S_DFDS], 2, a.threads); pair = []
        for s in cm.S_DFDS:
            d = res['dfds_s%.2f' % s]
            if d is None: out['stopped_at'] = 'df/ds solve'; dump(); return 3
            rec, meta = reload(d); pair.append(identify_only(rec, meta, rd.identify, f_ref, rule=cm.PAIR_RULE))
        dfds, s_of_u = cm.s_law(line, pair[0]['centre_hz'], pair[1]['centre_hz'])
        out['centre_law'] = dict(dfds_hz=dfds, runs=[{k: r_.get(k) for k in ['label', 's', 'centre_hz']} for r_ in pair], s_line=[s_of_u(u) for u in us])
    else:
        s_of_u = lambda u: cm.EPS_FILL; out['centre_law'] = dict(note='s = 2.2 held (QL centre move <= 0.3 linewidth)')
    dump(); jobs = [('u%.6f' % u, u, s_of_u(u)) for u in us]
    res = solve_many(a, jobs, a.parallel, a.threads); out['scan_dirs'] = res; dump()
    if any(v is None for v in res.values()): out['stopped_at'] = 'scan solve failure'; dump(); return 3
    order = [im]+[i for i in range(len(jobs)) if i != im]; mid = None; points = []
    for i in order:
        lab, u, s = jobs[i]; dest = Path(res[lab]); rec, meta = reload(dest); row = analyse(rec, meta, rd.identify, f_ref, mid, rule=cm.PAIR_RULE)  #: pair-plus-floor pair in the openEMS scan
        if 'failure' in row: cm.write(dest/'point.json', row); out['stopped_at'] = 'identification at '+lab; dump(); return 3
        if mid is None: mid = row['q']; cm.write(a.out/'mid.json', dict(**mid, s=s, u=u, t_peak_s=meta['pulse_peak']['t_peak_s']))
        row['G3'] = ro.passivity(rec); fw = np.concatenate([mid['fc_hz']+np.linspace(-6, 6, 241)*mid['HWHM_q_hz'], row['bins_hz']])
        fd, ports, _, _ = sc.build(u, s, 10); g4r, host, native = ro.g4(rec, ports, dest/'long', fw); row['G4'] = g4r; np.savez(dest/'g4.npz', f=fw, host=host, native=native)
        row.update(pulse_peak=meta['pulse_peak'], solver_dt_s=meta['solver_dt_s'], nrts=meta['nrts'], port_sample_dt_s=meta['port_sample_dt_s'], probe_sample_dt_s=meta['probe_sample_dt_s'], index=i)
        save_row(dest, row)
        points.append(dict(label=lab, u=u, s=s, d_a=row['delta_over_alpha'], n_band=row['identification']['n_poles_in_band'], n_extra=row['identification']['n_extra_poles'], drift_linewidths=row['centre_minus_fc_linewidths'],
                           over_tau=row['record_over_max_tau'], G3=row['G3']['max_sum'], G4=g4r['max_relative_difference'], energy=row['end_port_energy_db'], wall=meta['wall_s']))
        print('R32_POINT', json.dumps(cm.clean(points[-1])), 'J', [round(x['J'], 4) for x in row['J_T']], flush=True)
        if i == im:
            c = row['conditions']; out['G5_mid'] = dict(c, record_over_max_tau=row['record_over_max_tau'], end_port_energy_db=meta['end_port_energy_db']); dump()
            if not (c['residue_phase_in_150_180'] and c['alpha_difference_le_0p1'] and c['residue_ratio_in_0p8_1p25'] and c['reconstruction_le_0p05']):
                out['stopped_at'] = 'G5'; dump(); return 3
    out['pair_rule'] = cm.PAIR_RULE; out['points_with_extra_pole_reported_not_dropped'] = [p['label'] for p in points if p['n_extra'] > 0]  # record 5b
    out['points'] = points; bad = [p for p in points if p['G3'] > 1.001 or p['G4'] > 1e-6 or p['over_tau'] < 16 or max(p['energy'].values()) > -80]
    out['points_failing_G3_G4_16tau_80dB'] = bad; out['max_abs_drift_linewidths'] = max(abs(p['drift_linewidths']) for p in points); out['drift_flag_gt_0p3'] = out['max_abs_drift_linewidths'] > 0.3
    out['stopped_at'] = None if not bad else 'per-point gate (see list)'; dump(); return 0 if not bad else 3


def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['preflight', 'qual', 'qual_from_qc', 'scan'], required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--threads', type=int, default=4); p.add_argument('--product', required=True)
    p.add_argument('--line'); p.add_argument('--parallel', type=int, default=4)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if not os.environ.get('RFX_OPENEMS_COMMIT'): raise RuntimeError('source-built image has no openEMS commit stamp')
    sys.exit(dict(preflight=mode_preflight, qual=mode_qual, qual_from_qc=mode_qual_from_qc, scan=mode_scan)[a.mode](a))


if __name__ == '__main__':
    main()
