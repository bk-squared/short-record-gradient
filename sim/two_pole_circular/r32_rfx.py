"""Run the circular-filter rfx study."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Environment variables include R32_OUT and RFX_SOURCE_SHA, plus R32_LINE for scan.")
    parser.add_argument("mode", choices=("preflight", "qual", "scan"))
    mode = parser.parse_args().mode

    import sys as _public_sys
    from pathlib import Path as _PublicPath
    _public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
    _public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
    import json, math, os, sys, time
    from pathlib import Path
    start = time.monotonic()
    import jax
    jax.config.update('jax_enable_x64', False)
    import numpy as np
    import rfx
    HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
    from r28_tp2_solve import s21_record
    from rfx.ringdown import identify
    import r32_common as cm
    import r32_rfx_scene as rs

    out = Path(os.environ['R32_OUT']); out.mkdir(parents=True, exist_ok=True)
    print('COMMIT', os.environ['RFX_SOURCE_SHA'], flush=True)
    print('DEVICES', jax.devices(), 'JAX', jax.__version__, 'X64', jax.config.jax_enable_x64, 'RFX', rfx.__file__, flush=True)
    assert jax.__version__ == '0.10.2' and jax.default_backend() == 'gpu'
    wave = rs.make_pulse(); PULSE = dict(t_peak_s=float(wave.t0), tau_pulse_s=float(wave.tau), f0_hz=10e9, definition='GaussianPulse envelope centre t0 = cutoff*tau')
    Z0 = 50.
    DISK = np.load(HERE.parents[1]/'data/two_pole_circ_wall_mask.npy')
    DISK_INFO = rs.disk_mask()[1]
    assert np.array_equal(rs.disk_mask()[0], DISK), 'exported wall mask differs from this run\'s rasterization'


    def solve(scene, n):
        sim = scene[0]
        def fun():
            r = sim.forward(n_steps=n, port_s11_freqs=rs.FREQS, checkpoint=True, checkpoint_every=None, ringdown=None)
            return r.s_params, r.time_series
        t = time.monotonic(); exe = jax.jit(fun).lower().compile(); comp = time.monotonic()-t
        t = time.monotonic(); s, raw = jax.block_until_ready(exe()); wall = time.monotonic()-t
        return dict(S_native=np.asarray(s), raw=np.asarray(raw), compile_s=comp, solve_s=wall, device_memory=jax.devices()[0].memory_stats())


    def port_vi(raw, scene):
        grid = scene[0]._build_nonuniform_grid(); vi = []
        for a, b, names in scene[4]:
            x = np.asarray(raw[:, a:b], float); nc = len(names)-4
            v = -np.sum(x[:, :nc], axis=1)*float(grid.dz[0]); i = (x[:, nc]-x[:, nc+1])*float(grid.dy_arr[0])-(x[:, nc+2]-x[:, nc+3])*float(grid.dx_arr[0])
            vi.append((v, i))
        return vi


    def end_energy(raw, scene, dt):
        o = {}
        for p, (v, i) in enumerate(port_vi(raw, scene), 1):
            e = v*v/Z0+Z0*i*i; late = np.arange(len(e))*dt >= (len(e)-1)*dt-2e-9
            o['port%d' % p] = float(10*np.log10(max(e[late].max()/e.max(), 1e-300)))
        return o


    def sparams_host(raw, scene, f):
        dt = scene[1]['dt_s']; data = np.stack([x for vi in port_vi(raw, scene) for x in vi], 1); acc = np.zeros((len(f), data.shape[1]), complex)
        for lo in range(0, len(data), 16384):
            hi = min(len(data), lo+16384); acc += np.exp(-2j*np.pi*np.asarray(f)[:, None]*np.arange(lo, hi)*dt)@data[lo:hi]*dt
        h = np.exp(1j*np.pi*np.asarray(f)*dt); a1 = acc[:, 0]+Z0*acc[:, 1]*h
        return (acc[:, 0]-Z0*acc[:, 1]*h)/a1, (acc[:, 2]-Z0*acc[:, 3]*h)/a1


    def truth(scene, label, f_ref):
        dt = scene[1]['dt_s']; n = math.ceil(16.5*cm.tau_bound(scene[1]['s'], scene[1]['u'])/dt); attempts = []
        for attempt in range(2):
            r = solve(scene, n); Y = r['raw'][:, -3:]
            if f_ref is None:
                g = cm.qg2(identify, Y, dt); mt = g.get('max_tau_s'); p = info = md = None
            else:
                p, info, md = cm.poles(identify, Y, dt, f_ref, fallback=True); mt = None if md is None else md['max_tau_s']; g = None
            attempts.append(dict(steps=n, T_s=n*dt, compile_s=r['compile_s'], solve_s=r['solve_s'], reference_over_max_tau=None if mt is None else n*dt/mt))
            if mt is None or n*dt >= 16*mt: break
            n = math.ceil(16.5*mt/dt)
        else:
            raise RuntimeError('same failure twice: long record below 16 measured tau')
        np.savez(out/(label+'_truth.npz'), raw=r['raw'], dt=dt, S_native=r['S_native'], probe_names=np.array(scene[5]))
        row = dict(label=label, u=scene[1]['u'], s=scene[1]['s'], steps=n, T_s=n*dt, dt_s=dt, attempts=attempts, end_port_energy_db=end_energy(r['raw'], scene, dt),
                   device_memory=r['device_memory'], pulse=PULSE)
        if f_ref is None:
            row['QG2'] = g; row['record_over_max_tau'] = None if mt is None else n*dt/mt; return row, r
        row['identification'] = info
        if p is None: row['failure'] = 'required passive pair unavailable within +-3 % of %.6e Hz' % f_ref
        else: row.update(md); row['poles'] = p; row['record_over_max_tau'] = n*dt/md['max_tau_s']
        return row, r


    def analyse(row, r, scene, mid):
        raw = r['raw']; dt = scene[1]['dt_s']; p = row['poles']
        q = dict(fc_hz=row['centre_hz'], alpha_q_per_s=row['alpha_mean_per_s'], tau_q_s=row['tau_s'], HWHM_q_hz=row['HWHM_hz']) if mid is None else mid
        fit_info, arrays = cm.fit(lambda f: s21_record(raw, scene, f), p, q['fc_hz'], q['HWHM_q_hz'])
        for item, res in zip(row['identification']['poles_within_band'], fit_info['residues']): item['S21_residue'] = res
        row.update(fit_info); row['q'] = q; row['centre_minus_fc_linewidths'] = (row['centre_hz']-q['fc_hz'])/(2*q['HWHM_q_hz'])
        b = cm.bins(q['fc_hz'], q['HWHM_q_hz']); jt = []
        for k in cm.KS:
            T = PULSE['t_peak_s']+k*q['tau_q_s']; N = math.ceil(T/dt)
            if N > len(raw): raise RuntimeError('T beyond record')
            z = s21_record(raw[:N], scene, b); J, P = cm.objective(z)
            jt.append(dict(k=k, T_from_pulse_peak_s=k*q['tau_q_s'], T_absolute_s=T, samples=N, J=J, S21=z, power_c=P[0], power_plus=P[1], power_minus=P[2]))
        row['J_T'] = jt; row['bins_hz'] = b
        zl = s21_record(raw, scene, b); row['long_record_S21_bins'] = zl; row['long_record_J'] = cm.objective(zl)[0]
        fl = q['fc_hz']+np.linspace(-10, 10, 2001)*q['HWHM_q_hz']; np.savez(out/(row['label']+'_long_curve.npz'), frequency_hz=fl, S21=s21_record(raw, scene, fl))
        np.savez(out/(row['label']+'_fit.npz'), **arrays)
        fg = np.linspace(9.5e9, 11.0e9, 1501); s11, s21 = sparams_host(raw, scene, fg); tot = abs(s11)**2+abs(s21)**2
        row['G3_reported'] = dict(definition='|S11|^2+|S21|^2, host float64 DFT of the full V/I records, 9.5-11.0 GHz, 1501 bins', max_sum=float(tot.max()), at_hz=float(fg[np.argmax(tot)]),
                                  bar=1.001, gating=False)
        nat = r['S_native'][1, 0]; host = s21_record(raw, scene, rs.FREQS); band = (rs.FREQS > 7e9) & (rs.FREQS < 13e9)
        row['G4_reported'] = dict(definition='host float64 s21_record vs rfx native s_params[1,0] (float32 accumulators) on the Round 28 bins within 7-13 GHz',
                                  max_relative_difference=float((abs(host-nat)/abs(nat))[band].max()), bar=1e-6, gating=False)
        return row


    def run_point(label, u, s, f_ref, mid=None, analyse_it=True):
        scene = rs.build(u, s, DISK); real = rs.realized(scene, DISK)
        cm.write(out/(label+'_scene.json'), dict(info=scene[1], realized=real))
        if not real['pec_cells_equal_not_disk_every_layer']: raise RuntimeError('realized PEC differs from NOT disk')
        row, r = truth(scene, label, f_ref)
        if analyse_it and 'failure' not in row and f_ref is not None: row = analyse(row, r, scene, mid)
        cm.write(out/(label+'_point.json'), row)
        print('R32_RFX_POINT', label, json.dumps(cm.clean(dict(u=u, s=s, centre=row.get('centre_hz'), d_a=row.get('delta_over_alpha'), over_tau=row.get('record_over_max_tau'),
              n_band=row.get('identification', {}).get('n_poles_in_band'), QG2=None if f_ref is not None else {k: row['QG2'].get(k) for k in ['centre_hz', 'split_over_alpha', 'n_poles']},
              J=[x['J'] for x in row.get('J_T', [])], energy=row['end_port_energy_db'], wall=[a['solve_s'] for a in row['attempts']]))), flush=True)
        return row, r, scene


    if mode == 'preflight':
        scene = rs.build(cm.U_QC, cm.EPS_FILL, DISK); real = rs.realized(scene, DISK)
        cm.write(out/'scene_preflight.json', dict(info=scene[1], realized=real, disk=DISK_INFO)); print('REALIZED', json.dumps(cm.clean(real)), flush=True)
        r = solve(scene, 2000)
        rec = dict(steps=2000, raw_shape=list(r['raw'].shape), raw_finite=bool(np.all(np.isfinite(r['raw']))), compile_s=r['compile_s'], solve_s=r['solve_s'], pulse=PULSE,
                   wall_s=time.monotonic()-start, device_memory=r['device_memory'])
        cm.write(out/'preflight.json', rec); print('R32_PREFLIGHT', json.dumps(cm.clean(rec)), flush=True); sys.exit(0)

    gj = dict(solver='rfx', product=os.environ['RFX_SOURCE_SHA'], jax=jax.__version__, devices=str(jax.devices()), disk=DISK_INFO)
    def dump(name): cm.write(out/name, gj)
    if mode == 'qual':
        row, r, _ = run_point('qg2_u0', cm.U_QG2, cm.EPS_FILL, None); g = row['QG2']; gj['QG2'] = dict(g, record_over_max_tau=row['record_over_max_tau'], end_port_energy_db=row['end_port_energy_db'])
        gj['QG2']['passes_bar'] = bool(g.get('split_over_alpha') is not None and g['split_over_alpha'] < 0.05); dump('qual.json')
        if not gj['QG2']['passes_bar']: gj['stopped_at'] = 'QG2'; dump('qual.json'); sys.exit(3)
        f_ref = g['centre_hz']; gj['f_ref_hz'] = f_ref
        row, r, scene = run_point('qc_u0.02', cm.U_QC, cm.EPS_FILL, f_ref, analyse_it=False)
        qc = dict(n_poles_in_band=row['identification']['n_poles_in_band'], every_pole_within_band=row['identification']['every_pole_within_band'])
        if 'failure' not in row:
            fi, arr = cm.fit(lambda f: s21_record(r['raw'], scene, f), row['poles'], row['centre_hz'], row['HWHM_hz']); np.savez(out/'qc_fit.npz', **arr)
            rr = [abs(x) for x in fi['residues']]
            qc.update(centre_hz=row['centre_hz'], delta_over_alpha=row['delta_over_alpha'], residues=fi['residues'], residue_magnitude_min_over_max=float(min(rr)/max(rr)),
                      conditions=fi['conditions'], record_over_max_tau=row['record_over_max_tau'], end_port_energy_db=row['end_port_energy_db'])
            c = fi['conditions']
            qc['passes'] = bool(qc['n_poles_in_band'] == 2 and min(rr)/max(rr) >= 0.5 and c['residue_phase_in_150_180'] and c['alpha_difference_le_0p1']
                                and c['residue_ratio_in_0p8_1p25'] and c['reconstruction_le_0p05'])
        else: qc['passes'] = False; qc['failure'] = row['failure']
        gj['QC'] = qc; dump('qual.json')
        if not qc['passes']: gj['stopped_at'] = 'QC'; dump('qual.json'); sys.exit(3)
        rows = [run_point('ql_u%g' % u, u, cm.EPS_FILL, f_ref, analyse_it=False)[0] for u in cm.U_QL]
        nb = [r_['identification']['n_poles_in_band'] for r_ in rows]
        if any('failure' in r_ for r_ in rows) or any(n != 2 for n in nb):
            gj['QL'] = dict(n_poles_in_band=nb, runs=rows, passes=False); gj['stopped_at'] = 'QL (pole count or identification)'; dump('qual.json'); sys.exit(3)
        line = cm.ql_line(rows[0], rows[1]); line['runs'] = [{k: r_.get(k) for k in ['label', 'u', 's', 'centre_hz', 'delta_over_alpha', 'alpha_mean_per_s', 'HWHM_hz', 'record_over_max_tau', 'end_port_energy_db']}
                                                             | dict(every_pole_within_band=r_['identification']['every_pole_within_band']) for r_ in rows]
        line['n_poles_in_band'] = nb; line['passes'] = line['inside_0_0p1']; gj['QL'] = line; gj['line'] = dict(line, f_ref_hz=f_ref)
        gj['stopped_at'] = None if line['passes'] else 'QL (line outside [0, 0.1])'; gj['wall_s'] = time.monotonic()-start; dump('qual.json')
        sys.exit(0 if line['passes'] else 3)

    assert mode == 'scan'
    line = json.loads(Path(os.environ['R32_LINE']).read_text())['line']; us = list(line['u_line']); um = line['u_m']; im = line['mid_index']; f_ref = line['f_ref_hz']
    gj['line_source'] = os.environ['R32_LINE']
    if line['s_correction_needed']:
        pair = [run_point('dfds_s%.2f' % s, um, s, f_ref, analyse_it=False)[0] for s in cm.S_DFDS]
        dfds, s_of_u = cm.s_law(line, pair[0]['centre_hz'], pair[1]['centre_hz'])
        gj['centre_law'] = dict(dfds_hz=dfds, runs=[{k: r_.get(k) for k in ['label', 's', 'centre_hz']} for r_ in pair], s_line=[s_of_u(u) for u in us])
    else:
        s_of_u = lambda u: cm.EPS_FILL; gj['centre_law'] = dict(note='s = 2.2 held (QL centre move <= 0.3 linewidth)')
    dump('scan.json')
    order = [im]+[i for i in range(len(us)) if i != im]; mid = None; points = []
    for i in order:
        u = us[i]; s = s_of_u(u); label = 'u%.6f' % u
        row, r, scene = run_point(label, u, s, f_ref, mid=mid)
        if 'failure' in row: gj['stopped_at'] = 'identification at '+label; dump('scan.json'); sys.exit(3)
        row['index'] = i; cm.write(out/(label+'_point.json'), row)
        if mid is None:
            mid = row['q']; cm.write(out/'mid.json', dict(**mid, s=s, u=u, pulse=PULSE, conditions=row['conditions']))
            c = row['conditions']; gj['G5_mid'] = dict(c, record_over_max_tau=row['record_over_max_tau'], end_port_energy_db=row['end_port_energy_db']); dump('scan.json')
            if not (c['residue_phase_in_150_180'] and c['alpha_difference_le_0p1'] and c['residue_ratio_in_0p8_1p25'] and c['reconstruction_le_0p05']):
                gj['stopped_at'] = 'G5'; dump('scan.json'); sys.exit(3)
        points.append(dict(label=label, u=u, s=s, d_a=row['delta_over_alpha'], n_band=row['identification']['n_poles_in_band'], drift_linewidths=row['centre_minus_fc_linewidths'],
                           over_tau=row['record_over_max_tau'], energy=row['end_port_energy_db'], G3_reported=row['G3_reported']['max_sum'], G4_reported=row['G4_reported']['max_relative_difference']))
    gj['points'] = points; bad = [p for p in points if p['over_tau'] < 16 or max(p['energy'].values()) > -80]
    gj['points_failing_16tau_80dB'] = bad; gj['max_abs_drift_linewidths'] = max(abs(p['drift_linewidths']) for p in points); gj['drift_flag_gt_0p3'] = gj['max_abs_drift_linewidths'] > 0.3
    gj['stopped_at'] = None if not bad else 'per-point record rule'; gj['wall_s'] = time.monotonic()-start; dump('scan.json'); sys.exit(0 if not bad else 3)


if __name__ == "__main__":
    main()
