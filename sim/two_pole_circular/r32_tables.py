"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'round29_results'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import r32_common as cm
from r32_tables_core import predict, zc

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("openems")
    parser.add_argument("rfx")
    parser.add_argument("meep", nargs="?")
    args = parser.parse_args()
    root = args.results_root / "phases"
    HERE = root.parent
    PH_O, PH_R, PH_M = args.openems, args.rfx, args.meep
    IDEAL = {1.0: 1.237, 1.5: .500, 2.0: .172, 3.0: .025}


    def load(solver):
        pts = {}
        if solver == 'openems':
            for f in sorted((root/PH_O/'results').glob('u*/point.json')):
                r = json.loads(f.read_text())
                if 'failure' not in r: pts[r['u']] = r
        elif solver == 'meep':
            for f in sorted((root/PH_M/'results').glob('u*/point.json')):
                r = json.loads(f.read_text())
                if 'failure' not in r: pts[r['u']] = r
        elif solver == 'rfx':
            for f in sorted((root/PH_R/'results').glob('u*_point.json')):
                r = json.loads(f.read_text())
                if 'failure' not in r: pts[r['u']] = r
        return [pts[u] for u in sorted(pts)]


    def analyse(solver):
        rows = load(solver)
        if len(rows) < 4: return None
        u = np.array([r['u'] for r in rows]); da = np.array([r['delta_over_alpha'] for r in rows]); q = rows[0]['q']
        assert all(r['q'] == q for r in rows)
        sd = CubicSpline(u, da); ug = np.linspace(u[0], u[-1], 24001); res = {}
        for i, k in enumerate(cm.KS):
            J = np.array([r['J_T'][i]['J'] for r in rows]); assert all(r['J_T'][i]['k'] == k for r in rows)
            sp = CubicSpline(u, J); g = sp(ug); j = int(np.argmin(g)); us = float(ug[j]); ds = float(sd(us))
            near = rows[int(np.argmin(abs(da-ds)))]; js = int(np.argmin(J))
            res[k] = dict(u_star=us, delta_star_over_alpha=ds, J_min=float(g[j]), at_boundary=bool(j in (0, len(ug)-1)), sample_argmin_u=float(u[js]),
                          sample_argmin_index=js, bracketed=bool(j not in (0, len(ug)-1) and js not in (0, len(u)-1)),
                          nearest_design_u=near['u'], nearest_design_delta_over_alpha=near['delta_over_alpha'], prediction=predict(near, q, k*q['tau_q_s']), J=J)
        return dict(rows=rows, u=u, da=da, q=q, res=res)


    out = {s: analyse(s) for s in (('openems', 'rfx', 'meep') if PH_M else ('openems', 'rfx'))}
    table = []
    for s, a in out.items():
        if a is None: continue
        b = a['res'][6.6]
        for k in cm.KS:
            r = a['res'][k]; pk = r['prediction']['delta_over_alpha_2d']-b['prediction']['delta_over_alpha_2d']
            table.append(dict(solver=s, k=k, delta_star_over_alpha=r['delta_star_over_alpha'], delta_star_minus_delta_star_6p6=r['delta_star_over_alpha']-b['delta_star_over_alpha'],
                              ideal_prediction=IDEAL.get(k, 0.0), re_evaluated_absolute=r['prediction']['delta_over_alpha_2d'], re_evaluated_prediction=pk,
                              re_evaluated_prediction_centre_fixed=r['prediction']['delta_over_alpha_centre_fixed']-b['prediction']['delta_over_alpha_centre_fixed'],
                              band=max(.03, .3*abs(pk)) if k != 6.6 else None, k3_null_limit=.055 if k == 3.0 else None,
                              u_star=r['u_star'], at_scan_boundary=r['at_boundary'], sample_argmin_index=r['sample_argmin_index'], bracketed=r['bracketed'],
                              bracketed_6p6=b['bracketed'], nearest_design_u=r['nearest_design_u'], line_u=[float(a['u'][0]), float(a['u'][-1])],
                              line_delta_over_alpha=[float(a['da'][0]), float(a['da'][-1])]))
    if table:
        with (HERE/'prediction_table.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator='\n'); w.writeheader(); w.writerows(table)
    scan = []
    for s, a in out.items():
        if a is None: continue
        for r in a['rows']:
            idn = r['identification']
            scan.append(dict(solver=s, u=r['u'], s=r['s'], centre_hz=r['centre_hz'], alpha_mean_per_s=r['alpha_mean_per_s'], delta_over_alpha=r['delta_over_alpha'],
                             centre_minus_fc_linewidths=r['centre_minus_fc_linewidths'], record_over_max_tau=r['record_over_max_tau'],
                             n_poles_in_band=idn['n_poles_in_band'], pair_selection=idn['pair_selection'],
                             every_pole_in_band=';'.join(f"{x['frequency_hz']:.6e}Hz/a={x['alpha_per_s']:.4e}{'*' if x['selected_as_pair'] else ''}" for x in idn['every_pole_within_band']),
                             poles=';'.join(f"{zc(p).real:.6e}{zc(p).imag:+.9e}j" for p in r['poles']),
                             residues=';'.join(f"{zc(x).real:.6e}{zc(x).imag:+.6e}j" for x in r['residues']),
                             residue_phase_deg=r['conditions']['opposite_residue_phase_deg'], residue_ratio=r['conditions']['residue_magnitude_ratio'],
                             alpha_relative_difference=r['conditions']['alpha_relative_difference'], reconstruction_error=r['conditions']['reconstruction_max_relative_error'],
                             **{f'J_k{k}': x['J'] for k, x in zip(cm.KS, r['J_T'])},
                             G3_max=(r.get('G3') or r.get('G3_reported') or {}).get('max_sum'), G3_gating=s in ('openems', 'meep'),
                             G4_max_rel=(r.get('G4m') or r.get('G4') or r.get('G4_reported') or {}).get('max_relative_difference'), G4_gating=s in ('openems', 'meep'),
                             end_port_energy_db_max=max(r['end_port_energy_db'].values())))
    if scan:
        with (HERE/'scan_points.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(scan[0]), lineterminator='\n'); w.writeheader(); w.writerows(scan)
    cm.write(HERE/'prediction_details.json', {s: None if a is None else dict(q=a['q'], res={str(k): v for k, v in a['res'].items()}) for s, a in out.items()})

    fig, axs = plt.subplots(1, len(out), figsize=(5.5*len(out), 4.2), sharey=True)
    for ax, (s, a) in zip(axs, out.items()):
        if a is None: continue
        sd = CubicSpline(a['u'], a['da']); ug = np.linspace(a['u'][0], a['u'][-1], 2401)
        for i, k in enumerate(cm.KS):
            r = a['res'][k]; sp = CubicSpline(a['u'], r['J'])
            l, = ax.plot(sd(ug), sp(ug)-r['J_min'], label=f'T = {k:g} τ_q'); ax.plot(a['da'], r['J']-r['J_min'], '.', color=l.get_color())
            ax.plot(r['delta_star_over_alpha'], 0, 'v', color=l.get_color(), ms=8)
        ax.set_xlabel('mode split δ/ᾱ'); ax.text(.02, .95, {'openems': 'openEMS', 'rfx': 'rfx', 'meep': 'Meep'}[s], transform=ax.transAxes, va='top'); ax.grid(alpha=.3)
    axs[0].set_ylabel('J_T − min J_T (nepers, sum of −ln|S21|² over 3 bins)'); axs[1].legend(fontsize=8); axs[0].set_ylim(-.05, 2)
    fig.tight_layout(); fig.savefig(HERE/'jt_vs_delta.png', dpi=150)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for s, a in out.items():
        if a is None: continue
        um = [r for r in a['rows'] if r['centre_hz'] == a['q']['fc_hz']][0]
        p = (root/PH_O/'results'/um['label']/'long_curve.npz') if s == 'openems' else (root/PH_R/'results'/(um['label']+'_long_curve.npz'))
        if s == 'meep': p = root/PH_M/'results'/um['label']/'long_curve.npz'
        d = np.load(p); ax.plot((d['frequency_hz']-a['q']['fc_hz'])/1e6, 20*np.log10(abs(d['S21'])), label=f"{dict(openems='openEMS', rfx='rfx', meep='Meep')[s]} (f_c = {a['q']['fc_hz']/1e9:.5f} GHz, u_m = {um['u']:.4f})")
    ax.set_xlabel('frequency − f_c (MHz)'); ax.set_ylabel('long-record |S21|² (dB)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE/'s21_mid_long.png', dpi=150)
    if table: print(open(HERE/'prediction_table.csv').read())


if __name__ == "__main__":
    main()
