"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(name):
    with open(os.path.join(HERE, name)) as f:
        return list(csv.DictReader(f))


def main():
    out = {}
    for form in ('A', 'C'):
        tab = rows(f'prediction_table_form{form}.csv')
        by = {(r['solver'], float(r['k'])): r for r in tab}
        meep = [r for r in tab if r['solver'] == 'meep']
        arms = []
        for r in meep:
            k = float(r['k'])
            if k == 6.6:
                continue
            m = float(r['delta_star_minus_delta_star_6p6']); p = float(r['re_evaluated_prediction'])
            band = float(r['band']); res = m - p
            arm = dict(k=k, measured=m, re_evaluated=p, ideal=float(r['ideal_prediction']), band=band, residual=res,
                       inside_band=abs(res) <= band, bracketed=r['bracketed'] == 'True', argmin=int(r['sample_argmin_index']))
            if k < 3:
                arm['sign_right'] = (m > 0) == (p > 0)
            else:
                arm['null_ok'] = abs(m) <= float(r['k3_null_limit'])
            arms.append(arm)
        e4 = []
        for r in meep:
            k = float(r['k']); d = float(r['delta_star_over_alpha'])
            d_rfx = float(by[('rfx', k)]['delta_star_over_alpha']); d_oe = float(by[('openems', k)]['delta_star_over_alpha'])
            e4.append(dict(k=k, meep=d, rfx=d_rfx, openems=d_oe, rel_vs_rfx=d / d_rfx - 1, rel_vs_openems=d / d_oe - 1))
        outside = sum(not a['inside_band'] for a in arms)
        wrong = sum(not a.get('sign_right', True) for a in arms)
        out[form] = dict(arms=arms, outside_band=outside, wrong_signs=wrong,
                         falsifier_fires=bool(wrong or outside >= 2), E4=e4,
                         E4_max_abs_rel_vs_rfx=max(abs(x['rel_vs_rfx']) for x in e4))
    s = json.load(open(os.path.join(HERE, 'r32_meep_scan_forms.json')))
    ratios = [x['ratio'] for p in s['points'] for x in p['J_C_over_J_A']]
    peaks = [(p['forms']['A']['peak_abs_S21'], p['forms']['C']['peak_abs_S21']) for p in s['points']]
    g3 = [(p['forms']['A']['power_sum']['max_sum'], p['forms']['C']['power_sum']['max_sum']) for p in s['points']]
    faith = max(p['faithfulness']['max_relative_difference'] for p in s['points'])
    out['per_point'] = dict(J_C_over_J_A_range=[min(ratios), max(ratios)],
                            peak_S21_C_over_A_range=[min(c / a for a, c in peaks), max(c / a for a, c in peaks)],
                            G3_max_A=max(a for a, _ in g3), G3_max_C=max(c for _, c in g3),
                            G3_C_points_above_1p001=sum(c > 1.001 for _, c in g3),
                            formC_faithfulness_max=faith, n_points=len(s['points']))
    
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'r32_meep_scan_read.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
