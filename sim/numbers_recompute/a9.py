"""A9: convert the recorded patch 2-tau cutoff and cavity cutoff to ns."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from common import FIG, ROOT, csv_rows, read_json, result


def run():
    patch = ROOT / 'round8_results/g2/frozen_bins.json'
    alpha = read_json(patch)['mode']['decay']
    path = FIG / 'd1_tm110_gradients.csv'
    rows = [r for r in csv_rows(path) if r['board']=='2' and r['method']=='P+F' and r['parameter']=='ln_eps_r'
            and 26 <= float(r['T_ns']) < 27]
    if len(rows) != 1:
        raise ValueError('one cavity P+F 26 ns row required')
    p, c = 2e9/alpha, float(rows[0]['T_ns'])
    return result('A9', '5–26 ns (Table III patch 5.3 ns, cavity 26.3 ns)',
                  {'patch_alpha_per_s': alpha, 'patch_2_over_alpha_ns': p, 'cavity_ns': c},
                  {'patch_ns': f'{p:.1f}', 'cavity_ns': f'{c:.1f}', 'range_ns': f'{p:.0f}–{c:.0f}'},
                  'same' if (f'{p:.1f}',f'{c:.1f}',f'{p:.0f}–{c:.0f}') == ('5.3','26.3','5–26') else 'differs',
                  [patch, path, HERE_G], {'patch': 'mode.decay', 'cavity_csv_lines': [r['csv_line'] for r in rows]},
                  'Patch T=2/alpha from identified mode.decay; cavity T=27578 steps as stored in Fig.6. Other Table III endpoints (≤15.7, ≤8.5 ns) are bounds, not replacements for the measured endpoints.')


HERE_G = FIG.parent / '20261002_short_record_gradient_G_results.md'
