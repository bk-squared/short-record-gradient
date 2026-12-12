"""A11: realized mean-alpha times record length of stored circular Meep runs."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from a10 import point_paths
from common import ROOT, read_json, result


def run():
    values, used = {}, {}
    paths = point_paths()
    for path in paths:
        data = read_json(path)
        key = str(path.relative_to(ROOT))
        values[key] = {'record_end_s': data['record_end_s'], 'alpha_mean_per_s': data['alpha_mean_per_s'],
                       'mean_alpha_T': data['record_end_s']*data['alpha_mean_per_s'],
                       'stored_record_over_max_tau': data['record_over_max_tau']}
        used[key] = 'record_end_s; alpha_mean_per_s; record_over_max_tau for comparison only'
    curve = [v['mean_alpha_T'] for v in values.values()]
    if not curve:
        raise ValueError('no realized Meep record lengths')
    return result('A11', '>=24/mean alpha', {'per_record': values, 'range_mean_alpha_T': [min(curve), max(curve)]},
                  {'range_mean_alpha_T': [f'{min(curve):.1f}', f'{max(curve):.1f}'], 'lower_bound': f'>={min(curve):.0f}'},
                  'same' if min(curve)>=24 else 'differs', paths, used,
                  'Realized T is the stored last record time, not a requested length. Formula mean_alpha_T=record_end_s*alpha_mean_per_s. All formC_build Meep point.json runs are listed; record_over_max_tau uses a different (slowest-pole) alpha and is not substituted.')
