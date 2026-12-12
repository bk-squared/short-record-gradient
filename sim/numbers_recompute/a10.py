"""A10: check the analytic Meep timestep against explicit solver metadata."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from common import ROOT, read_json, result


def point_paths():
    return sorted((ROOT / 'round32_results/meep_p2_scratch/formC_build/results').glob('*/point.json'))


def run():
    analytic_ps = .5*.0005/299792458*1e12
    values, used, paths = {}, {}, []
    for path in point_paths():
        data = read_json(path)
        if 'solver_dt_s' in data:
            paths.append(path)
            values[str(path.relative_to(ROOT))] = data['solver_dt_s']*1e12
            used[str(path.relative_to(ROOT))] = 'solver_dt_s (not identification.sample_dt_s)'
    if not values:
        raise ValueError('explicit Meep solver timestep required')
    return result('A10', '0.834 ps', {'Courant': .5, 'dx_m': .0005, 'c_m_per_s': 299792458,
                  'analytic_ps': analytic_ps, 'stored_solver_dt_ps': values},
                  {'analytic_ps': f'{analytic_ps:.3f}', 'stored_ps': sorted(set(f'{v:.3f}' for v in values.values()))},
                  'same' if f'{analytic_ps:.3f}'=='0.834' and all(abs(v-analytic_ps)<1e-12 for v in values.values()) else 'differs',
                  paths+[ROOT / 'round5_results/meep/method.json'], used,
                  'dt=Courant*dx/c. Explicit dt metadata found in round32 circular Meep records. Round5 method.json records resolution=2/mm but no realized dt; this comparison does not independently establish the 2-D acquisition timestep.')
