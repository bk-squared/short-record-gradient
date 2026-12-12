"""A8: report stored 12-vs-16 gradient witnesses per structure and their maximum."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from common import ROOT, read_json, result, missing


def run():
    paths, values, used = [], {}, {}
    for structure, folder in [('cavity_board2', 'cavity'), ('openEMS_patch', 'openems'), ('Meep_Q300', 'meep')]:
        path = ROOT / f'round18_results/{folder}/summary.json'
        paths.append(path)
        v = read_json(path)['reference']['difference_12tau_16tau_relative']
        values[structure] = v
        used[structure] = 'reference.difference_12tau_16tau_relative'
    for structure, folder in [('rfx_patch', 'g2'), ('rfx_notch', 'g3')]:
        path = ROOT / f'round8_results/{folder}/reference_witness.json'
        paths.append(path)
        values[structure] = read_json(path)['gradient_relative']
        used[structure] = 'all gradient_relative entries, in frozen-bin order'
    path = ROOT / 'round7_results/g1_references.json'
    paths.append(path)
    for i, row in enumerate(read_json(path)):
        if row['board'] in ('H1', 'H2'):
            key = f"{row['board']}/{row['mode']}/{row['parameter']}"
            values[key] = row['gradient_witness']
            used[key] = f'g1_references.json[{i}].gradient_witness'
    scalars = [v for value in values.values() for v in (value if isinstance(value, list) else [value]) if v is not None]
    largest = max(scalars)
    rounded = {k: ([f'{v:.0e}' for v in val] if isinstance(val, list) else f'{val:.0e}' if val is not None else None) for k, val in values.items()}
    rounded['largest'] = f'{largest:.0e}'
    return result('A8', '12 and 16 agree to 4e-4', {'structures': values, 'largest_stored': largest}, rounded,
                  'not stored', paths, used,
                  'Stored witnesses are reduced here, not re-derived from absent complex endpoints. Largest available rounds to 4e-4; unrounded value is also reported. openEMS cavity is explicitly excepted in the manuscript. Meep references use field decay, not uniformly 12/16. round18 prefixes use their recorded slowest-mode tau.',
                  [missing('round7_results/g1_references.json; round8_results/g2,g3/reference_witness.json; round12_results/method_C,P,N.json; round18_results/*/summary.json; H_board{1,2}_h_tables.json.',
                           'Board_1 TM110 reference must be re-analysed at 12/16 tau; complete per-structure coverage additionally needs Meep_Q1000/Q3000 prefix comparisons if the sentence is intended to include them. Existing stored witnesses and their available maximum are reported, without filling these gaps.')])
