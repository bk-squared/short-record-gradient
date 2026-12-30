"""A7: counted alpha*T extrema for every Table I row."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from common import FIG, read_json, csv_rows, truth, result


def run():
    values, used, paths = {}, {}, []
    for board in (1, 2):
        path = FIG / f'H_board{board}_h_tables.json'
        paths.append(path)
        data = read_json(path)
        selected = []
        for i, (row, detail) in enumerate(zip(data['H-c']['rows'], data['H-e']['rows'])):
            if row['steps'] != detail['steps']:
                raise ValueError('H-c/H-e rung mismatch')
            flags = detail['H_e']['error_ge_10_floor']
            if any(flag for parameter in flags for flag in parameter):
                selected.append((row['T_over_tau'], i, row['steps']))
        key = f'TM110_H{board}'
        values[key] = [min(x[0] for x in selected), max(x[0] for x in selected)]
        used[key] = {'H-c/H-e_zero_based_indices': [x[1] for x in selected], 'steps': [x[2] for x in selected],
                     'predicate': 'any error_ge_10_floor across stored parameters and bins'}
    specs = [('other_modes', 'cavity_other_modes.csv', 'actual_tau_multiple', lambda r: f"{r['board']}/{r['mode']}/{r['parameter']}"),
             ('patch', 'patch_law.csv', 'requested_tau_multiple', lambda r: 'patch'),
             ('notch', 'notch_law.csv', 'requested_tau_multiple', lambda r: 'notch'),
             ('Meep', 'meep_law_round5.csv', 'tau_multiple', lambda r: f"Meep_Qd{r['q_d']}"),
             ('Meep3000', 'meep_law_round6_q3000.csv', 'tau_multiple', lambda r: 'Meep_Qd3000'),
             ('openEMS', 'openems_law.csv', 'T_over_tau', lambda r: 'openEMS/'+r['structure'])]
    selected = {}
    for _, filename, column, key_for in specs:
        path = FIG / filename
        paths.append(path)
        for row in csv_rows(path):
            if filename == 'cavity_other_modes.csv' and row['board'] not in ('H1', 'H2'):
                continue
            if not truth(row['counts']):
                continue
            if filename == 'openems_law.csv' and 'patch' in row['structure'] and float(row['T_s']) < 2.86489511e-9:
                continue
            key = key_for(row)
            selected.setdefault(key, []).append((float(row[column]), row['csv_line']))
    for key, rows in selected.items():
        values[key] = [min(x[0] for x in rows), max(x[0] for x in rows)]
        used[key] = [x[1] for x in rows]
    rounded = {k: [f'{x:.2g}' for x in v] for k, v in values.items()}
    same = all(v == (['1.5', '8'] if 'openEMS/patch' in k else ['1', '5'] if 'openEMS/cavity' in k else ['1', '8']) for k, v in rounded.items())
    return result('A7', 'all rfx/Meep 1–8; openEMS cavity 1–5; openEMS patch 1.5–8', values, rounded,
                  'same' if same else 'differs', paths, used,
                  'CSV counts=True; openEMS patch T_s>=2.86489511e-9. TM110 H tables join H-c/H-e by steps. Other-mode, Q and board populations are reported separately rather than pooled. Patch/notch CSV x is requested_tau_multiple, as specified by that column; actual T_s is retained in the input.')
