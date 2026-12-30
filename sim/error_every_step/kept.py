import csv
import json
from pathlib import Path

import numpy as np

from common import arguments, judge, reflection, running


def main():
    args = arguments('Cavity sensitivity error at every time step.', ('1', '2', 'meep', 'openems'))
    which = args.case
    data = Path('data')
    if which in ('1', '2'):
        src = args.runs / f'cavity/board_{which}'
        other = [r for r in csv.DictReader(open(data / 'cavity_other_modes.csv')) if r['parameter'] == 'ln_eps_r' and r['observable'] == 's11']
        floors = json.loads((data / 'table1/cavity_tm110_floor.json').read_text())['B2']
        plan = json.loads((src / 'plan.json').read_text()); dt = plan['dt']
        with np.load(src / 'reference.npz') as z:
            cols = np.column_stack([z['y'][:, :2], z['dy0'][:, :2]])
        b = floors[f'board_{which}']
        table = json.loads((data / f'H_board{which}_h_tables.json').read_text())['H-e']['rows']
        k = b['nearest_bin_index']
        tm = []
        for r in table:
            h = r['H_e']; i = h['bin_indices'].index(k)
            tm.append((None, r['steps'] * dt, h['ratio'][0][i]))
        cases = [('TM110', b['nearest_bin_hz'], 1 / b['tau_s'], b['ln_eps_r']['relative'], tm)]
        for mode in ('TM210', 'TM120'):
            rs = [r for r in other if r['board'] == f'H{which}' and r['mode'] == mode]
            cases.append((mode, float(rs[0]['frequency_hz']), float(rs[0]['alpha_per_s']), float(rs[0]['floor']), [(None, float(r['T_s']), float(r['ratio'])) for r in rs]))
        for mode, f, alpha, floor, stored in cases:
            c = running(cols, f, dt)
            _, g = reflection(c, f, dt)
            judge(args.out, f'rfx_Q{5025 if which == "2" else 2607}', mode, abs(g - g[-1]) / abs(g[-1]), dt * np.arange(1, len(g) + 1), alpha, f, floor, stored, 1e-3)
    elif which == 'meep':
        rs = list(csv.DictReader(open(data / 'meep_law_round6_q3000.csv')))
        f, alpha, h = float(rs[0]['frequency_hz']), 1 / float(rs[0]['tau_s']), float(rs[0]['h'])
        unit = 1e-3 / 299792458.
        with np.load(args.runs / 'meep-new/reference_h3e-05.npz') as z:
            tr = [z['trace_plus'], z['trace_minus']]
        run, last = [], []
        n = min(len(t) for t in tr)
        for t in tr:
            time = t[:, 0].real * unit; dt = float(np.median(np.diff(time)))
            c = running(np.conj(t[:, 1:2]), f, dt, time)[:, 0]
            run.append(c[:n]); last.append(c[-1]); times = time[:n]
        g, ref = (run[0] - run[1]) / (2 * h), (last[0] - last[1]) / (2 * h)
        judge(args.out, 'meep_Qd3000', 'TM', abs(g - ref) / abs(ref), times, alpha, f, float(rs[0]['floor']), [(None, float(r['T_s']), float(r['ratio'])) for r in rs], 1e-3)
    else:
        src = args.runs / 'openems-cavity'
        ref = json.loads((src / 'reference.json').read_text()); f, alpha = ref['frequency_hz'], ref['alpha_per_s']
        rs = [r for r in csv.DictReader(open(data / 'openems_law.csv')) if r['structure'] == 'cavity_q1000']
        h = float(rs[0]['h']); s = []
        for side in ('h_plus', 'h_minus'):
            with np.load(src / side / 'port_record.npz') as z:
                t = np.column_stack([z['u_time'], z['i_time']]); y = np.column_stack([z['voltage'], z['current']])
            dt = float(np.median(np.diff(t[:, 0])))
            s.append(reflection(running(y, f, dt, t), f, dt, half=False))
        n = min(map(len, s)); g = (s[0][:n] - s[1][:n]) / (2 * h); full = (s[0][-1] - s[1][-1]) / (2 * h)
        judge(args.out, 'openems_QL582', 'TM110', abs(g - full) / abs(full), t[:n, 0], alpha, f, float(rs[0]['floor']), [(None, float(r['T_s']), float(r['ratio'])) for r in rs if float(r['T_over_tau']) <= 5], 1e-3, last=5.)


if __name__ == '__main__':
    main()
