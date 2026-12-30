import csv

import numpy as np

from common import arguments, judge, running


def main():
    args = arguments('Meep cavity sensitivity error at dielectric Q of 1000.')
    rs = [r for r in csv.DictReader(open('data/meep_law_round5.csv')) if r['q_d'] == '1000']
    f, alpha, h = float(rs[0]['frequency_hz']), 1 / float(rs[0]['tau_s']), float(rs[0]['h'])
    unit = 1e-3 / 299792458.
    with np.load(args.runs / 'meep-stage4/q1000_reference_modes.npz') as z:
        tr = [z['trace_plus'], z['trace_minus']]
    run, last, n = [], [], min(map(len, tr))
    for t in tr:
        time = t[:, 0].real * unit; dt = float(np.median(np.diff(time)))
        c = running(np.conj(t[:, 1:2]), f, dt, time)[:, 0]
        run.append(c[:n]); last.append(c[-1]); times = time[:n]
    g, ref = (run[0] - run[1]) / (2 * h), (last[0] - last[1]) / (2 * h)
    judge(args.out, 'meep_Qd1000', 'TM', abs(g - ref) / abs(ref), times, alpha, f, float(rs[0]['floor']), [(None, float(r['T_s']), float(r['ratio'])) for r in rs], 1e-3)


if __name__ == '__main__':
    main()
