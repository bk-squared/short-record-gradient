import json

import numpy as np

from common import added_cavity, arguments, judge, reflection, running
from cavity_rfx.repole import identify


def main():
    args = arguments('Three resonances of a cavity with a slower neighbor.', ('1000', '3000'))
    q = args.case
    dt, z0, cols = added_cavity(args.runs, q)
    N = len(cols)
    found = identify(cols, dt)
    slow = min(-v[0].real for v in found.values())
    for name, pick in found.items():
        a = np.array([-v.real for v in pick]); f = np.array([v.imag / 2 / np.pi for v in pick]); alpha = a[0]
        spread = float(abs(a / alpha - 1).max())
        c = running(cols, f[0], dt); _, g = reflection(c, f[0], dt, z0); T = dt * np.arange(1, N + 1)
        n12 = min(int(12 / slow / dt), N - 1); floor = max(abs(g[n12] - g[-1]) / abs(g[-1]), 64 * np.finfo(float).eps)
        judge(args.out, f'own_poles_Qd{q}', name, abs(g - g[-1]) / abs(g[-1]), T, alpha, f[0], floor, [], 1)
        row = json.loads((args.out / f'row_own_poles_Qd{q}_{name}.json').read_text())
        row.update(alpha_per_window=a.tolist(), frequency_per_window=f.tolist(), alpha_spread=spread, control_ok=bool(spread <= .0025), reference_slow_decay_times=float(N * dt * slow))
        (args.out / f'row_own_poles_Qd{q}_{name}.json').write_text(json.dumps(row)); print('poles', json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
