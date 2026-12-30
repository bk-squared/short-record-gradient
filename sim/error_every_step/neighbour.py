import csv
import json

import numpy as np

from common import added_cavity, arguments, reflection, running


def main():
    args = arguments('Compare the tails of the three cavity modes.', ('1000', '3000'))
    q = args.case
    dt, z0, y = added_cavity(args.runs, q)
    N = len(y)
    row = {m: json.loads((args.out / f'row_own_poles_Qd{q}_{m}.json').read_text()) for m in ('TM110', 'TM210', 'TM120')}
    S = {m: complex(-r['alpha_per_window'][0], 2 * np.pi * r['frequency_per_window'][0]) for m, r in row.items()}
    width, stride = 2000, 500
    w = np.hanning(width + 2)[1:-1]; w /= w.sum(); m = np.arange(width) * dt
    coef = {}
    for centre, names in ((6.08e9, ['TM110']), (9.6e9, ['TM210', 'TM120'])):
        st = np.arange(int(2e-9 / dt), int(200e-9 / dt), stride); n = np.arange(st[0], st[-1] + width)
        x = y[n] * np.exp(-2j * np.pi * centre * dt * n)[:, None]
        Z = np.stack([w @ x[s:s + width] for s in st - st[0]]); t = st * dt
        cols = []
        for name in names:
            s = S[name] - 2j * np.pi * centre; e = np.exp(s * m); W0, W1 = w @ e, w @ (m * e)
            cols += [np.exp(s * t) * W0, np.exp(s * t) * (t * W0 + W1) * 1e7]
        A = np.stack(cols, 1); sc = np.linalg.norm(A, axis=0); c = np.linalg.lstsq(A / sc, Z, rcond=None)[0] / sc[:, None]
        print(q, names, 'fit residual', (np.linalg.norm(A @ c - Z, axis=0) / np.linalg.norm(Z, axis=0)).tolist(), flush=True)
        for i, name in enumerate(names):
            coef[name] = (c[2 * i], c[2 * i + 1] * 1e7)
    def tail(name, n, f):
        out = 0
        for s, (a, b) in ((S[name], coef[name]), (S[name].conjugate(), tuple(v.conj() for v in coef[name]))):
            s = s - 2j * np.pi * f; r = np.exp(s * dt); e = np.exp(s * n * dt)[:, None]
            out = out + dt * (e / (1 - r) * a + dt * e / (1 - r) * (n[:, None] + r / (1 - r)) * b)
        return out
    for mode in ('TM210', 'TM120', 'TM110'):
        f, alpha = S[mode].imag / 2 / np.pi, -S[mode].real
        c = running(y, f, dt); g = reflection(c, f, dt, z0)[1]; x = dt * np.arange(1, N + 1) * alpha
        at = np.flatnonzero((x >= 1) & (x <= 8))[::50]; n = at + 1; est = (1 + x[at]) * np.exp(-x[at])
        true = abs(g[at] - g[-1]) / abs(g[-1]) / est
        def cut(names):
            return abs(reflection(c[-1] - sum(tail(k, n, f) for k in names), f, dt, z0)[1] - g[-1]) / abs(g[-1]) / est
        others = [k for k in S if k != mode]
        model = {'own': cut([mode]), **{f'own+{k}': cut([mode, k]) for k in others}, 'all three': cut(list(S))}
        dev = abs(true - 1).max(); r = dict(q=q, mode=mode, Q=float(np.pi * f / alpha), largest_deviation=float(dev), own_only_largest_deviation=float(abs(model['own'] - 1).max()))
        r['explained'] = {k: float(1 - abs(v - true).max() / dev) for k, v in model.items()}
        extrema = []
        for lo, hi in ((1, 2), (2, 4), (4, 6), (6, 6.64), (6.64, 8)):
            i = (x[at] >= lo) & (x[at] <= hi); r[f'ratio_{lo}_{hi}'] = [float(true[i].min()), float(true[i].max())]
            extrema.extend(np.flatnonzero(i)[[true[i].argmin(), true[i].argmax()]])
        err = abs(g - g[-1]) / abs(g[-1]); over = np.flatnonzero(err > .01); r['last_x_above_1_percent'] = float(x[over[-1]])
        r['neighbour_distance_in_decay_rates'] = {k: float(abs(S[k].imag - S[mode].imag) / alpha) for k in others}; r['neighbour_alpha_over_own'] = {k: float(S[k].real / S[mode].real) for k in others}
        (args.out / f'neighbour_{q}_{mode}.json').write_text(json.dumps(r)); print(json.dumps(r), flush=True)
        pick = np.unique([*range(0, len(at), max(1, (len(at) + 1499) // 1500)), *extrema,
                          *[i for v in model.values() for i in (v.argmin(), v.argmax(), abs(v - true).argmax())]])
        with open(args.out / 'curves' / f'neighbour_{q}_{mode}.csv', 'w', newline='') as h:
            wr = csv.writer(h); wr.writerow(['alpha_T', 'simulated', *model]); wr.writerows(zip(x[at[pick]], true[pick], *(v[pick] for v in model.values())))


if __name__ == '__main__':
    main()
