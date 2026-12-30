"""Compare the shift with that of a constant plus the TM110 term."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / 'single_pole'), str(SIM)]
from n10_stage2 import quadratic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', choices=('0p5', '0p25', '0p167'))
    parser.add_argument('--out', type=Path, default=Path('runs/one_pole_dense'))
    parser.add_argument('--controls', type=Path, default=Path('data/supplementary/single_pole_meshes'))
    args = parser.parse_args()
    mesh, root = args.mesh, args.out
    controls = args.controls / mesh
    with (controls / 'readout.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['label'].startswith('s2_') and r['window_check'] == 'True']
    rows.sort(key=lambda r: float(r['x']))
    d = [np.load(root / f'{mesh}_{r["label"]}.npz') for r in rows]
    x = np.array([float(r['x']) for r in rows])
    steps, dt, peak, tau = d[0]['steps'], float(d[0]['dt']), float(d[0]['peak']), float(d[0]['tau'])
    time = steps * dt
    T = (time - peak) / tau
    at = np.flatnonzero((T >= 1 - 1e-9) & (T <= 6.6 + 1e-9))
    near = at[T[at] <= 2]

    def vertices(J):
        out = []
        for n in (3, 5):
            q = quadratic([dict(label=r['label'], x=a, J_t=b) for r, a, b in zip(rows, x, J)], 't', n)
            out.append(q['vertex'] if q['valid'] else np.nan)
        return np.array(out)

    S = np.array([z['s21'] for z in d])
    M = np.empty((len(rows), len(steps), 3), complex)
    ripple, peaks = [], []
    for i, (r, z) in enumerate(zip(rows, d)):
        p = -float(r['alpha_per_s']) + 2j * np.pi * float(r['f_TM110_hz'])
        for k, f in enumerate(z['bins']):
            g = np.exp((p - 2j * np.pi * f) * time)
            A = np.column_stack([np.ones(len(time)), g])
            c = np.linalg.lstsq(A[at], S[i, at, k], rcond=None)[0]
            M[i, :, k] = A @ c
            e = S[i, :, k] - M[i, :, k]
            ripple.append(float(abs(e[near]).max() / abs(S[i, -1, k])))
            if k == 1 and i == int(abs(x).argmin()):
                u = np.arange(time[near[0]], time[near[-1]], 15.3e-12)
                v = np.interp(u, time[near], e[near].real) + 1j * np.interp(u, time[near], e[near].imag)
                F = abs(np.fft.fftshift(np.fft.fft(v * np.hanning(len(u)))))
                q = np.fft.fftshift(np.fft.fftfreq(len(u), 15.3e-12))
                while len(peaks) < 6:
                    j = int(F.argmax())
                    peaks.append([float((q[j] + f) / 1e9), float(F[j])])
                    F[abs(q - q[j]) < .05e9] = 0
    W = np.array([.5, 1, .5])

    def curve(A):
        J = abs(A) ** 2 @ W
        full = vertices(abs(S[:, -1]) ** 2 @ W) if A is S else vertices(abs(M[:, -1]) ** 2 @ W)
        return np.array([vertices(J[:, i]) - full for i in at])

    all_, own = curve(S), curve(M)
    k = int(np.nanargmax(abs(all_).max(1)))
    late = T[at] >= 3
    row = dict(mesh=mesh,
               largest=float(abs(all_).max()),
               at=float(T[at][k]),
               own_term_largest=float(abs(own).max()),
               own_at_that_time=[float(v) for v in own[k]],
               all_at_that_time=[float(v) for v in all_[k]],
               own_3_from_1=float(abs(own[:, 0]).max()),
               own_5_from_1=float(abs(own[:, 1]).max()),
               plateau_all=[float(v) for v in all_[late].mean(0)],
               plateau_own=[float(v) for v in own[late].mean(0)],
               ripple_largest=max(ripple),
               ripple_median=float(np.median(ripple)),
               s21_db=float(20 * np.log10(abs(S[int(abs(x).argmin()), -1, 1]))),
               peaks_ghz=[[a, b / peaks[0][1]] for a, b in peaks])
    (root / f'cause_{mesh}.json').write_text(json.dumps(row, indent=1))
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
