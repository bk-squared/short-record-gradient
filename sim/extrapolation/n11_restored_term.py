"""Error of the S11 sensitivity when the second term of the variable-projection Jacobian is restored."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

IMPEDANCE = 50.0
FIELDS = ('record', 'channels', 'steps', 'T_ns', 'poles', 'error_first_term', 'error_both_terms', 'error_pencil')


def number(value):
    return complex(value['real'], value['imag'])


def basis(t, s):
    """Scaled exponentials, their norms and QR factors."""
    b = np.exp(t[:, None] * s)
    norm = np.linalg.norm(b, axis=0)
    q, r = np.linalg.qr(b / norm)
    return b / norm, norm, q, r


def pole_sensitivity(y, dy, t, s, both):
    """Least-squares pole sensitivity from the first term of the Jacobian, or from both terms."""
    span = t[-1] - t[0]
    u = (t - t[0]) / span
    n, channels = y.shape
    b, _, q, r = basis(t - t[0], s)
    amplitude = solve_triangular(r, q.conj().T @ y)
    residual = y - b @ amplitude
    jacobian = u[:, None, None] * b[:, None, :] * amplitude.T[None]
    jacobian = jacobian - np.einsum('mk,kcj->mcj', q, np.einsum('mk,mcj->kcj', q.conj(), jacobian))
    first = jacobian.reshape(n * channels, len(s))
    if not both:
        return np.linalg.lstsq(first, dy.reshape(-1).astype(complex), rcond=None)[0] / span
    v = (u[:, None] * b).conj().T @ residual
    inverse = solve_triangular(r, solve_triangular(r, np.eye(len(s)), trans='C'))
    second = np.einsum('jc,jk,kc->jk', v.conj(), inverse, v).conj()
    return np.linalg.solve(first.conj().T @ first + second, first.conj().T @ dy.reshape(-1)) / span


def s11_sensitivity(y, dy, start, s, ds, dt, frequency):
    """Sum over the simulated samples plus the fitted poles from there on; both differentiated."""
    n, w = len(y), -2j * np.pi * frequency * dt
    t = np.arange(n - start) * dt
    b, norm, q, r = basis(t, s)
    fit = lambda x: solve_triangular(r, q.conj().T @ x) / norm[:, None]
    tail = y[start:].astype(complex)
    amplitude = fit(tail)
    residual = tail - (b * norm) @ amplitude
    db = t[:, None] * b * norm * ds
    normal = solve_triangular(r, solve_triangular(r, (db.conj().T @ residual) / norm[:, None], trans='C'))
    damplitude = fit(dy[start:] - db @ amplitude) + normal / norm[:, None]
    count = n - start
    decay = np.exp(s * dt * count)
    step = np.exp(s * dt + w)
    remainder = -np.expm1(s * dt + w)
    gain = np.exp(w * n) / remainder
    dgain = gain * step * dt * ds / remainder
    phase = np.exp(w * np.arange(n))
    x = dt * (phase @ y) + dt * ((gain * decay) @ amplitude)
    dx = (dt * (phase @ dy) + dt * ((dgain * decay + gain * decay * dt * count * ds) @ amplitude
                                    + (gain * decay) @ damplitude))
    half_step = np.exp(1j * np.pi * frequency * dt)
    v, i, dv, di = x[0], x[1] * half_step, dx[0], dx[1] * half_step
    s11 = (v - IMPEDANCE * i) / (v + IMPEDANCE * i)
    return ((dv - IMPEDANCE * di) - s11 * (dv + IMPEDANCE * di)) / (v + IMPEDANCE * i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--cells', type=Path, required=True)
    parser.add_argument('--minimum-steps', type=int, default=13113)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cells = [json.loads(path.read_text()) for path in args.cells.glob('*_P_*.json')]
    cells = sorted((c for c in cells if c['steps'] >= args.minimum_steps), key=lambda c: c['steps'])
    longest = cells[-1]['steps']
    with np.load(args.record / 'reference.npz') as stored:
        y, dy = stored['y'][:longest, :2], stored['dy0'][:longest, :2]
    rows = []
    for cell in cells:
        n, dt, start, reference = cell['steps'], cell['dt_s'], cell['start'], number(cell['reference'])
        s = np.array([number(p) for p in cell['frozen']['row']['poles']])
        t = np.arange(n - start) * dt
        scale = np.sqrt((y[start:n] ** 2).mean(0))
        errors = []
        for both in (False, True):
            ds = pole_sensitivity(y[start:n] / scale, dy[start:n] / scale, t, s, both)
            value = s11_sensitivity(y[:n], dy[:n], start, s, ds, dt, cell['bin_hz'])
            errors.append(float(abs(value - reference) / abs(reference)))
        if abs(errors[0] - cell['frozen_error']) > 1e-3 * cell['frozen_error']:
            raise ValueError(f"{n} steps: first term gives {errors[0]}, study 17 stored {cell['frozen_error']}")
        rows.append(dict(zip(FIELDS, (cell['record'], cell['channels'], n, repr(cell['T_ns']), len(s),
                                      repr(errors[0]), repr(errors[1]), repr(cell['pencil_error'])))))
        print(f"{cell['T_ns']:.1f} ns, {len(s)} poles: first term {100 * errors[0]:.2f} %, "
              f"both terms {100 * errors[1]:.2f} %, pencil derivative {100 * cell['pencil_error']:.2f} %", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
