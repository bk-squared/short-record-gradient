"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse, json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s11_analyse import wire  # noqa: E402


def meep_rule(z, dt, freqs, tol, source_end_step):
    """Replay of stop_when_dft_decayed on the DFTs of the columns of z; returns stop step and the (step, ratio) trace."""
    n = len(z); interval = 1.0 / (freqs.max() * dt)
    acc = np.zeros((len(freqs), z.shape[1]), complex); done = 0
    prev = 0.0; t0 = 0; maxchange = 0.0; trace = []; stop = None
    def advance(to):
        nonlocal acc, done
        for lo in range(done, to, 16384):
            hi = min(to, lo + 16384)
            acc += np.exp(-2j * np.pi * freqs[:, None] * (np.arange(lo, hi) * dt)) @ z[lo:hi] * dt
        done = to
    t = int(math.floor(t0 + interval)) + 1
    while t <= n:
        advance(t); N = float(np.sqrt(np.sum(np.abs(acc) ** 2)))
        change = abs(prev - N); maxchange = max(maxchange, change)
        if prev == 0.0:
            prev = N; t = t + 1; continue          # t0 not updated: next step is checked
        prev = N; t0 = t; r = change / maxchange; trace.append((t, r))
        if stop is None and r <= tol and t >= source_end_step:
            stop = t
        t = int(math.floor(t0 + interval)) + 1
    return stop, np.array(trace)


def at_cut(y, dy, dt, f0, cut):
    ph = np.exp(-2j * np.pi * f0 * (np.arange(cut) * dt))
    c = (ph @ y[:cut, :2] * dt)[None, :]; g = (ph @ dy[:cut, :2] * dt)[None, :]
    s, ds = wire(c, g, np.array([f0]), dt)
    return complex(s[0]), complex(ds[0])


def main():
    p = argparse.ArgumentParser(); p.add_argument('--npz', required=True); p.add_argument('--summary', required=True)
    p.add_argument('--out', type=Path, required=True); a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.npz); Y = d['y']; dY = d['dy']; dt = float(d['dt']); n = len(Y)
    sm = json.load(open(a.summary)); f0 = sm['mode']['f_hz']; alpha = sm['mode']['alpha_per_s']; tau = 1 / alpha
    Q = sm['mode']['Q']; hw = f0 / (2 * Q)
    s_ref, g_ref = at_cut(Y, dY, dt, f0, n)
    res = dict(f0_hz=f0, tau_s=tau, n_steps=n, dt_s=dt, S_ref=[s_ref.real, s_ref.imag], g_ref=[g_ref.real, g_ref.imag],
               summary_S_ref=sm['S_ref'], summary_g_ref=sm['g_ref'])
    # reproduce check: port-signal stop of Table I
    s, g = at_cut(Y, dY, dt, f0, int(round(715.6e-9 / dt)))
    res['reproduce_port_stop'] = dict(T_over_tau=715.6e-9 / tau, grad_rel_err=abs(g - g_ref) / abs(g_ref), expected=0.245)
    source_end_step = int(math.ceil((1.2660698195959305e-10 + 4.5 * 2.8134884879909566e-11) / dt))  # pulse t0 + cutoff*tau
    bands = dict(a=np.linspace(f0 - 10 * hw, f0 + 10 * hw, 801), b=np.linspace(5.5e9, 10.5e9, 251))
    z = np.stack([Y[:, 0], 50.0 * Y[:, 1]], axis=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
    for name, fr in bands.items():
        stop, tr = meep_rule(z, dt, fr, 1e-11, source_end_step)
        np.savez(a.out / f'band_{name}_trace.npz', step=tr[:, 0], ratio=tr[:, 1])
        Tt = tr[:, 0] * dt / tau; rr = tr[:, 1]
        row = dict(interval_steps=1.0 / (fr.max() * dt), stop_step=stop,
                   median_ratio={str(t): float(np.median(rr[(Tt > t - .1) & (Tt < t + .1)])) for t in (1, 2, 3, 4, 5, 6, 8, 12)},
                   first_T_median_below_tol=None)
        med = np.array([np.median(rr[max(0, i - 50):i + 50]) for i in range(0, len(rr), 25)])
        idx = np.flatnonzero(med <= 1e-11)
        if len(idx): row['first_T_median_below_tol'] = float(Tt[min(idx[0] * 25, len(Tt) - 1)])
        if stop is not None:
            T = stop * dt; s, g = at_cut(Y, dY, dt, f0, stop)
            row.update(T_over_tau=T / tau, S11_err_db=abs(20 * np.log10(abs(s) / abs(s_ref))),
                       S11_rel_err=abs(s - s_ref) / abs(s_ref), grad_rel_err=abs(g - g_ref) / abs(g_ref),
                       estimate=(1 + alpha * T) * math.exp(-alpha * T))
            ax.axvline(T / tau, ls=':', color='C0' if name == 'a' else 'C1')
        else:
            row['note'] = 'no stop within the record'
        ax.semilogy(Tt, rr, lw=.4, label=f'band {name}')
        res[f'band_{name}'] = row
        print(name, row, flush=True)
    ax.axhline(1e-11, color='k', lw=.5); ax.set(xlabel='T / tau_110', ylabel='change / max change', xlim=(0, 14)); ax.legend()
    fig.savefig(a.out / 'dft_stop_curve.png', dpi=130)
    
    json.dump(res, open(a.out / 'dft_stop.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
