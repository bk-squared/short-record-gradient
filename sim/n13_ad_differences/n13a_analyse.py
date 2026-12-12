'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

H = 2e-6
MULTIPLES = (1., 1.5, 2., 3., 4., 5., 6.)
ROUTES = dict(ad=0., plus_h=H, minus_h=-H, plus_half=H/2,
              minus_half=-H/2, plus_2h=2*H, minus_2h=-2*H)


def cut_steps(alpha_t, alpha, dt):
    """Round T=alpha_t/alpha from run start to nearest step; ties round upward."""
    if not all(math.isfinite(x) and x > 0 for x in (alpha_t, alpha, dt)):
        raise ValueError('cut inputs must be finite and positive')
    return int(math.floor(alpha_t / alpha / dt + .5))


def wire_prefix(y, dy, dt, frequency, stops):
    'Numerical simulation or post-processing.'
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[1] < 2:
        raise ValueError('record needs V_port and I')
    if dy is not None and np.shape(dy) != y.shape:
        raise ValueError('tangent shape differs')
    acc = np.zeros(2, dtype=np.complex128)
    grad = np.zeros(2, dtype=np.complex128)
    result = {}
    previous = 0
    phase_i = 50 * np.exp(1j * np.pi * frequency * dt)
    for stop in sorted(set(stops)):
        if not 0 < stop <= len(y):
            raise ValueError('cut outside record')
        for lo in range(previous, stop, 16384):
            hi = min(lo + 16384, stop)
            ph = np.exp(-2j * np.pi * frequency * (np.arange(lo, hi) * dt)) * dt
            acc += ph @ y[lo:hi, :2]
            if dy is not None:
                grad += ph @ dy[lo:hi, :2]
        v, i = acc[0], phase_i * acc[1]
        a, b = v + i, v - i
        if a == 0 or not np.isfinite(a):
            raise ValueError('undefined incident DFT')
        dv, di = grad[0], phase_i * grad[1]
        result[stop] = (b/a, ((dv-di)*a-b*(dv+di))/a**2 if dy is not None else None)
        previous = stop
    return result


def differences(spectra, h=H):
    """Return three central differences and both Richardson extrapolations."""
    gh = (spectra['plus_h'] - spectra['minus_h']) / (2*h)
    ghalf = (spectra['plus_half'] - spectra['minus_half']) / h
    g2h = (spectra['plus_2h'] - spectra['minus_2h']) / (4*h)
    return dict(h=gh, half=ghalf, twice=g2h,
                richardson_2h_h=(4*gh-g2h)/3,
                richardson_h_half=(4*ghalf-gh)/3)


def relative(value, reference):
    """Return a relative magnitude or explicit undefined value at zero reference."""
    return float(abs(value)/abs(reference)) if reference != 0 else None


def diagnostics(ad, gradients):
    'Numerical simulation or post-processing.'
    rbig, rsmall = gradients['richardson_2h_h'], gradients['richardson_h_half']
    delta = relative(rsmall-ad, ad)
    return dict(delta=delta, d1=relative(gradients['twice']-gradients['h'], ad),
                d2=relative(gradients['h']-gradients['half'], ad),
                e4=relative((rbig-rsmall)/15, ad),
                pa_pass=delta is not None and delta <= 1e-3)


def encode(value):
    """Encode complex values without losing their components or emitting NaN."""
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if isinstance(value, (complex, np.complexfloating)):
        return dict(real=float(value.real), imag=float(value.imag))
    if isinstance(value, np.generic):
        return value.item()
    return value


def analyse(records, out):
    """Require a common acquisition plan and report every cut including long T."""
    started = time.perf_counter()
    plans = {}
    for route in ROUTES:
        meta = json.loads((records / route / 'reference.json').read_text())
        if meta['route'] != route or meta['theta'] != ROUTES[route]:
            raise ValueError('route or parameter mismatch')
        if meta['precision_audit']['passed'] is not True:
            raise ValueError('record has no passing float64 audit')
        plans[route] = meta
    nominal = plans['ad']
    keys = ('plan', 'scene', 'rfx_commit', 'scene_commit', 'jax_version', 'source_hashes')
    for route, meta in plans.items():
        if any(meta[key] != nominal[key] for key in keys):
            raise ValueError(f'{route}: acquisition plan or geometry differs')
    plan = nominal['plan']
    dt, alpha, frequency = plan['dt_s'], plan['alpha_per_s'], plan['frequency_hz']
    long_n = plan['steps']
    cuts = [cut_steps(m, alpha, dt) for m in MULTIPLES] + [long_n]
    transformed, hashes = {}, {}
    for route in ROUTES:
        path = records / route / 'reference.npz'
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''):
                digest.update(block)
        hashes[route] = digest.hexdigest()
        with np.load(path, allow_pickle=False) as z:
            if json.loads(str(z['metadata_json'])) != plans[route]:
                raise ValueError(f'{route}: JSON/NPZ metadata differ')
            y = z['y']
            dy = z['dy0'] if route == 'ad' else None
            if len(y) != long_n or y.dtype != np.float64:
                raise ValueError(f'{route}: record length or dtype differs')
            if dy is not None and dy.dtype != np.float64:
                raise ValueError('tangent is not float64')
            if not np.isfinite(y).all() or (dy is not None and not np.isfinite(dy).all()):
                raise ValueError('nonfinite record')
            transformed[route] = wire_prefix(y, dy, dt, frequency, cuts)
    refs = differences({r: transformed[r][long_n][0] for r in ROUTES if r != 'ad'})
    ad_ref = transformed['ad'][long_n][1]
    rows = []
    for m, n in zip((*MULTIPLES, 16.), cuts):
        gradients = differences({r: transformed[r][n][0] for r in ROUTES if r != 'ad'})
        ad = transformed['ad'][n][1]
        epsilon = {r: relative(g-refs['richardson_h_half'], refs['richardson_h_half'])
                   for r, g in gradients.items() if r in ('h', 'half', 'twice', 'richardson_h_half')}
        epsilon['richardson_2h_h'] = relative(gradients['richardson_2h_h']-refs['richardson_2h_h'], refs['richardson_2h_h'])
        epsilon['ad'] = relative(ad-ad_ref, ad_ref)
        actual_m = alpha*n*dt
        rows.append(dict(requested_alpha_T=m, steps=n, T_s=n*dt, alpha_T=actual_m,
                         G_AD=ad, G_FD=gradients, epsilon_g=epsilon,
                         estimate=(1+actual_m)*math.exp(-actual_m), **diagnostics(ad, gradients)))
    result = dict(plan=plan, rows=rows, long_references=dict(ad=ad_ref, **refs),
                  pa_pass=all(r['pa_pass'] for r in rows), verdict='',
                  reference_rule='AD: long AD; h,half,twice,R(h,h/2): long R(h,h/2); R(2h,h): its long value',
                  record_sha256=hashes, wall_s=time.perf_counter()-started)
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'analysis.json'
    with target.open('x') as f:
        f.write(json.dumps(encode(result), indent=2, allow_nan=False)+'\n')
    print('N13A_ANALYSIS_COMPLETE', target, flush=True)


def main():
    """Read the seven named route directories and write a strict JSON record."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    analyse(a.records, a.out)


if __name__ == '__main__':
    main()
