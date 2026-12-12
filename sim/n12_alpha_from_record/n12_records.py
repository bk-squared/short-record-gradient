'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

COMMON = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(COMMON))
from s11_analyse import dft, wire
from native_stops.n1_analyse import integral

CHANNELS = ['V_port', 'I', 'ez_far_antinode', 'ez_mid_centre', 'hy_corner']


def read_json(path):
    """Read metadata without changing the source file."""
    return json.loads(Path(path).read_text())


def digest(path):
    """Hash source inputs in bounded blocks for comparator provenance."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@dataclass
class Record:
    """Native samples, run-origin clock, frozen rungs and gradient reader."""
    name: str
    t: np.ndarray
    y: np.ndarray
    dt: float
    origin: float
    source_end: float
    frequency: float
    alpha_ref: float
    floor: float
    frozen: list
    gradient: object
    channels: list
    inputs: list
    population: str = 'P-a'
    convention: str = ''
    samples: object = None

    def fingerprints(self):
        """Bind comparator admission to every record and frozen input it used."""
        return {f'{i}:{Path(p).name}': digest(p) for i, p in enumerate(dict.fromkeys(self.inputs))}


def load_rfx(folder, frozen_dir, board):
    """Use all five identification channels and the ln-permittivity S11 tangent."""
    folder, frozen_dir = Path(folder), Path(frozen_dir)
    plan = read_json(folder / 'plan.json')
    table_path = frozen_dir / f'H_board{board}_h_tables.json'
    table = read_json(table_path)
    bins = np.loadtxt(folder / 'bins_hz.txt')
    pole = plan['identification']['selected']
    rows = []
    for rc, re in zip(table['H-c']['rows'], table['H-e']['rows']):
        if rc['steps'] != re['steps']:
            raise ValueError('H-c/H-e rung mismatch')
        he = re['H_e']
        i = int(np.argmin(he['ratio'][0]))
        rows.append(dict(T_s=rc['T_s'], x=rc['T_over_tau'], steps=rc['steps'],
                         frequency_hz=float(bins[he['bin_indices'][i]]),
                         epsilon_g=he['per_bin_gradient_error'][0][i],
                         floor=he['per_bin_floor'][0][i]))
    frequencies = {r['frequency_hz'] for r in rows}
    if len(frequencies) != 1:
        raise ValueError('frozen resonance bin changes between rungs; record selection required')
    f = rows[0]['frequency_hz']
    ref_path = folder / 'reference.npz'
    with np.load(ref_path) as z:
        y, dy = z['y'], z['dy0']
    dt = plan['dt']
    inputs = [ref_path, folder / 'reference.json', folder / 'plan.json', folder / 'bins_hz.txt', table_path]
    _, gref = wire(*dft(y[:, :2], dy[:, :2], dt, np.array([f]), {len(y)})[len(y)], np.array([f]), dt)
    def gradient(T):
        """Use an independent rung when stored, otherwise the reference prefix."""
        n = int(np.ceil(T / dt - 1e-9))
        if not 1 < n <= len(y):
            raise ValueError('requested rung outside rfx reference')
        path = folder / f'record_{n}.npz'
        yy, ddy = y, dy
        if path.exists():
            with np.load(path) as z:
                yy, ddy = z['y'], z['dy0']
            if len(yy) != n:
                raise ValueError('stored rung length mismatch')
        _, gt = wire(*dft(yy[:n, :2], ddy[:n, :2], dt, np.array([f]), {n})[n], np.array([f]), dt)
        return complex(gt[0]), complex(gref[0]), n * dt
    def samples(T):
        """Identify the same independent run used for the rung's gradient."""
        n = int(np.ceil(T / dt - 1e-9))
        path = folder / f'record_{n}.npz'
        if path.exists():
            with np.load(path) as z:
                return z['y']
        return y[:n]
    inputs.extend(sorted(folder.glob('record_*.npz')))
    pulse = plan['pulse']
    return Record(f'rfx_board{board}', np.arange(len(y)) * dt, y, dt, 0.,
                  pulse['t0_s'] + 4.5 * pulse['tau_s'], pole['f_hz'], 1 / plan['tau_s'],
                  max(r['floor'] for r in rows), rows, gradient, CHANNELS, inputs,
                  convention='float64 rectangular DFT; E/H half-step; driven wire quotient; dy0=ln_eps_r', samples=samples)


def external_rows(frozen_dir, kind, q=None):
    """Read the exact figure population and stored time/decay convention."""
    name = 'openems_law.csv' if kind == 'openems' else ('meep_law_round6_q3000.csv' if q == 3000 else 'meep_law_round5.csv')
    path = Path(frozen_dir) / name
    with path.open() as stream:
        raw = list(csv.DictReader(stream))
    if kind == 'openems':
        raw = [r for r in raw if r['structure'] == 'cavity_q1000' and r['counts'] == 'True']
    else:
        raw = [r for r in raw if int(r['q_d']) == q]
    rows = [dict(T_s=float(r['T_s']), x=float(r.get('tau_multiple', r.get('T_over_tau'))),
                 epsilon_g=float(r['measured']), floor=float(r['floor']),
                 frequency_hz=float(r['frequency_hz']), h=float(r['h'])) for r in raw]
    if not rows:
        raise ValueError('empty frozen population')
    return path, rows


def load_meep(folder, frozen_dir, q):
    """Reconstruct the signed monitor DFT with each run's native calibration."""
    folder = Path(folder)
    frozen_path, rows = external_rows(frozen_dir, 'meep', q)
    f = rows[0]['frequency_hz']
    alpha_ref = rows[0]['x'] / rows[0]['T_s']
    time_unit = 1e-3 / 299792458.
    traces, metas, scales, inputs = {}, {}, {}, [frozen_path]
    for tag in ('nominal', 'plus', 'minus'):
        path = folder / (tag + '.npz')
        metas[tag] = read_json(folder / (tag + '.json'))
        with np.load(path) as z:
            t, y = z['time_meep'] * time_unit, z['Ez'].real[:, None]
        traces[tag] = (t, y)
        native = complex(*metas[tag]['E'])
        scales[tag] = native / integral(t, y, f, sign=1)[0]
        inputs.extend([path, folder / (tag + '.json')])
    common = min(t[-1] for t, y in traces.values())
    def field(tag, T):
        t, y = traces[tag]
        return integral(t, y, f, T, sign=1)[0] * scales[tag]
    def gradient(T):
        """Both central-difference records end at the identical physical time."""
        if T > common:
            raise ValueError('requested rung outside common Meep record')
        h = rows[0]['h']
        return ((field('plus', T) - field('minus', T)) / (2*h),
                (field('plus', common) - field('minus', common)) / (2*h), T)
    t, y = traces['nominal']
    return Record(f'meep_q{q}', t, y, float(np.median(np.diff(t))), float(t[0]),
                  metas['nominal']['source_end_meep'] * time_unit, f, alpha_ref,
                  rows[0]['floor'], rows, gradient, ['Ez'], inputs,
                  population='P-b' if q == 300 else 'P-a',
                  convention='signed real Ez; positive-sign native-time DFT; per-run full-native FourierFields calibration')


def load_openems(folder, frozen_dir):
    """Keep separate native voltage/current clocks in every S11 quotient."""
    folder = Path(folder)
    frozen_path, rows = external_rows(frozen_dir, 'openems')
    meta = read_json(folder / 'meta.json')
    f = rows[0]['frequency_hz']
    runs, inputs = {}, [frozen_path, folder / 'meta.json']
    for tag in ('nominal', 'plus', 'minus'):
        path = folder / tag / 'port_record.npz'
        with np.load(path) as z:
            runs[tag] = dict(z)
        inputs.extend([path, folder / tag / 'record.json'])
    common = min(float(d[k][-1]) for d in runs.values() for k in ('u_time', 'i_time'))
    def spectrum(tag, T):
        d = runs[tag]
        v = integral(d['u_time'], d['voltage'][:, None], f, T)[0]
        i = integral(d['i_time'], d['current'][:, None], f, T)[0]
        return (v - 50*i) / (v + 50*i)
    def gradient(T):
        """Use the same cutoff on both perturbations and native staggered grids."""
        if T > common:
            raise ValueError('requested rung outside common openEMS record')
        h = rows[0]['h']
        return ((spectrum('plus', T) - spectrum('minus', T)) / (2*h),
                (spectrum('plus', common) - spectrum('minus', common)) / (2*h), T)
    d = runs['nominal']
    t = d['u_time']
    y = np.column_stack((d['voltage'], np.interp(t, d['i_time'], d['current'])))
    return Record('openems_cavity', t, y, float(np.median(np.diff(t))), float(t[0]), meta['source_end_s'],
                  f, rows[0]['x']/rows[0]['T_s'], rows[0]['floor'], rows, gradient,
                  ['voltage', 'current interpolated to voltage clock for identification only'], inputs,
                  convention='negative-sign rectangular DFT on separate u_time/i_time; 50-ohm quotient')


def load_all(config):
    """Yield every required structure; missing inputs remain explicit failures."""
    frozen = config['frozen_dir']
    loaders = [('rfx_board1', lambda: load_rfx(config['board1'], frozen, 1)),
               ('rfx_board2', lambda: load_rfx(config['board2'], frozen, 2)),
               ('openems_cavity', lambda: load_openems(config['openems'], frozen))]
    loaders.extend((f'meep_q{q}', lambda q=q: load_meep(config[f'meep_q{q}'], frozen, q)) for q in (300, 1000, 3000))
    return loaders
