"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import os

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import inspect
import json
import math
import multiprocessing
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MEEP_REQUIRED = '1.34.0'
NUMPY_REQUIRED = '1.26.4'
C0 = 299792458.
UNIT = 1e-3
EPS = 2.2
EPS_HI = 3.0
CELL = (24, 23)
SRC = (-6, -4)
MON = (5, 3)
BLOCK = (12, 11)
GRID = (13, 12)
NW = GRID[0] * GRID[1]
RES = 2
THETA = 0.5
SLOPE_DTHETA = 1e-2
H_CANDIDATES = (1e-4, 3e-5, 1e-5, 3e-6)
H_RATIO_LIMIT = 0.02
RUNGS = (1, 1.5, 2, 3, 4, 5, 6, 7, 8)
DECAY_MAIN = 1e-11
DECAY_FLOOR = 1e-13
DECAY_CAPPED = 1e-30
HARMINV_TAU_MULT = 6
LOSS_TANGENT_L2 = 0.05
LATE_ENERGY_LIMIT = 1e-8

MIN_DECAY_RUN = 2.0e4
LOSSLESS_BOARDS = ({'label': 'q1000', 'q': 1000, 'block': 'lossless'},
                   {'label': 'q3000', 'q': 3000, 'block': 'lossless'})
L1_BOARD = {'label': 'L1', 'q': 1000, 'block': 'background'}
L2_BOARD = {'label': 'L2', 'q': 1000, 'block': 'sigma'}


# ----------------------------------------------------------------------------------------------- pure numpy helpers
def f0_closed():
    """Uniform eps 2.2 TM110 closed form in Meep units (1/mm), same expression as xm_meep.analytic()*UNIT/C0."""
    return C0 / (2 * np.sqrt(EPS)) * np.sqrt((1 / .024) ** 2 + (1 / .023) ** 2) * UNIT / C0


def pred_v(x_f):
    return math.exp(-x_f)


def pred_fd(x_f):
    return (1 + x_f) * math.exp(-x_f)


def pred_adj(x_f, x_a):
    return math.exp(-x_f) + math.exp(-x_a)


def pred_d(x_f, x_a):
    return abs(x_f * math.exp(-x_f) - math.exp(-x_a))


def rel_err(value, reference, scale=None):
    """|value - reference| / |scale| (scale defaults to reference); complex inputs allowed."""
    scale = reference if scale is None else scale
    return float(abs(complex(value) - complex(reference)) / abs(complex(scale)))


def central_fd(e_plus, e_minus, h):
    return (complex(e_plus) - complex(e_minus)) / (2 * h)


def select_h(domega_dtheta, alpha, candidates=H_CANDIDATES, limit=H_RATIO_LIMIT):
    """Largest h with |domega/dtheta| h / alpha <= limit. Returns (h, ratio, satisfied)."""
    for h in sorted(candidates, reverse=True):
        ratio = abs(domega_dtheta) * h / alpha
        if ratio <= limit:
            return h, ratio, True
    h = min(candidates)
    return h, abs(domega_dtheta) * h / alpha, False


def in_range(value, lo, hi):
    return bool(value is not None and np.isfinite(value) and lo <= value <= hi)


def a_factor(sigma, omega):
    """Meep conductivity factor a = 1 + i sigma/omega (Meep's e^{-i omega t} sign)."""
    return 1 + 1j * sigma / omega


def pred_abs2_ratio(e, de, a):
    """Predicted adjoint/FD ratio for J = |E|^2 under g_meep = g_true / a: Re[conj(E) dE / a] / Re[conj(E) dE]."""
    e, de, a = complex(e), complex(de), complex(a)
    return float((np.conj(e) * de / a).real / (np.conj(e) * de).real)


def law_check(g_adj, g_fd, a):
    """|g_adj a / g_FD - 1|: zero when the measured adjoint equals g_FD / a."""
    return float(abs(complex(g_adj) * complex(a) / complex(g_fd) - 1))


def plain_check(g_adj, g_fd):
    return float(abs(complex(g_adj) / complex(g_fd) - 1))


def ladder_quantities(e_t, g_adj_t, g_fd_t, e_inf, g_inf, x_f, x_a):
    """Simulation input or post-processing routine."""
    q = {'eps_v': rel_err(e_t, e_inf), 'eps_fd': rel_err(g_fd_t, g_inf), 'eps_adj': rel_err(g_adj_t, g_inf),
         'd': rel_err(g_adj_t, g_fd_t, g_inf), 'pred_v': pred_v(x_f), 'pred_fd': pred_fd(x_f),
         'pred_adj': pred_adj(x_f, x_a), 'pred_d': pred_d(x_f, x_a)}
    for k in ('v', 'fd', 'adj', 'd'):
        meas = q['d'] if k == 'd' else q['eps_' + k]
        q['ratio_' + k] = meas / q['pred_' + k] if q['pred_' + k] > 0 else float('nan')
    q['adj_over_fd_law'] = q['eps_adj'] / q['pred_fd']
    q['eps_adj_over_eps_fd'] = q['eps_adj'] / q['eps_fd'] if q['eps_fd'] > 0 else float('nan')
    return q


def count_flags(q, floors):
    """A rung counts for a quantity where its error >= 10 x that quantity's floor."""
    return {'count_v': bool(q['eps_v'] >= 10 * floors['v']), 'count_fd': bool(q['eps_fd'] >= 10 * floors['fd']),
            'count_adj': bool(q['eps_adj'] >= 10 * floors['adj']), 'count_d': bool(q['d'] >= 10 * floors['d'])}


def _all_or_none(flags):
    """True/False over the rungs a bar looks at; None when no rung qualifies (bar not exercised)."""
    flags = list(flags)
    return (bool(all(flags)) if flags else None), len(flags)


def bar_a(rows):
    ok, n = _all_or_none(in_range(r['ratio_fd'], .9, 1.1) for r in rows if r['count_fd'])
    return {'pass': ok, 'counting_rungs': n, 'rule': 'eps_FD/pred_FD in [0.9,1.1] on every counting rung'}


def bar_b(rows):
    p1, n1 = _all_or_none(in_range(r['ratio_adj'], .5, 2) for r in rows if r['count_adj'] and r['tau_multiple'] >= 2)
    p2, n2 = _all_or_none(bool(r['eps_adj_over_eps_fd'] <= .5) for r in rows
                          if r['count_adj'] and r['tau_multiple'] >= 4)
    parts = [p for p in (p1, p2) if p is not None]
    ok = None if not parts else bool(all(parts))
    return {'pass': ok, 'value_type_pass': p1, 'value_type_rungs': n1, 'vs_fd_pass': p2, 'vs_fd_rungs': n2,
            'rule': 'eps_adj/pred_adj in [0.5,2] on counting rungs T/tau>=2 and eps_adj/eps_FD<=0.5 on counting '
                    'rungs T/tau>=4 (counting = count_adj)'}


def bar_c(rows):
    ok, n = _all_or_none(in_range(r['ratio_d'], .5, 2) for r in rows if r['count_d'] and r['tau_multiple'] >= 2)
    return {'pass': ok, 'counting_rungs': n, 'rule': 'd/pred_d in [0.5,2] on counting rungs T/tau>=2'}


def fd_law_followed(rows):
    """Falsifier part 1 for one board: eps_adj/((1+x_f)e^{-x_f}) in [0.9,1.1] on counting rungs T/tau>=3."""
    ok, n = _all_or_none(in_range(r['adj_over_fd_law'], .9, 1.1) for r in rows
                         if r['count_adj'] and r['tau_multiple'] >= 3)
    return {'followed': ok, 'counting_rungs': n}


def falsifier(per_board):
    """per_board: {label: {'B': bar_b dict or None, 'fd_law': fd_law_followed dict or None}} for the lossless boards."""
    law = [v['fd_law']['followed'] for v in per_board.values() if v.get('fd_law')]
    bs = [v['B']['pass'] for v in per_board.values() if v.get('B')]
    any_law = any(x is True for x in law)
    b_fail_both = len(bs) == 2 and all(x is False for x in bs)
    return {'eps_adj_follows_fd_law_on_a_board': any_law, 'B_fails_on_both_boards': b_fail_both,
            'falsified': bool(any_law or b_fail_both), 'boards_evaluated': sorted(per_board)}


def g0(g_adj_inf, g_inf, g_fd_h, g_fd_h3):
    adj = rel_err(g_adj_inf, g_inf)
    noise = rel_err(g_fd_h3, g_fd_h)
    return {'adjoint_vs_fd_full_record': adj, 'fd_noise_h_vs_h3': noise, 'adjoint_within_1pct': bool(adj <= .01),
            'noise_within_1pct': bool(noise <= .01), 'pass': bool(adj <= .01 and noise <= .01)}


def bar_l1(peak_meas, peak_pred, off_meas, off_pred):
    peak_rel = abs(peak_meas / peak_pred - 1)
    off_abs = abs(off_meas - off_pred)
    return {'peak_measured_ratio': peak_meas, 'peak_predicted_ratio': peak_pred, 'peak_rel_dev': peak_rel,
            'peak_within_5pct': bool(peak_rel <= .05), 'peak_pred_differs_from_1_by_gt_50pct': bool(abs(peak_pred - 1) > .5),
            'off_measured_ratio': off_meas, 'off_predicted_ratio': off_pred, 'off_abs_dev': off_abs,
            'off_rel_dev': abs(off_meas / off_pred - 1), 'off_within_2e-3_abs': bool(off_abs <= 2e-3),
            'pass': bool(peak_rel <= .05 and abs(peak_pred - 1) > .5 and off_abs <= 2e-3),
            'law_falsified_by_L1': bool(peak_rel > .05)}


def bar_l2(rows):
    """rows: list of dicts with law, plain, inv_a_minus_1 (one per frequency)."""
    per = []
    for r in rows:
        per.append({'freq_label': r['freq_label'], 'law': r['law'], 'plain': r['plain'], 'inv_a_minus_1': r['inv_a_minus_1'],
                    'law_within_1pct': bool(r['law'] <= .01), 'plain_ge_3pct': bool(r['plain'] >= .03),
                    'inv_a_minus_1_within_10pct_of_0.05': bool(abs(r['inv_a_minus_1'] / .05 - 1) <= .1)})
    ok = bool(per) and all(p['law_within_1pct'] and p['plain_ge_3pct'] and p['inv_a_minus_1_within_10pct_of_0.05']
                           for p in per)
    return {'per_frequency': per, 'pass': bool(ok),
            'law_falsified_by_L2': bool(any(p['plain'] <= .01 for p in per))}


# ------------------------------------------------------------------------------------------------------- output
def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, complex):
        return {'re': clean(obj.real), 'im': clean(obj.imag)}
    if isinstance(obj, Path):
        return str(obj)
    return obj


VERSIONS = {}


def write_json(path, rec):
    path.write_text(json.dumps(clean(dict(VERSIONS, **rec)), indent=2, allow_nan=False, ensure_ascii=False) + '\n')


def write_csv(path, rows):
    if not rows:
        return
    flat = []
    for r in rows:
        f = {}
        for k, v in r.items():
            if isinstance(v, complex):
                f[k + '_re'], f[k + '_im'] = v.real, v.imag
            elif isinstance(v, (dict, list, tuple)):
                f[k] = json.dumps(clean(v), ensure_ascii=False)
            else:
                f[k] = v
        flat.append(f)
    rows = flat
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([clean(r) for r in rows])


def log(tag, rec):
    print(json.dumps(clean({'tag': tag, **rec}), ensure_ascii=False), flush=True)


# ---------------------------------------------------------------------------------------------- Meep (lazy)
def _meep():
    import meep as mp
    import meep.adjoint as mpa
    return mp, mpa


def build(spec, theta):
    """Simulation and DesignRegion for a board spec at theta (all weights tied)."""
    mp, mpa = _meep()
    f0 = f0_closed()
    cond = 2 * np.pi * f0 / spec['q']
    background = mp.Medium(epsilon=EPS, D_conductivity=cond)
    if spec['block'] == 'lossless':
        lo, hi = mp.Medium(epsilon=EPS), mp.Medium(epsilon=EPS_HI)
    elif spec['block'] == 'background':
        lo, hi = mp.Medium(epsilon=EPS, D_conductivity=cond), mp.Medium(epsilon=EPS_HI, D_conductivity=cond)
    elif spec['block'] == 'sigma':
        s = spec['sigma_D']
        lo, hi = mp.Medium(epsilon=EPS, D_conductivity=s), mp.Medium(epsilon=EPS_HI, D_conductivity=s)
    else:
        raise ValueError(spec['block'])
    grid = mp.MaterialGrid(mp.Vector3(*GRID), lo, hi, grid_type='U_MEAN', do_averaging=False)
    region = mpa.DesignRegion(grid, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(*BLOCK)))
    grid.update_weights(np.full(NW, theta))
    sim = mp.Simulation(cell_size=mp.Vector3(*CELL), resolution=RES, default_material=background,
                        geometry=[mp.Block(center=region.center, size=region.size, material=grid)],
                        sources=[mp.Source(mp.GaussianSource(f0, fwidth=.3 * f0), component=mp.Ez,
                                           center=mp.Vector3(*SRC))],
                        eps_averaging=False, dimensions=2)
    return sim, region


def describe_src(src):
    """Timing of a Meep SourceTime object, read from its attributes (recorded as found, never assumed)."""
    d = {'type': type(src).__name__}
    for attr in ('frequency', 'width', 'start_time', 'cutoff', 'is_integrated'):
        if hasattr(src, attr):
            v = getattr(src, attr)
            d[attr] = bool(v) if isinstance(v, bool) else float(v)
    try:
        d['swig_last_time'] = float(src.swigobj.last_time())
    except Exception as exc:  # recorded, not fatal
        d['swig_last_time_error'] = repr(exc)
    if all(k in d for k in ('width', 'start_time', 'cutoff')):
        d['fwidth_from_width'] = 1 / d['width']
        d['end_from_attributes'] = d['start_time'] + 2 * d['width'] * d['cutoff']
        d['centre'] = d['start_time'] + d['width'] * d['cutoff']
        d['centre_source'] = 'start_time + width*cutoff (source.py: end = start + 2*width*cutoff)'
    elif 'swig_last_time' in d:
        d['centre'] = d['swig_last_time'] / 2
        d['centre_source'] = 'swig last_time / 2 (attributes unreadable)'
    return d


def task_harminv(spec, theta, run_after_sources):
    mp, _ = _meep()
    mp.verbosity(0)
    start = time.monotonic()
    sim, _ = build(spec, theta)
    f0 = f0_closed()
    har = mp.Harminv(mp.Ez, mp.Vector3(*MON), f0, .35 * f0)
    sim.run(mp.after_sources(har), until_after_sources=run_after_sources)
    
    modes = [{'freq': float(np.real(m.freq)), 'decay': float(np.real(m.decay)), 'Q': float(np.real(m.Q)),
              'amp_abs': float(abs(m.amp)), 'err': float(abs(m.err))} for m in har.modes]
    passive = [m for m in modes if m['freq'] > 0 and m['decay'] < 0]
    rec = {'board': spec['label'], 'theta': theta, 'run_after_sources': run_after_sources,
           'end_time': float(sim.meep_time()), 'source_end': float(sim.fields.last_source_time()), 'modes': modes,
           'wall_s': None}
    if not passive:
        sim.reset_meep()
        raise RuntimeError(f'Harminv found no passive pole (board {spec["label"]}, theta {theta}): {modes}')
    # take the strongest passive mode, not the one nearest f0; record both.
    m = max(passive, key=lambda x: x['amp_abs'])
    rec['nearest_f0_mode'] = min(passive, key=lambda x: abs(x['freq'] - f0))
    rec.update(freq=m['freq'], decay=m['decay'], Q=m['Q'], err=m['err'], tau=-1 / (2 * np.pi * m['decay']))
    rec['wall_s'] = time.monotonic() - start
    sim.reset_meep()
    return rec


def _objectives(names):
    from autograd import numpy as npa
    table = {'re': lambda e: npa.real(npa.sum(e)), 'im': lambda e: npa.imag(npa.sum(e)),
             'abs2': lambda e: npa.sum(npa.abs(e) ** 2)}
    return [table[n] for n in names]


def task_opt(spec, theta, freq, objectives, gradient, T=None, decay_by=DECAY_MAIN, sample=False):
    """One OptimizationProblem call: forward (complex E at MON) and optionally one adjoint pass per objective."""
    mp, mpa = _meep()
    mp.verbosity(0)
    start = time.monotonic()
    sim, region = build(spec, theta)
    field = mpa.FourierFields(sim, mp.Volume(center=mp.Vector3(*MON), size=mp.Vector3()), mp.Ez)
    passes, samples = [], []

    def recorder(s, todo):
        if todo == 'finish':
            passes.append({'end': float(s.meep_time()), 'source_end': float(s.fields.last_source_time())})

    def sampler(s):
        samples.append((s.meep_time(), s.get_field_point(mp.Ez, mp.Vector3(*MON))))

    # Meep normalises the adjoint source over [0, forward end); keep decay-stopped runs past the adjoint
    # pulse (about 5.2e3 Meep units) so that normalisation is complete. Capped runs start at T >= tau, well past it.
    kwargs = dict(decay_by=decay_by, minimum_run_time=MIN_DECAY_RUN)
    if T is not None:
        kwargs = dict(decay_by=DECAY_CAPPED, minimum_run_time=T, maximum_run_time=T)
    steps = [recorder] + ([mp.at_every(1, sampler)] if sample else [])
    opt = mpa.OptimizationProblem(simulation=sim, objective_functions=_objectives(objectives), objective_arguments=[field],
                                  design_regions=[region], frequencies=[freq], step_funcs=steps, **kwargs)
    vals, _ = opt([np.full(NW, theta)], need_gradient=False)
    raw = np.asarray(opt.results_list[0])
    if raw.size != 1:
        raise RuntimeError(f'FourierFields result has {raw.size} entries, expected 1 (shape {raw.shape})')
    e = complex(raw.ravel()[0])
    vals = list(vals) if len(objectives) > 1 else [vals]
    expect = {'re': e.real, 'im': e.imag, 'abs2': abs(e) ** 2}
    for n, v in zip(objectives, vals):
        np.testing.assert_allclose(float(np.asarray(v).squeeze()), expect[n], rtol=1e-10, atol=1e-300)
    rec = {'board': spec['label'], 'theta': theta, 'freq': freq, 'objectives': list(objectives), 'requested_T': T,
           'decay_by': kwargs['decay_by'], 'E_re': e.real, 'E_im': e.imag, 'results_shape': list(raw.shape),
           'forward_end': float(sim.meep_time()), 'forward_source_end': float(sim.fields.last_source_time()),
           'forward_source': describe_src(sim.sources[0].src), 'forward_pass_record': passes[0] if passes else None,
           'J': {n: float(np.asarray(v).squeeze()) for n, v in zip(objectives, vals)}}
    if sample:
        tr = np.asarray(samples, complex)
        energy = abs(tr[:, 1]) ** 2
        if len(tr) < 2 or not np.all(np.isfinite(energy)) or energy.max() <= 0:
            raise RuntimeError('nonfinite/empty/unexcited reference monitor')
        late = tr[:, 0].real >= tr[-1, 0].real - max(5 / freq, 1)
        rec['late_energy_over_peak'] = float(energy[late].max() / energy.max())
        if T is None and rec['late_energy_over_peak'] >= LATE_ENERGY_LIMIT:
            raise RuntimeError(f'reference energy guard: {rec["late_energy_over_peak"]} >= {LATE_ENERGY_LIMIT}')
    if gradient:
        opt.step_funcs = [recorder]
        _, g = opt(need_value=False, need_gradient=True)
        glist = list(g) if len(objectives) > 1 else [g]
        if len(glist) != len(objectives):
            raise RuntimeError(f'{len(glist)} gradients for {len(objectives)} objectives')
        rec['gradient_shapes'] = [list(np.shape(x)) for x in glist]
        for gi in glist:
            if np.size(gi) != NW:
                raise RuntimeError(f'gradient size {np.size(gi)} != {NW} weights')
        rec['grad_sum'] = {n: float(np.asarray(x).sum()) for n, x in zip(objectives, glist)}
        rec['adjoint_end_last_pass'] = float(sim.meep_time())
        rec['adjoint_source_end_last_pass'] = float(sim.fields.last_source_time())
        rec['adjoint_pass_records'] = passes[1:]
        rec['pass_record_count'] = len(passes)
        rec['pass_record_count_expected'] = 1 + len(objectives)
        adj = []
        for ar, lst in enumerate(getattr(opt, 'adjoint_sources', []) or []):
            for k, s in enumerate(lst):
                d = {'objective': objectives[ar], 'index': k, 'source_type': type(s).__name__}
                src = getattr(s, 'src', None)
                d.update(describe_src(src) if src is not None else {'src_unreadable': True})
                adj.append(d)
        rec['adjoint_sources'] = adj
    rec['wall_s'] = time.monotonic() - start
    sim.reset_meep()
    return rec


def source_audit():
    """Runtime-argument and multiple-objective checks on the installed Meep source (as xm_meep.source_audit, extended)."""
    _, mpa = _meep()
    source = inspect.getsourcefile(mpa.OptimizationProblem)
    signature = str(inspect.signature(mpa.OptimizationProblem))
    for arg in ('decay_by', 'minimum_run_time', 'maximum_run_time', 'step_funcs'):
        if arg not in signature:
            raise RuntimeError(f'missing runtime argument {arg}')
    records = []
    for name in ('forward_run', 'prepare_adjoint_run', 'adjoint_run', 'calculate_gradient'):
        body, line = inspect.getsourcelines(getattr(mpa.OptimizationProblem, name))
        records.append({'method': name, 'file': source, 'line': line, 'source': ''.join(body)})
    text = {r['method']: r['source'] for r in records}
    for name in ('forward_run', 'adjoint_run'):
        for arg in ('decay_by', 'minimum_run_time', 'maximum_run_time', 'step_funcs'):
            if arg not in text[name]:
                raise RuntimeError(f'{name} does not use {arg}')
    checks = {'adjoint_run_loops_over_objectives': 'for ar in range(len(self.objective_functions))' in text['adjoint_run'],
              'adjoint_sources_per_objective': 'self.adjoint_sources[ar]' in text['prepare_adjoint_run'],
              'gradient_list_per_objective': 'for ar in range(len(self.objective_functions))' in text['calculate_gradient']}
    if not all(checks.values()):
        raise RuntimeError(f'multiple-objective path differs from Meep 1.34.0 as read: {checks}')
    profile = {}
    try:
        from meep.adjoint import objective as objmod
        body, line = inspect.getsourcelines(objmod.ObjectiveQuantity._create_time_profile)
        profile = {'file': inspect.getsourcefile(objmod), 'line': line, 'source': ''.join(body)}
        body, line = inspect.getsourcelines(objmod.FourierFields.place_adjoint_source)
        profile['place_adjoint_source'] = {'line': line, 'source': ''.join(body)}
    except Exception as exc:
        profile = {'error': repr(exc)}
    return {'signature': signature, 'methods': records, 'multiple_objective_checks': checks,
            'adjoint_time_profile_source': profile}


# ------------------------------------------------------------------------------------------------- orchestration
class Runner:
    def __init__(self, pool, out):
        self.pool, self.out = pool, out
        self.ladder_rows = []
        self.bars = { 'boards': {}}
        self.state = {}

    def submit(self, fn, **kw):
        return self.pool.submit(fn, **kw)

    def pole_and_h(self, spec, rec, path):
        tau_est = spec['q'] / (np.pi * f0_closed())
        run = HARMINV_TAU_MULT * tau_est
        futs = {th: self.submit(task_harminv, spec=spec, theta=th, run_after_sources=run)
                for th in (THETA, THETA - SLOPE_DTHETA, THETA + SLOPE_DTHETA)}
        res = {th: f.result() for th, f in futs.items()}
        pole = res[THETA]
        rec['tau_estimate_from_q'] = tau_est
        rec['reference_pole'] = pole
        rec['slope_poles'] = {'minus': res[THETA - SLOPE_DTHETA], 'plus': res[THETA + SLOPE_DTHETA]}
        f_r, tau = pole['freq'], pole['tau']
        alpha = 1 / tau
        dwdth = 2 * np.pi * (res[THETA + SLOPE_DTHETA]['freq'] - res[THETA - SLOPE_DTHETA]['freq']) / (2 * SLOPE_DTHETA)
        h, ratio, ok = select_h(dwdth, alpha)
        rec['h_selection'] = {'domega_dtheta': dwdth, 'alpha': alpha, 'candidates': H_CANDIDATES,
                              'ratios': {str(c): abs(dwdth) * c / alpha for c in H_CANDIDATES}, 'h': h,
                              'ratio_at_h': ratio, 'rule_satisfied': ok, 'limit': H_RATIO_LIMIT}
        rec['f_r'], rec['tau'], rec['alpha'] = f_r, tau, alpha
        rec['f_r_hz'] = f_r * C0 / UNIT
        write_json(path, rec)
        log('pole', {'board': spec['label'], 'f_r': f_r, 'tau': tau, 'Q': pole['Q'], 'h': h, 'h_rule_ok': ok})
        return f_r, tau, alpha, h

    # -------------------------------------------------------------- lossless ladder boards
    def lossless_board(self, spec):
        label = spec['label']
        path = self.out / f'board_{label}.json'
        rec = {'board': label, 'q_d': spec['q'], 'block': 'lossless (eps 2.2, eps 3.0)', 'resolution_per_mm': RES,
               'theta': THETA}
        f_r, tau, alpha, h = self.pole_and_h(spec, rec, path)
        if spec['q'] == 1000:
            self.state['q1000_lossless_f_r'] = f_r
        obj = ('re', 'im')
        F = dict(spec=spec, freq=f_r, objectives=obj)
        fut = {'ref11': self.submit(task_opt, theta=THETA, gradient=True, decay_by=DECAY_MAIN, sample=True, **F),
               'ref13': self.submit(task_opt, theta=THETA, gradient=True, decay_by=DECAY_FLOOR, **F)}
        for tag, hh, dec in (('h11', h, DECAY_MAIN), ('h3_11', h / 3, DECAY_MAIN), ('h13', h, DECAY_FLOOR)):
            for sgn, name in ((1, 'p'), (-1, 'm')):
                fut[f'{tag}{name}'] = self.submit(task_opt, theta=THETA + sgn * hh, gradient=False, decay_by=dec, **F)
        r = {k: f.result() for k, f in fut.items()}
        E = lambda x: complex(x['E_re'], x['E_im'])
        G = lambda x: x['grad_sum']['re'] + 1j * x['grad_sum']['im']
        e11, e13 = E(r['ref11']), E(r['ref13'])
        g_inf = central_fd(E(r['h11p']), E(r['h11m']), h)
        g_fd_h3 = central_fd(E(r['h3_11p']), E(r['h3_11m']), h / 3)
        g_fd13 = central_fd(E(r['h13p']), E(r['h13m']), h)
        gadj11, gadj13 = G(r['ref11']), G(r['ref13'])
        rec['references'] = r
        rec['E_inf'], rec['g_inf_FD'], rec['g_adj_inf'] = e11, g_inf, gadj11
        rec['noise_check'] = {'g_FD_h': g_inf, 'g_FD_h_over_3': g_fd_h3, 'rel_diff': rel_err(g_fd_h3, g_inf),
                              'within_1pct': bool(rel_err(g_fd_h3, g_inf) <= .01)}
        floors = {'v': rel_err(e13, e11), 'fd': rel_err(g_fd13, g_inf), 'adj': rel_err(gadj13, g_inf),
                  'd': rel_err(gadj13, g_fd13, g_inf)}
        rec['floors'] = dict(floors, definition='the four quantities with the 1e-13 runs in place of the capped runs, '
                             'references 1e-11 (eps_adj floor therefore includes the full-record adjoint-FD difference)')
        rec['floors_like_with_like'] = {'adj': rel_err(gadj13, gadj11, g_inf),
                                        'd': rel_err(gadj13 - g_fd13, gadj11 - g_inf, g_inf),
                                        'note': 'recorded only; not used for counting'}
        rec['source_timing_reference'] = {'forward': r['ref11']['forward_source'],
                                          'adjoint': r['ref11'].get('adjoint_sources'),
                                          'pass_records': [r['ref11']['forward_pass_record']] + r['ref11']['adjoint_pass_records']}
        G0 = g0(gadj11, g_inf, g_inf, g_fd_h3)
        rec['G0'] = dict(G0)
        self.bars['boards'][label] = {'G0': rec['G0']}
        write_json(path, rec)
        log('G0', {'board': label, **G0})
        if not G0['pass']:
            rec['G0']['note'] = 'Meep adjoint and FD disagree at full record on this structure (or FD noise > 1 %); ladder skipped'
            write_json(path, rec)
            self.write_bars()
            return
        futs = []
        for mult in RUNGS:
            T = mult * tau
            futs.append((mult, T, self.submit(task_opt, theta=THETA, gradient=True, T=T, **F),
                         self.submit(task_opt, theta=THETA + h, gradient=False, T=T, **F),
                         self.submit(task_opt, theta=THETA - h, gradient=False, T=T, **F)))
        rows = []
        for mult, T, fa, fp, fm in futs:
            ra, rp, rm = fa.result(), fp.result(), fm.result()
            row = self.ladder_row(spec, mult, T, tau, h, ra, rp, rm, e11, g_inf, floors)
            rows.append(row)
            self.ladder_rows.append(row)
            write_csv(self.out / 'ladder.csv', self.ladder_rows)
            log('rung', row)
        rec['rung_runs_wall_s'] = sum(rw['wall_s_total'] for rw in rows)
        A, B, C, law = bar_a(rows), bar_b(rows), bar_c(rows), fd_law_followed(rows)
        self.bars['boards'][label].update(A=A, B=B, C=C, fd_law=law)
        rec['bars'] = {'A': A, 'B': B, 'C': C, 'fd_law': law}
        write_json(path, rec)
        self.plot(spec, rows, floors, tau, h)
        self.write_bars()

    def ladder_row(self, spec, mult, T, tau, h, ra, rp, rm, e_inf, g_inf, floors):
        e_t = complex(ra['E_re'], ra['E_im'])
        g_adj = ra['grad_sum']['re'] + 1j * ra['grad_sum']['im']
        g_fd = central_fd(complex(rp['E_re'], rp['E_im']), complex(rm['E_re'], rm['E_im']), h)
        fwd = ra['forward_source']
        adj = {d['objective']: d for d in ra.get('adjoint_sources', [])}
        passes = ra['adjoint_pass_records']
        t_f, t_f_how = fwd.get('centre'), fwd.get('centre_source')
        if t_f is None:
            t_f, t_f_how = ra['forward_source_end'] / 2, 'forward last_source_time / 2 (source object unreadable)'
        t_a = adj.get('re', {}).get('centre')
        t_a_how = adj.get('re', {}).get('centre_source')
        if t_a is None:
            src_end = passes[0]['source_end'] if passes else ra['adjoint_source_end_last_pass']
            t_a, t_a_how = src_end / 2, 'adjoint last_source_time / 2 (source object unreadable)'
        T_f = ra['forward_end']
        T_a_re = passes[0]['end'] if len(passes) >= 1 else ra['adjoint_end_last_pass']
        T_a_im = passes[1]['end'] if len(passes) >= 2 else ra['adjoint_end_last_pass']
        x_f, x_a = (T_f - t_f) / tau, (T_a_re - t_a) / tau
        q = ladder_quantities(e_t, g_adj, g_fd, e_inf, g_inf, x_f, x_a)
        row = {'board': spec['label'], 'q_d': spec['q'], 'tau_multiple': mult, 'T_requested': T, 'tau': tau, 'h': h,
               'T_f': T_f, 'T_a_re': T_a_re, 'T_a_im': T_a_im, 'T_a_re_im_equal': bool(abs(T_a_re - T_a_im) < 1e-9),
               'T_fd_plus': rp['forward_end'], 'T_fd_minus': rm['forward_end'], 't_f': t_f, 't_a': t_a,
               't_f_source': t_f_how, 't_a_source': t_a_how, 'x_f': x_f, 'x_a': x_a,
               'forward_source_end': ra['forward_source_end'],
               'adjoint_source_end_re': passes[0]['source_end'] if passes else None,
               'adjoint_source_end_im': passes[1]['source_end'] if len(passes) > 1 else None,
               'E_re': e_t.real, 'E_im': e_t.imag, 'g_adj_re': g_adj.real, 'g_adj_im': g_adj.imag,
               'g_fd_re': g_fd.real, 'g_fd_im': g_fd.imag, **q,
               'floor_v': floors['v'], 'floor_fd': floors['fd'], 'floor_adj': floors['adj'], 'floor_d': floors['d'],
               **count_flags(q, floors), 'wall_s_total': ra['wall_s'] + rp['wall_s'] + rm['wall_s'],
               'meep_version': VERSIONS.get('meep_version'), 'numpy_version': VERSIONS.get('numpy_version')}
        return row

    def plot(self, spec, rows, floors, tau, h):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size': 12})
        x = [r['tau_multiple'] for r in rows]
        fig, ax = plt.subplots(figsize=(7.5, 5.2), layout='constrained')
        spec_lines = (('eps_v', 'pred_v', 'v', 'C0', 'o', 'field value $\\epsilon_v$'),
                      ('eps_fd', 'pred_fd', 'fd', 'C1', 's', 'FD gradient $\\epsilon_{FD}$'),
                      ('eps_adj', 'pred_adj', 'adj', 'C2', '^', 'adjoint gradient $\\epsilon_{adj}$'),
                      ('d', 'pred_d', 'd', 'C3', 'D', 'adjoint − FD $d$'))
        for meas, pred, fk, color, marker, name in spec_lines:
            ax.semilogy(x, [max(r[meas], 1e-30) for r in rows], marker, color=color, ls='none', ms=7, label=name + ' measured')
            ax.semilogy(x, [r[pred] for r in rows], '-', color=color, lw=1.5, label=name + ' predicted')
            if floors[fk] > 0:
                ax.axhline(10 * floors[fk], color=color, ls=':', lw=1.2)
        ax.set_xlabel(f'record length T / τ  (τ = {tau:.4g} Meep time units = {tau * UNIT / C0 * 1e6:.4g} µs)')
        ax.set_ylabel('relative error (dimensionless)')
        ax.set_title(f'Meep, lossless block, background Q_d = {spec["q"]}, f_r at θ = 0.5, h = {h:g}\n'
                     'dotted: 10 × reference floor (same colour)', fontsize=11)
        ax.grid(alpha=.25, which='both')
        ax.legend(fontsize=8.5, ncol=2, loc='lower left')
        fig.savefig(self.out / f'{spec["label"]}_ladder.png', dpi=160, metadata={k: str(v) for k, v in VERSIONS.items()})
        plt.close(fig)

    
    def sigma_for_L2(self):
        f_r0 = self.state.get('q1000_lossless_f_r')
        how = 'f_r of the lossless q1000 board at theta 0.5 (this run)'
        if f_r0 is None:
            pole = self.submit(task_harminv, spec=LOSSLESS_BOARDS[0], theta=THETA,
                               run_after_sources=HARMINV_TAU_MULT * 1000 / (np.pi * f0_closed())).result()
            f_r0, how = pole['freq'], 'own Harminv of the lossless q1000 structure at theta 0.5 (q1000 board unavailable)'
        return LOSS_TANGENT_L2 * 2 * np.pi * f_r0, f_r0, how

    def lossy_board(self, spec):
        label = spec['label']
        path = self.out / f'board_{label}.json'
        rec = {'board': label, 'q_d': spec['q'], 'resolution_per_mm': RES, 'theta': THETA,
               'decay_by': DECAY_MAIN, 'truncation': 'none (full record)'}
        f0 = f0_closed()
        if spec['block'] == 'sigma':
            sigma, f_r0, how = self.sigma_for_L2()
            spec = dict(spec, sigma_D=sigma)
            rec['sigma_D'] = {'value': sigma, 'omega_r_used': 2 * np.pi * f_r0, 'f_r_used': f_r0, 'how': how,
                              'loss_tangent_declared': LOSS_TANGENT_L2}
            rec['block'] = f'eps 2.2 / 3.0 with D_conductivity {sigma:.6g} (loss tangent 0.05 at omega_r used)'
        else:
            sigma = 2 * np.pi * f0 / spec['q']
            rec['block'] = f'eps 2.2 / 3.0 with background D_conductivity {sigma:.6g}'
        rec['sigma_block'] = sigma
        write_json(path, rec)
        f_r, tau, alpha, h = self.pole_and_h(spec, rec, path)
        if spec['block'] == 'sigma':
            rec['sigma_D']['loss_tangent_at_own_f_r'] = sigma / (2 * np.pi * f_r)
        f_off = f_r + alpha / (2 * np.pi)
        plan = ({'peak': ('re', 'im', 'abs2'), 'off': ('abs2',)} if label == 'L1'
                else {'peak': ('re', 'im'), 'off': ('re', 'im')})
        freqs = {'peak': f_r, 'off': f_off}
        fut = {}
        for fl, obj in plan.items():
            F = dict(spec=spec, freq=freqs[fl], objectives=obj, decay_by=DECAY_MAIN)
            fut[fl, 'ref'] = self.submit(task_opt, theta=THETA, gradient=True, sample=True, **F)
            for tag, hh in (('h', h), ('h3', h / 3)):
                fut[fl, tag + 'p'] = self.submit(task_opt, theta=THETA + hh, gradient=False, **F)
                fut[fl, tag + 'm'] = self.submit(task_opt, theta=THETA - hh, gradient=False, **F)
        r = {k: f.result() for k, f in fut.items()}
        rec['runs'] = {f'{k[0]}_{k[1]}': v for k, v in r.items()}
        E = lambda x: complex(x['E_re'], x['E_im'])
        results, rows = {}, []
        for fl, obj in plan.items():
            ref = r[fl, 'ref']
            e = E(ref)
            de = central_fd(E(r[fl, 'hp']), E(r[fl, 'hm']), h)
            de3 = central_fd(E(r[fl, 'h3p']), E(r[fl, 'h3m']), h / 3)
            omega = 2 * np.pi * freqs[fl]
            a = a_factor(sigma, omega)
            res = {'freq_label': fl, 'freq': freqs[fl], 'freq_hz': freqs[fl] * C0 / UNIT, 'h': h, 'E': e, 'dE_FD': de,
                   'dE_FD_h_over_3': de3, 'noise_rel_diff': rel_err(de3, de), 'noise_within_1pct': bool(rel_err(de3, de) <= .01),
                   'a': a, 'inv_a_minus_1': float(abs(1 / a - 1)),
                   'adjoint_sources': ref.get('adjoint_sources'), 'late_energy_over_peak': ref.get('late_energy_over_peak')}
            if 're' in obj:
                g = ref['grad_sum']['re'] + 1j * ref['grad_sum']['im']
                res.update(g_adj_complex=g, law=law_check(g, de, a), plain=plain_check(g, de),
                           g_adj_over_g_fd=complex(g) / complex(de), predicted_g_adj_over_g_fd=1 / a)
            if 'abs2' in obj:
                gadj2 = ref['grad_sum']['abs2']
                gfd2 = (abs(E(r[fl, 'hp'])) ** 2 - abs(E(r[fl, 'hm'])) ** 2) / (2 * h)
                res.update(g_adj_abs2=gadj2, g_fd_abs2=gfd2, measured_abs2_ratio=gadj2 / gfd2,
                           predicted_abs2_ratio=pred_abs2_ratio(e, de, a),
                           fd_abs2_from_dE=2 * (np.conj(e) * de).real)
                if 're' in obj:
                    res['adjoint_abs2_from_complex_adjoint'] = 2 * (np.conj(e) * res['g_adj_complex']).real
            results[fl] = res
            rows.append(res)
        rec['results'] = results
        if label == 'L1':
            bar = bar_l1(results['peak']['measured_abs2_ratio'], results['peak']['predicted_abs2_ratio'],
                         results['off']['measured_abs2_ratio'], results['off']['predicted_abs2_ratio'])
            bar['note'] = 'off-peak "within 2e-3 of the predicted" read as absolute difference of ratios; relative also recorded'
        else:
            bar = bar_l2(rows)
        bar['noise_checks_within_1pct'] = {fl: results[fl]['noise_within_1pct'] for fl in results}
        bar['h_rule_satisfied'] = rec['h_selection']['rule_satisfied']
        bar['pass_with_checks'] = bool(bar['pass'] and all(bar['noise_checks_within_1pct'].values())
                                       and bar['h_rule_satisfied'])
        
        rec['bar'] = bar
        self.bars['boards'][label] = bar
        write_json(path, rec)
        write_csv(self.out / f'lossy_{label}.csv',
                  [{'board': label, **{k: v for k, v in x.items() if k != 'adjoint_sources'}} for x in rows])
        log('lossy', {'board': label, 'bar': bar})
        self.write_bars()

    def write_bars(self):
        lossless = {k: v for k, v in self.bars['boards'].items() if k.startswith('q') and 'B' in v}
        self.bars['falsifier_sec_ix'] = dict(falsifier(lossless),
                                             note='evaluated over the lossless boards that reached the ladder')
        l1, l2 = self.bars['boards'].get('L1'), self.bars['boards'].get('L2')
        self.bars['falsifier_lossy_law'] = {'L1_peak_outside_5pct': None if l1 is None else l1.get('law_falsified_by_L1'),
                                            'L2_ratio_within_1pct_of_1': None if l2 is None else l2.get('law_falsified_by_L2')}
        write_json(self.out / 'bars.json', self.bars)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parallel', type=int, default=8)
    p.add_argument('--boards', default='q1000,q3000,L1,L2')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mp, _ = _meep()
    VERSIONS.update(meep_version=mp.__version__, numpy_version=np.__version__)
    print(json.dumps(VERSIONS), flush=True)
    if mp.__version__ != MEEP_REQUIRED or np.__version__ != NUMPY_REQUIRED:
        raise RuntimeError(f'version gate: need meep {MEEP_REQUIRED}, numpy {NUMPY_REQUIRED}; have {VERSIONS}')
    started = time.time()
    meta = {'args': vars(a), 'started_unix': started, 'rungs': RUNGS, 'h_candidates': H_CANDIDATES,
            'source_audit': source_audit(), 'board_status': {}}
    write_json(a.out / 'run_meta.json', meta)
    wanted = a.boards.split(',')
    # the long q3000 board last, so an overrun cannot cost L1/L2.
    order = [(LOSSLESS_BOARDS[0], 'lossless'), (L1_BOARD, 'lossy'), (L2_BOARD, 'lossy'), (LOSSLESS_BOARDS[1], 'lossless')]
    with ProcessPoolExecutor(max_workers=a.parallel, mp_context=multiprocessing.get_context('spawn')) as pool:
        runner = Runner(pool, a.out)
        for spec, kind in order:
            if spec['label'] not in wanted:
                continue
            t0 = time.monotonic()
            try:
                (runner.lossless_board if kind == 'lossless' else runner.lossy_board)(spec)
                meta['board_status'][spec['label']] = {'status': 'done', 'wall_s': time.monotonic() - t0}
            except Exception as exc:
                tb = traceback.format_exc()
                print(tb, file=sys.stderr, flush=True)
                meta['board_status'][spec['label']] = {'status': 'failed', 'error': repr(exc), 'traceback': tb,
                                                       'wall_s': time.monotonic() - t0}
                runner.bars['boards'].setdefault(spec['label'], {})['error'] = repr(exc)
                runner.write_bars()
            write_json(a.out / 'run_meta.json', meta)
    meta['finished_unix'] = time.time()
    meta['wall_s'] = meta['finished_unix'] - started
    meta['peak_memory_bytes_parent'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    meta['peak_memory_bytes_children'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    write_json(a.out / 'run_meta.json', meta)
    failed = [k for k, v in meta['board_status'].items() if v['status'] != 'done']
    if failed:
        print(f'boards failed: {failed}', file=sys.stderr, flush=True)
        sys.exit(3)


if __name__ == '__main__':
    main()
