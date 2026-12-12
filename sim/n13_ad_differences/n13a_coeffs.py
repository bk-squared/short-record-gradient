'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n13a-coeffs-revision-1'])

import argparse
from collections import namedtuple
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

EPS_0 = 8.8541878128e-12
EPS_FILL = float(np.float32(2.2))
DELTA = 2.0**-22
FREQUENCY = 6084571923.519347
ALPHA = 3803806.910433805
QD = 8402.165
TIMES = np.array([1., 1.5, 2., 3., 4., 5., 6.])
RFX_SHA = 'fdcbad700baeea99edefbf48a7af62006ca5c38e'
SCENE_SHA = _public_input('n13a-coeffs-revision-1')
GATE_KEYS = (
    'grid.type', 'grid.shape_nodes', 'grid.cells', 'grid.pads', 'grid.dx_m',
    'grid.dy_m', 'grid.dz_min_m', 'grid.dz_max_m', 'grid.dt_s',
    'port.position_index', 'port.predicted_cells', 'port.extent_m',
    'port.component', 'port.impedance_ohm', 'fill.realized.fill_index_span',
    'fill.realized.sigma_values_on_fill_S_per_m', 'fill.realized.eps_r_values_off_fill',
    'pulse.type', 'pulse.f0_hz', 'pulse.bandwidth', 'pulse.cutoff', 'pulse.tau_s',
    'pulse.t0_s', 'q_d', 'boundary', 'rfx_commit', 'scene_commit',
)


class Refused(RuntimeError):
    'Numerical simulation or post-processing.'


def parts(stamp):
    """Normalize native optional component stamps without changing their dtype."""
    if stamp is None:
        return (None, None, None)
    if isinstance(stamp, (tuple, list)) and len(stamp) == 3:
        return tuple(None if x is None else np.asarray(x) for x in stamp)
    raise Refused('lumped records must be native three-component records')


def edge_materials(eps_r, sigma, sigma_lumped=None, eps_lumped=None):
    """Replicate K1's nonperiodic, pairwise four-cell mean and own-edge stamps."""
    def average(array, stamps):
        volume = np.asarray(array)
        total = None
        for value in stamps:
            if value is not None:
                total = value if total is None else total + value
        if total is not None:
            volume = volume - total
        result = []
        for component in range(3):
            a, b = [axis for axis in range(3) if axis != component]
            def back(x, axis):
                indices = np.maximum(np.arange(x.shape[axis]) - 1, 0)
                return np.take(x, indices, axis=axis)
            one, two = back(volume, a), back(volume, b)
            diagonal = back(one, b)
            mean = ((volume + one) + (two + diagonal)) * np.asarray(.25, volume.dtype)
            result.append(mean if stamps[component] is None else mean + stamps[component])
        return tuple(result)
    return average(eps_r, parts(eps_lumped)), average(sigma, parts(sigma_lumped))


def update_coeffs(eps_r, sigma, dt):
    """Replicate weak Python constants and the passed dt's strong/weak dtype."""
    eps = eps_r * np.asarray(EPS_0, dtype=eps_r.dtype)
    dt_dtype = sigma.dtype if type(dt) is float else np.result_type(sigma.dtype, np.asarray(dt).dtype)
    loss = sigma.astype(dt_dtype) * np.asarray(dt, dtype=dt_dtype)
    loss = loss / (np.asarray(2., eps.dtype) * eps)
    one = np.asarray(1., loss.dtype)
    ca = (one - loss) / (one + loss)
    numerator_dtype = eps.dtype if type(dt) is float else np.result_type(eps.dtype, np.asarray(dt).dtype)
    cb = (np.asarray(dt, numerator_dtype) / eps.astype(numerator_dtype)) / (one + loss)
    return ca, cb


def replica(eps_r, sigma, dt, sigma_lumped=None, eps_lumped=None):
    """Return Ca/Cb and edge materials using the independent NumPy chain."""
    eps, sig = edge_materials(eps_r, sigma, sigma_lumped, eps_lumped)
    pairs = [update_coeffs(e, s, dt) for e, s in zip(eps, sig)]
    return (tuple(x[0] for x in pairs), tuple(x[1] for x in pairs)), (eps, sig)


def bit_equal(left, right):
    """Compare dtype, shape and every coefficient bit, including signed zero."""
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def get_key(value, key):
    """Read a required dotted build key, refusing missing evidence."""
    for part in key.split('.'):
        value = value[part]
    return value


def build_gate(actual, reference, epsilon):
    """Apply K5 exactly, including the per-run fill value."""
    mismatches = [key for key in GATE_KEYS if get_key(actual, key) != get_key(reference, key)]
    if get_key(actual, 'fill.realized.eps_r_values_on_fill') != [epsilon]:
        mismatches.append('fill.realized.eps_r_values_on_fill')
    if mismatches:
        raise Refused('K5 build mismatch: ' + ', '.join(mismatches))


K1B_CLASS_RULE = ('n13_k1_diag.classify: four incident unstamped cells agree, else mixed; '
                  "own component's nonzero sigma or epsilon lumped stamp is lumped_port; "
                  'fill epsilon belongs to this build')


def k1b_entries_gate(entries):
    'Numerical simulation or post-processing.'
    if not isinstance(entries, list):
        raise Refused('K1-B item 3: missing coefficient difference list')
    for entry in entries:
        ulp = entry.get('ulp')
        if type(ulp) is not int or ulp < 1 or ulp > 1 or entry.get('class') != 'lumped_port':
            raise Refused(f'K1-B item 3: forbidden coefficient differences: {entries}')


def k1b_decision(actual, cpu, copied, eps, sig, sig_l, eps_l, epsilon, cpu_device, pec_sigma):
    """Judge six finite float32 arrays, preserving every GPU/CPU differing bit."""
    from n13_k1_diag import bits, classify, ulps
    for name, arrays in (('GPU', actual), ('CPU chain', cpu), ('replica', copied)):
        if len(arrays) != 2 or any(len(family) != 3 for family in arrays):
            raise Refused(f'K1-B items 2-3: {name} requires six arrays')
        for family in arrays:
            for value in family:
                if value.dtype != np.dtype('float32') or not np.all(np.isfinite(value)):
                    raise Refused(f'K1-B items 2-3: {name} requires finite float32')
    labels = classify(eps, sig, sig_l, eps_l, epsilon, pec_sigma)
    entries = []
    for family, name in enumerate(('Ca', 'Cb')):
        for axis in range(3):
            gpu, native_cpu, independent = actual[family][axis], cpu[family][axis], copied[family][axis]
            if not bit_equal(independent, native_cpu):
                raise Refused(f'K1 bit mismatch (CPU chain): family={name}, axis={axis}')
            if gpu.shape != native_cpu.shape or gpu.shape != labels[axis].shape:
                raise Refused(f'K1-B item 3: coefficient shapes differ: family={name}, axis={axis}')
            gpu_bits, cpu_bits = bits(gpu), bits(native_cpu)
            distance = ulps(gpu, native_cpu)
            for row in np.argwhere(gpu_bits != cpu_bits):
                index = tuple(int(x) for x in row)
                entries.append(dict(family=name, axis=axis, index=list(index),
                                    **{'class': str(labels[axis][index])},
                                    gpu_bits=f'0x{int(gpu_bits[index]):08x}',
                                    cpu_bits=f'0x{int(cpu_bits[index]):08x}',
                                    ulp=int(distance[index])))
    k1b_entries_gate(entries)
    return dict(differences=entries, cpu_device=cpu_device, class_rule=K1B_CLASS_RULE)


def build_scene(arm, epsilon):
    'Numerical simulation or post-processing.'
    if arm not in ('A', 'A32', 'B'):
        raise Refused('unknown build arm')
    import jax
    import rfx
    import rfx.simulation as simulation
    import rfx.runners.nonuniform as nonuniform
    import e4_scene as es
    import h_smoke as hs
    if os.environ.get('RFX_SOURCE_SHA') != RFX_SHA or os.environ.get('ACC_SOURCE_SHA') != SCENE_SHA:
        raise Refused('pinned source provenance required')
    if jax.__version__ != '0.10.2':
        raise Refused('requires JAX 0.10.2')
    if epsilon != float(np.float32(epsilon)) or not math.isfinite(epsilon):
        raise Refused('fill permittivity must be an exact finite float32 value')
    jax.config.update('jax_enable_x64', arm == 'A')
    nominal_sigma = (1 / QD) * 2 * math.pi * 9.5e9 * EPS_0 * 2.2
    constructor = rfx.Simulation
    captured = {}

    class Captured(Exception):
        """Terminate native setup before the solver can take a step."""

    def construct(*args, **kwargs):
        if arm in ('A', 'A32'):
            kwargs.pop('dz_profile', None)
        return constructor(*args, **kwargs)

    def capture(grid, materials, *args, **kwargs):
        captured.update(grid=grid, materials=materials, kwargs=kwargs)
        raise Captured

    with ExitStack() as stack:
        stack.enter_context(patch.object(rfx, 'Simulation', construct))
        stack.enter_context(patch.object(es, 'EPS_R_FILL', epsilon))
        stack.enter_context(patch.object(es, 'DX_M', .5e-3))
        stack.enter_context(patch.object(es, 'sigma_fill', lambda q: nominal_sigma))
        sim, info = hs.build(('n8', (6., 7.5, 0.), .5), QD,
                             precision='float64' if arm == 'A' else 'float32')
        stack.enter_context(patch.object(simulation, 'run', capture))
        stack.enter_context(patch.object(nonuniform, 'run_nonuniform', capture))
        try:
            sim.run(n_steps=1, compute_s_params=False, report_every=None)
        except Captured:
            pass
        else:
            raise Refused('native solver capture not reached')
    grid, materials, kwargs = captured['grid'], captured['materials'], captured['kwargs']
    from rfx.core.yee import e_component_coeffs
    from rfx.boundaries.pec import apply_pec_faces, resolve_wall_faces
    from types import SimpleNamespace
    import jax.numpy as jnp
    actual = tuple(tuple(np.asarray(v) for v in family) for family in e_component_coeffs(materials, grid.dt))
    eps, sig = np.asarray(materials.eps_r), np.asarray(materials.sigma)
    sig_l, eps_l = parts(materials.sigma_lumped), parts(materials.eps_r_lumped)
    effective_dt = (grid.dt if type(grid.dt) is float else np.asarray(jnp.asarray(grid.dt)))
    copied, edge = replica(eps, sig, effective_dt, sig_l, eps_l)
    if arm == 'B':
        from n13_k1_diag import cpu_comparison, coeffs as diagnostic_coeffs
        try:
            cpu, cpu_device = cpu_comparison(dict(materials=materials, dt=grid.dt), strict=True)
        except diagnostic_coeffs.Refused as error:
            raise Refused(str(error)) from error
        from rfx.api._spec import MATERIAL_LIBRARY
        k1b = k1b_decision(actual, cpu, copied, eps, sig, sig_l, eps_l, epsilon,
                            cpu_device, MATERIAL_LIBRARY['pec']['sigma'])
    else:
        for family in range(2):
            for axis in range(3):
                if not bit_equal(actual[family][axis], copied[family][axis]):
                    raise Refused(f'K1 bit mismatch: family={family}, axis={axis}, '
                                  f'native_dtype={actual[family][axis].dtype}, '
                                  f'replica_dtype={copied[family][axis].dtype}')
    cast = lambda values: tuple(None if x is None else x.astype(np.float64) for x in values)
    intended, ideal_edge = replica(eps.astype(np.float64), sig.astype(np.float64),
                                  np.float64(grid.dt), cast(sig_l), cast(eps_l))
    shape = eps.shape
    ones = np.ones(shape, np.float32)
    wall_grid = (grid if arm in ('A', 'A32') else SimpleNamespace(
        pec_faces=set(kwargs.get('pec_faces') or ()),
        pmc_faces=set(kwargs.get('pmc_faces') or ())))
    faces, _ = resolve_wall_faces(wall_grid, (False, False, False), kwargs.get('pec_axes'))
    state = namedtuple('ElectricState', 'ex ey ez')(*(jnp.asarray(ones) for _ in range(3)))
    zeroed = apply_pec_faces(state, faces)
    masks = kwargs.get('pec_edge_masks')
    active = []
    for axis, name in enumerate(('ex', 'ey', 'ez')):
        live = np.asarray(getattr(zeroed, name)) != 0
        if masks is not None:
            live &= ~np.asarray(masks[axis], dtype=bool)
        active.append(live)
    fill = np.zeros(shape, bool)
    fill[:-1, :-1, :-1] = True
    if not np.all(eps[fill] == epsilon):
        raise Refused('K9 material array does not hold requested fill value')
    info = deepcopy(info)
    g = info['grid']
    g.update(type=type(grid).__name__, shape_nodes=list(shape), cells=[v - 1 for v in shape],
             dt_s=float(grid.dt), dx_m=float(grid.dx), dy_m=float(getattr(grid, 'dy', grid.dx)),
             dz_min_m=float(np.min(getattr(grid, 'dz', grid.dx))),
             dz_max_m=float(np.max(getattr(grid, 'dz', grid.dx))))
    info.update(rfx_commit=RFX_SHA, scene_commit=SCENE_SHA, arm=arm,
                time_steps_executed=0, dt_operand_type=type(grid.dt).__name__,
                dt_effective_dtype=str(jnp.asarray(grid.dt).dtype),
                device_name=jax.local_devices()[0].device_kind,
                coefficient_dtypes=[[str(x.dtype) for x in family] for family in actual])
    if arm == 'B':
        info.update(k1b=k1b, k1b_replica_equals_cpu_chain=True)
    else:
        info['coefficient_replica_bit_equal'] = True
    info['fill']['realized']['eps_r_values_on_fill'] = [float(x) for x in np.unique(eps[fill])]
    info['fill']['realized']['eps_r_values_off_fill'] = [float(x) for x in np.unique(eps[~fill])]
    return dict(build=info, actual=actual, intended=intended, active=tuple(active),
                edge=edge, ideal_edge=ideal_edge, grid_dt=grid.dt, fill=fill,
                eps_r=eps, sigma=sig, sigma_lumped=sig_l, eps_lumped=eps_l)


def class_table(snapshot):
    """Partition all live and PEC-held edges by distinct realized Ca/Cb pairs."""
    groups = {}
    for axis in range(3):
        ca, cb = snapshot['actual'][0][axis], snapshot['actual'][1][axis]
        for held in (False, True):
            selected = snapshot['active'][axis] != held
            for index in zip(*np.where(selected)):
                key = (held, float(ca[index]), float(cb[index]))
                groups.setdefault(key, []).append((axis, *(int(x) for x in index)))
    live = [(key, sites) for key, sites in groups.items() if not key[0]]
    if not live:
        raise Refused('empty K3 edge set')
    fill_key = max(live, key=lambda row: len(row[1]))[0]
    rows = []
    for number, (key, sites) in enumerate(groups.items()):
        rows.append(dict(id=number, held_by_pec=key[0], fill=key == fill_key,
                         count=len(sites), sites=sites, nominal=[key[1], key[2]]))
    return rows


def sample_classes(snapshot, classes):
    """Read every class on the same physical edges, refusing class splitting."""
    values = []
    for row in classes:
        real, ideal = [], []
        for family in range(2):
            observed = [snapshot['actual'][family][a][i, j, k] for a, i, j, k in row['sites']]
            intended = [snapshot['intended'][family][a][i, j, k] for a, i, j, k in row['sites']]
            if any(not bit_equal(np.asarray(x), np.asarray(observed[0])) for x in observed):
                raise Refused('nominal class splits at perturbed fill')
            if any(x != intended[0] for x in intended):
                raise Refused('intended coefficient is not constant in class')
            real.append(float(observed[0]))
            ideal.append(float(intended[0]))
        values.append(dict(real=real, ideal=ideal))
    return values


def half_steps(cb0, cb_plus, cb_minus, dpdq):
    """Q1 realized logarithmic half-steps and C2's v."""
    hp = math.log(cb0 / cb_plus) * dpdq
    hm = math.log(cb_minus / cb0) * dpdq
    return dict(h_plus=hp, h_minus=hm, h=(hp + hm) / 2, v=hp * hm)


def three_point(s0, sp, sm, hp, hm):
    """Q1 derivative of the interpolating parabola at the nominal point."""
    return (hm**2 * (sp - s0) - hp**2 * (sm - s0)) / (hp * hm * (hp + hm))


def richardson(g1, g2, v1, v2):
    """C2 extrapolation in the product of unequal half-steps."""
    return (v2 * g1 - v1 * g2) / (v2 - v1)


def mismatch_terms(changes1, changes2, fill_index, include_fill_ca):
    """C3's four cases; return per-coefficient diagnostics and per-step sums."""
    tables, totals = [], [0., 0.]
    fill_eta = []
    for changes in (changes1, changes2):
        realized, intended = changes[fill_index][1]
        if intended == 0:
            raise Refused('undefined fill Cb eta')
        eta = realized / intended - 1
        if not math.isfinite(eta) or 1 + eta <= 0:
            raise Refused('nonpositive or nonfinite fill change ratio')
        fill_eta.append(eta)
    for index in range(len(changes1)):
        for family in range(2):
            if index == fill_index and (family == 1 or not include_fill_ca):
                continue
            pairs = [changes1[index][family], changes2[index][family]]
            excluded = all(real == 0 and ideal != 0 for real, ideal in pairs)
            terms = []
            for step, (real, ideal) in enumerate(pairs):
                if ideal == 0:
                    if real != 0:
                        raise Refused('zero intended change with nonzero realized change')
                    eta, mismatch, case = None, 0., 'both_zero'
                elif excluded:
                    eta, mismatch, case = -1., None, 'excluded_both_steps'
                else:
                    eta = real / ideal - 1
                    mismatch = abs((eta - fill_eta[step]) / (1 + fill_eta[step]))
                    case = 'ratio'
                if mismatch is not None:
                    if not math.isfinite(mismatch):
                        raise Refused('nonfinite mismatch')
                    totals[step] += mismatch
                terms.append(dict(realized_change=real, intended_change=ideal,
                                  eta=eta, mismatch=mismatch, case=case))
            tables.append(dict(class_index=index, coefficient=('Ca', 'Cb')[family], steps=terms))
    return dict(eta_fill=fill_eta, terms=tables, m=totals)


def model(p, dt, alpha=ALPHA, frequency=FREQUENCY):
    """K8 exact finite geometric sums and analytic derivative of the real pole pair."""
    n = np.floor(TIMES / alpha / dt + .5).astype(np.int64)
    omega, omega_p = 2 * np.pi * frequency, 2 * np.pi * frequency * np.exp(-p / 2)
    s, g = np.zeros(len(n), complex), np.zeros(len(n), complex)
    for sign in (1, -1):
        a = (-alpha + 1j * (sign * omega_p - omega)) * dt
        denominator = np.expm1(a)
        total = np.expm1(n * a) / denominator
        weighted = (n * np.exp(n * a) * denominator - np.exp(a) * np.expm1(n * a)) / denominator**2
        s += dt * total
        g += dt**2 * (-.5j * sign * omega_p) * weighted
    return s, g


def model_error(steps, dt):
    """C5 maximum relative R12 residual on K4's seven short cuts."""
    s0, derivative = model(0., dt)
    estimates = []
    for step in steps[:2]:
        hp, hm = step['h_plus'], step['h_minus']
        estimates.append(three_point(s0, model(hp, dt)[0], model(-hm, dt)[0], hp, hm))
    r12 = richardson(*estimates, steps[0]['v'], steps[1]['v'])
    return float(np.max(abs(r12 - derivative) / abs(derivative)))


def probe_error(probe, steps):
    """C6/K4 probe score from normalized S at amplitudes 1 and 1.1 and nominal AD.

    Inputs are complex arrays of length eight in K4 order including 16tau.
    S is already the amplitude-normalized wire S, not raw port voltage.
    """
    s1, s11, gad = [np.asarray(probe[key], complex) for key in ('s1', 's11', 'g_ad')]
    if any(x.shape != (8,) for x in (s1, s11, gad)):
        raise Refused('probe arrays must follow the eight K4 cuts')
    if np.any(abs(s1[:7]) == 0) or np.any(abs(gad[:7]) == 0):
        raise Refused('undefined probe normalization')
    eps_s = np.maximum.accumulate(abs(s11 - s1))[:7] / abs(s1[:7])
    errors = [eps_s * abs(s1[:7]) / (step['h'] * abs(gad[:7])) for step in steps[:2]]
    v1, v2 = steps[0]['v'], steps[1]['v']
    score = float(np.max((v2 * errors[0] + v1 * errors[1]) / (v2 - v1)))
    return dict(epsilon_S=eps_s.tolist(), e_r=[x.tolist() for x in errors], E_r_probe=score)


def candidate(k1, classes, nominal, samples, dpdq, dt, ca_dtype, arm, probe=None):
    """Form all three step readouts, C2-C5/K2-K3 gates, and Q3/C6 score."""
    result = dict(k1=k1, eligible=False, rejection=None)
    try:
        fill = next(i for i, row in enumerate(classes) if row['fill'])
        live = [i for i, row in enumerate(classes) if not row['held_by_pec']]
        fill_live = live.index(fill)
        steps, changes = [], []
        ca0, cb0 = nominal[fill]['real']
        for k in (k1, 2 * k1, 4 * k1):
            plus, minus = samples[k], samples[-k]
            step = half_steps(cb0, plus[fill]['real'][1], minus[fill]['real'][1], dpdq)
            step.update(k=k, epsilon_plus=EPS_FILL + k * DELTA, epsilon_minus=EPS_FILL - k * DELTA,
                        fill_Ca=[minus[fill]['real'][0], ca0, plus[fill]['real'][0]])
            step['Ca_constant'] = len(set(step['fill_Ca'])) == 1
            step_changes = []
            for i in live:
                step_changes.append([(plus[i]['real'][c] - minus[i]['real'][c],
                                      plus[i]['ideal'][c] - minus[i]['ideal'][c]) for c in range(2)])
            step['class_changes'] = step_changes
            step['eta_by_class'] = [[None if intended == 0 else real / intended - 1
                                     for real, intended in pair] for pair in step_changes]
            steps.append(step)
            changes.append(step_changes)
        result['steps'] = steps
        if any(not math.isfinite(s[key]) or s[key] <= 0 for s in steps for key in ('h_plus', 'h_minus', 'v')):
            raise Refused('C2 nonpositive or nonfinite half-step')
        if not steps[0]['v'] < steps[1]['v'] < steps[2]['v']:
            raise Refused('C2 unordered v')
        if ca_dtype == 'float32' and not all(s['Ca_constant'] for s in steps[:2]):
            raise Refused('C4 fill Ca changes at k1 or k2')
        terms = mismatch_terms(changes[0], changes[1], fill_live, ca_dtype == 'float64')
        for term in terms['terms']:
            class_index = live[term['class_index']]
            term['class_id'] = classes[class_index].get('id', class_index)
        result.update(terms)
        v1, v2 = steps[0]['v'], steps[1]['v']
        result['M'] = (v2 * terms['m'][0] + v1 * terms['m'][1]) / (v2 - v1)
        result['E_s'] = model_error(steps, dt)
        result['inverse_Qd'] = 9.5e9 / (QD * FREQUENCY)
        if arm == 'B':
            if probe is None:
                raise Refused('C6 arm B requires nominal/probe inputs before selection')
            result['probe'] = probe_error(probe, steps)
        result['P'] = result['E_s'] + result['M'] + result['inverse_Qd'] + result.get('probe', {}).get('E_r_probe', 0.)
        if not math.isfinite(result['P']):
            raise Refused('C3 nonfinite score')
        result['eligible'] = True
    except (Refused, ValueError, ZeroDivisionError, OverflowError) as exc:
        result['rejection'] = str(exc)
    return result


def choose(candidates):
    """Q3: lowest finite P among eligible candidates, exact ties to smaller k1."""
    eligible = [x for x in candidates if x['eligible'] and math.isfinite(x['P'])]
    if not eligible:
        raise Refused('empty eligible set: stop arm and report candidate table')
    return min(eligible, key=lambda x: (x['P'], x['k1']))


def prepare(arm, reference, probe=None):
    """Build and audit every required epsilon, retaining only per-class readouts."""
    nominal_snapshot = build_scene(arm, EPS_FILL)
    if arm == 'B':
        build_gate(nominal_snapshot['build'], reference, EPS_FILL)
    else:
        g, r = nominal_snapshot['build']['grid'], reference['grid']
        if g['cells'] != r['cells'] or nominal_snapshot['build']['port']['predicted_cells'] != reference['port']['predicted_cells']:
            raise Refused('A3 cell counts or port edges differ')
        for key in ('dx_m', 'dy_m', 'dz_min_m', 'dz_max_m'):
            if abs(g[key] / r[key] - 1) > 1e-7:
                raise Refused('K6 spacing differs: ' + key)
    classes = class_table(nominal_snapshot)
    nominal = sample_classes(nominal_snapshot, classes)
    if arm == 'B' and probe is not None:
        if probe.get('device_name') != nominal_snapshot['build']['device_name']:
            raise Refused('C6 probe and coefficient build device classes differ')
    fill_index = next(i for i, row in enumerate(classes) if row['fill'])
    axis, i, j, k = classes[fill_index]['sites'][0]
    eps, sigma = (float(x[axis][i, j, k]) for x in nominal_snapshot['ideal_edge'])
    dt = nominal_snapshot['build']['grid']['dt_s']
    dpdq = 1 + sigma * dt / (2 * eps * EPS_0)
    for axis in range(3):
        bulk = nominal_snapshot['active'][axis].copy()
        bulk[-1, :, :] = bulk[:, -1, :] = bulk[:, :, -1] = False
        stamp = nominal_snapshot['edge'][1][axis]
        bulk &= stamp == sigma
        for family in range(2):
            if np.any(nominal_snapshot['actual'][family][axis][bulk] != nominal[fill_index]['real'][family]):
                raise Refused('Q2 bulk fill has more than one coefficient pair')
    samples, builds = {}, {}
    magnitudes = sorted({mult * value for value in range(16, 513) for mult in (1, 2, 4)})
    for magnitude in magnitudes:
        for signed in (magnitude, -magnitude):
            epsilon = EPS_FILL + signed * DELTA
            snapshot = build_scene(arm, epsilon)
            if arm == 'B':
                build_gate(snapshot['build'], reference, epsilon)
            if any(not np.array_equal(a, b) for a, b in zip(snapshot['active'], nominal_snapshot['active'])):
                raise Refused('edge set changed under epsilon perturbation')
            samples[signed] = sample_classes(snapshot, classes)
            builds[str(signed)] = snapshot['build']
    ca_dtypes = set(nominal_snapshot['build']['coefficient_dtypes'][0])
    if len(ca_dtypes) != 1 or not ca_dtypes <= {'float32', 'float64'}:
        raise Refused('unsupported or mixed Ca dtypes')
    ca_dtype = next(iter(ca_dtypes))
    candidates = [candidate(value, classes, nominal, samples, dpdq, dt, ca_dtype, arm, probe)
                  for value in range(16, 513)]
    report = dict(arm=arm, build=nominal_snapshot['build'], classes=classes, nominal=nominal,
                  dpdq=dpdq, perturbed_builds=builds, candidates=candidates, chosen=None)
    try:
        report['chosen'] = choose(candidates)['k1']
    except Refused as exc:
        report['stop'] = str(exc)
    return report


def json_safe(value):
    """Preserve rejected nonfinite diagnostics as null in strict JSON."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    """Write build/class/candidate evidence; refuse B selection without fresh probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    parser.add_argument('--n8-build', type=Path, required=True)
    parser.add_argument('--probe', type=Path)
    parser.add_argument('--epsilon', type=float)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.n8_build.read_text())
    probe = None
    if args.probe:
        raw = json.loads(args.probe.read_text())
        probe = {key: [complex(*x) for x in raw[key]] for key in ('s1', 's11', 'g_ad')}
        if raw['alpha_T'] != [1., 1.5, 2., 3., 4., 5., 6., 16.]:
            raise Refused('probe cuts differ from K4')
        if args.arm == 'B':
            for key in ('nominal_build', 'probe_build'):
                build_gate(raw[key], reference, EPS_FILL)
            if raw['nominal_build']['device_name'] != raw['probe_build']['device_name']:
                raise Refused('C6 nominal/probe device classes differ')
            probe['device_name'] = raw['nominal_build']['device_name']
            if raw['nominal_amplitude'] != 1. or raw['probe_amplitude'] != 1.1:
                raise Refused('C6 probe amplitudes differ')
    if args.epsilon is not None:
        snapshot = build_scene(args.arm, args.epsilon)
        if args.arm == 'B':
            build_gate(snapshot['build'], reference, args.epsilon)
        report = dict(build=snapshot['build'], classes=class_table(snapshot))
    else:
        try:
            report = prepare(args.arm, reference, probe)
        except Refused as exc:
            report = dict(arm=args.arm, chosen=None, stop=str(exc))
    args.out.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    print('N13_COEFFICIENTS', json.dumps(dict(arm=args.arm, chosen=report.get('chosen'), stop=report.get('stop'))))
    if report.get('stop'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
