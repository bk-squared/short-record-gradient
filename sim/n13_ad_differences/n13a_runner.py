'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
from unittest.mock import patch

import numpy as np
import n13a_coeffs as coeffs

END_S = 4.20631236e-6
CUTS = (1., 1.5, 2., 3., 4., 5., 6., 16.)
Refused = coeffs.Refused


def request(arm, kind, k=None, sign=None):
    'Numerical simulation or post-processing.'
    if kind not in ('ident', 'nominal', 'nominal-tangent', 'probe', 'diff'):
        raise Refused('unknown run kind')
    if arm not in ('A', 'A32', 'B'):
        raise Refused('unknown run arm')
    if ((arm == 'A32' and kind not in ('ident', 'nominal')) or
            (kind == 'nominal' and arm != 'A32') or (kind == 'ident' and arm == 'B')):
        raise Refused('undeclared arm/run kind')
    if kind == 'diff':
        if k is None or not 16 <= k <= 2048 or sign not in ('+', '-'):
            raise Refused('diff needs integer k in [16,2048] and sign +|-')
        epsilon = coeffs.EPS_FILL + (1 if sign == '+' else -1) * k * coeffs.DELTA
    else:
        if k is not None or sign is not None:
            raise Refused('k and sign are only for diff')
        epsilon = coeffs.EPS_FILL
    return dict(arm=arm, kind=kind, k=k, sign=sign, epsilon=epsilon,
                amplitude=1.1 if kind == 'probe' else 1., sigma='nominal',
                lane='graded' if arm == 'B' else 'uniform',
                precision='float64' if arm == 'A' else 'float32',
                tangent=kind in ('nominal-tangent', 'probe'),
                duration_s=48e-9 if kind == 'ident' else END_S)


def twin_coefficient_gate(snapshot):
    """Refuse before stepping unless six float32 arrays and bulk Ca match R3."""
    from n13a_ca_readout import edge_masks
    expected = np.float32(float.fromhex('0x1.ffff1ep-1'))
    report = {}
    if len(snapshot['actual']) != 2 or any(len(family) != 3 for family in snapshot['actual']):
        raise Refused('A32 requires six Ca/Cb arrays')
    for family, arrays in zip(('Ca', 'Cb'), snapshot['actual']):
        for name, array in zip(('ex', 'ey', 'ez'), arrays):
            if array.dtype != np.float32:
                raise Refused(f'A32 {family}.{name} dtype={array.dtype}, expected float32')
    for axis, name in enumerate(('ex', 'ey', 'ez')):
        mask = edge_masks(snapshot['fill'], axis, snapshot['active'][axis],
                          snapshot['sigma_lumped'], snapshot['eps_lumped'])['interior_fill_bulk']
        values = np.unique(snapshot['actual'][0][axis][mask])
        observed = [float(value).hex() for value in values]
        if len(values) != 1 or values[0] != expected:
            raise Refused(f'A32 Ca.{name}.interior_fill_bulk={observed}, expected {float(expected).hex()}')
        report[name] = dict(count=int(mask.sum()), Ca=float(values[0]), float_hex=observed[0])
    return dict(passed=True, coefficient_dtypes=[['float32'] * 3] * 2,
                interior_fill_bulk=report, time_steps_executed=0)


def array_gate(epsilon_array, fill, epsilon):
    """Require the exact float32 build-time epsilon on every fill cell (K9)."""
    array, mask = np.asarray(epsilon_array), np.asarray(fill, bool)
    if array.dtype != np.float32 or array.shape != mask.shape or not np.any(mask):
        raise Refused('K9 requires float32 materials and a nonempty matching fill')
    if not np.all(array[mask] == epsilon):
        raise Refused('K9 material array differs from requested epsilon')


def build_gate(arm, build, reference, epsilon):
    """Apply K5 for B and A3(a)/K6 for A, recording dt without gating A's dt."""
    if arm == 'B':
        coeffs.build_gate(build, reference, epsilon)
    else:
        exact = ('grid.cells', 'port.predicted_cells', 'fill.realized.fill_index_span')
        for key in exact:
            if coeffs.get_key(build, key) != coeffs.get_key(reference, key):
                raise Refused('A3(a) mismatch: ' + key)
        for key in ('grid.dx_m', 'grid.dy_m', 'grid.dz_min_m', 'grid.dz_max_m'):
            value, old = coeffs.get_key(build, key), coeffs.get_key(reference, key)
            if not math.isfinite(value) or abs(value / old - 1) > 1e-7:
                raise Refused('K6 spacing mismatch: ' + key)
    return dict(actual=build, n8=reference,
                dt_relative=build['grid']['dt_s'] / reference['grid']['dt_s'] - 1)


def precision_gate(arm, fields, updates, records, coefficient_dtypes):
    """Audit field/update/record dtypes; K2 writes coefficients without rejecting them."""
    expected = 'float64' if arm == 'A' else 'float32'
    for label, inventory in (('fields', fields), ('updates', updates), ('records', records)):
        if not inventory or any(dtype != expected for dtype in inventory.values()):
            raise Refused('A3(b) ' + label + ' dtype mismatch: ' + str(inventory))
    return dict(fields=fields, updates=updates, records=records,
                coefficient_dtypes=coefficient_dtypes, passed=True)


def field_types(state):
    """Read actual field aval dtypes without converting a tracer to NumPy."""
    return {name: str(getattr(state, name).dtype) for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')}


@contextmanager
def native_guard(arm, reports, snapshot):
    """Inspect native setup and traced update outputs before a scan executes."""
    import rfx.simulation as uniform
    import rfx.nonuniform as graded
    import rfx.core.yee as yee
    original_setup = uniform._build_step_setup
    original_core = uniform.make_core_step
    original_nu = graded._build_nu_scan
    expected = 'float64' if arm == 'A' else 'float32'

    def check(state, label):
        inventory = field_types(state)
        if any(dtype != expected for dtype in inventory.values()):
            raise Refused('A3(b) ' + label + ': ' + str(inventory))
        reports[label] = inventory

    def setup(*args, **kwargs):
        result = original_setup(*args, **kwargs)
        check(result.carry_init['fdtd'], 'fields')
        return result

    def core(*args, **kwargs):
        step = original_core(*args, **kwargs)
        def checked(*values, **options):
            result = step(*values, **options)
            check(result[0]['fdtd'], 'updates')
            if str(result[1].dtype) != expected:
                raise Refused('A3(b) native probe dtype mismatch')
            reports['native_records'] = {'probes': str(result[1].dtype)}
            return result
        return checked

    def nu(*args, **kwargs):
        result = original_nu(*args, **kwargs)
        check(result.carry_init['fdtd'], 'fields')
        def wrap(step):
            def checked(*values):
                carry, probes = step(*values)
                check(carry['fdtd'], 'updates')
                if str(probes.dtype) != expected:
                    raise Refused('A3(b) native probe dtype mismatch')
                reports['native_records'] = {'probes': str(probes.dtype)}
                return carry, probes
            return checked
        return result._replace(step_fn=wrap(result.step_fn), step_fn_inv=wrap(result.step_fn_inv))

    def difference(original, label):
        def checked(field, *args, **kwargs):
            result = original(field, *args, **kwargs)
            inventory = {'input': str(field.dtype), 'output': str(result.dtype)}
            if any(dtype != expected for dtype in inventory.values()):
                raise Refused('A3(b) stencil arithmetic ' + label + ': ' + str(inventory))
            reports[label] = inventory
            return result
        return checked

    with ExitStack() as stack:
        if arm in ('A', 'A32'):
            for name in ('_diff_fwd_o', '_diff_bwd_o'):
                stack.enter_context(patch.object(yee, name, difference(getattr(yee, name), name)))
        stack.enter_context(patch.object(uniform, '_build_step_setup', setup))
        stack.enter_context(patch.object(uniform, 'make_core_step', core))
        stack.enter_context(patch.object(graded, '_build_nu_scan', nu))
        yield
    if not reports.get('fields') or not reports.get('updates'):
        raise Refused('native precision guard not reached')
    if arm in ('A', 'A32') and not all(reports.get(name) for name in ('_diff_fwd_o', '_diff_bwd_o')):
        raise Refused('A3(b) native update arithmetic audit not reached')
    reports['coefficient_dtypes'] = snapshot['build']['coefficient_dtypes']


class NativeSolver:
    'Numerical simulation or post-processing.'

    def build(self, spec):
        """Use the coefficient module's build and readout without changing it."""
        import jax
        import h_smoke as hs
        original = hs.build
        captured = []
        def retain(*args, **kwargs):
            sim, info = original(*args, **kwargs)
            captured.append((sim, info))
            return sim, info
        with patch.object(hs, 'build', retain):
            snapshot = coeffs.build_scene(spec['arm'], spec['epsilon'])
        if spec['arm'] == 'A32':
            snapshot['build']['twin_coefficient_gate'] = twin_coefficient_gate(snapshot)
        self.sim, self.info = captured[-1]
        self.snapshot = snapshot
        self.spec = spec
        device = jax.local_devices()[0]
        if device.platform != ('gpu' if spec['arm'] == 'B' else 'cpu'):
            raise Refused('arms A/A32 require CPU; arm B requires GPU')
        jax.config.update('jax_default_matmul_precision', 'default')
        if spec['amplitude'] != 1.:
            self.sim._ports = [replace(port, waveform=ScaledPulse(port.waveform, spec['amplitude']))
                               for port in self.sim._ports]
        if spec['arm'] in ('A', 'A32'):
            grid = self.sim._build_grid()
            materials = self.sim._assemble_materials(grid, sheet_specs=[], pec_sheets=[], pec_wires=[])[0]
            eps, sig = np.asarray(materials.eps_r), np.asarray(materials.sigma)
            fill = eps > 1. + 1e-6
        else:
            import e4_scene as es
            grid = self.sim._build_nonuniform_grid()
            eps, sig, fill, _ = es.fill_realized(self.sim, grid)
        array_gate(eps, fill, spec['epsilon'])
        self.base = eps, sig, fill
        return snapshot['build'], eps, fill

    def acquire(self, spec, steps):
        """JVP the eps-only observable, retaining native probe precision in raw arrays."""
        import jax
        import jax.numpy as jnp
        import e2_run
        import e4_run as er
        eps, sig, fill = (jnp.asarray(value) for value in self.base)
        metadata = []
        frequencies = np.array([coeffs.FREQUENCY], dtype=np.float64)
        if spec['arm'] == 'B':
            observed = e2_run.make_observables(self.sim, steps, frequencies, eps, sig, fill, 'eps', metadata)
        else:
            def observed(theta):
                override, _ = e2_run.overrides(eps, sig, fill, 'eps', jnp.exp(theta))
                result = self.sim.forward(eps_override=override, n_steps=steps, checkpoint=False,
                                          port_s11_freqs=frequencies)
                pm, _ = result.wire_port_sparams[0]
                metadata.append((pm, []))
                return (result.time_series,)
        native_readout = self.readout(observed)
        reports = {}
        with native_guard(spec['arm'], reports, self.snapshot):
            if spec['tangent']:
                primal, tangent = jax.block_until_ready(jax.jvp(observed, (jnp.float32(0),), (jnp.float32(1),)))
            else:
                primal, tangent = jax.block_until_ready(observed(jnp.float32(0))), None
        raw = np.asarray(primal[0])
        pm = (e2_run.port_meta(metadata[-1][0]) if spec['arm'] == 'B'
              else uniform_port_metadata(metadata[-1][0], self.sim._build_grid()))
        if [list(cell) for cell in pm['live']] != self.snapshot['build']['port']['predicted_cells']:
            raise Refused('acquisition live port edges differ from build')
        names = [channel['name'] for channel in self.info['channels']]
        arrays = dict(raw_y=raw, y=er._channels(raw, names, pm)[0])
        records = {'raw_y': str(raw.dtype)}
        if tangent is not None:
            raw_dy = np.asarray(tangent[0])
            arrays.update(raw_dy0=raw_dy, dy0=er._channels(raw_dy, names, pm)[0])
            records['raw_dy0'] = str(raw_dy.dtype)
        audit = precision_gate(spec['arm'], reports['fields'], reports['updates'], records,
                               self.snapshot['build']['coefficient_dtypes'])
        if spec['arm'] == 'A':
            for key in ('y', 'dy0'):
                if key in arrays and arrays[key].dtype != np.float64:
                    raise Refused('A3(b) mapped record dtype mismatch')
        return arrays, dict(precision_audit=audit, port_metadata=pm,
                            coefficient_classes=coeffs.class_table(self.snapshot),
                            native_readout=native_readout, native_precision_trace=reports)


    def readout(self, observed):
        """Read actual forward-path materials/coefficients at p=0 before any step.

        Abort at the native scan-setup entry, then restore it before the
        acquisition. This also covers the override and port-stamping path,
        which is distinct from the build-only sim.run capture.
        """
        import rfx.simulation as uniform
        import rfx.nonuniform as graded
        from rfx.core.yee import e_component_coeffs
        report = {}
        class Captured(Exception):
            """End a readout before native initialization or stepping."""

        def capture(grid, materials, *args, **kwargs):
            eps = np.asarray(materials.eps_r)
            array_gate(eps, self.base[2], self.spec['epsilon'])
            actual = tuple(tuple(np.asarray(v) for v in family)
                           for family in e_component_coeffs(materials, grid.dt))
            for family in range(2):
                for axis in range(3):
                    if not coeffs.bit_equal(actual[family][axis], self.snapshot['actual'][family][axis]):
                        raise Refused('native forward coefficients differ from build-time K1 readout')
            if float(grid.dt) != self.snapshot['build']['grid']['dt_s']:
                raise Refused('native forward dt differs from build-time readout')
            report.update(material_epsilon_dtype=str(eps.dtype),
                          coefficient_dtypes=[[str(v.dtype) for v in family] for family in actual],
                          coefficient_bit_equal_to_K1=True, time_steps_executed=0)
            raise Captured

        with ExitStack() as stack:
            stack.enter_context(patch.object(uniform, '_build_step_setup', capture))
            stack.enter_context(patch.object(graded, '_build_nu_scan', capture))
            try:
                import jax.numpy as jnp
                observed(jnp.float32(0))
            except Captured:
                pass
            else:
                raise Refused('forward-path coefficient capture not reached')
        return report


def uniform_port_metadata(meta, grid):
    'Numerical simulation or post-processing.'
    from rfx.sources.sources import port_d_parallel
    mid = (int(meta.mid_i), int(meta.mid_j), int(meta.mid_k))
    live = [tuple(int(v) for v in cell) for cell in meta.live_cells]
    return dict(mid=mid, component=meta.component, z0=float(meta.impedance),
                excite=bool(meta.excite), dual_x=float(grid.dx),
                dual_y=float(getattr(grid, 'dy', grid.dx)),
                dz_mid=float(port_d_parallel(grid, mid, meta.component)),
                live=live, d_par=[float(port_d_parallel(grid, cell, meta.component)) for cell in live])


class ScaledPulse:
    """Scale only the source amplitude while preserving the pulse's timing attributes."""

    def __init__(self, pulse, amplitude):
        self.pulse, self.amplitude = pulse, amplitude

    def __call__(self, t):
        return self.amplitude * self.pulse(t)

    def __getattr__(self, name):
        return getattr(self.pulse, name)


def run(spec, reference, solver, before_acquire=None):
    """Build and gate before requesting the exact step count from an injected solver."""
    build, eps, fill = solver.build(spec)
    if before_acquire is not None:
        before_acquire(dict(spec=spec, build=build, n8=reference, stage='built_before_gates'))
    gates = build_gate(spec['arm'], build, reference, spec['epsilon'])
    array_gate(eps, fill, spec['epsilon'])
    if spec.get('required_device_name') is not None and build['device_name'] != spec['required_device_name']:
        raise Refused('C6 difference device class differs from step-choice build')
    steps = math.ceil(spec['duration_s'] / build['grid']['dt_s'])
    if before_acquire is not None:
        before_acquire(dict(spec=spec, build=build, build_gate=gates, steps=steps))
    arrays, detail = solver.acquire(spec, steps)
    if arrays['y'].shape[0] != steps:
        raise Refused('record length differs from requested steps')
    return arrays, dict(spec=spec, build=build, build_gate=gates, steps=steps,
                        dt_s=build['grid']['dt_s'], **detail)


def relative(value, reference):
    """Return a finite relative discrepancy, refusing a zero comparator denominator."""
    if reference == 0 or not np.isfinite(reference) or not np.isfinite(value):
        raise Refused('undefined comparator relative difference')
    return float(abs((value - reference) / reference))


def comparator_values(pole, old_pole, s, old_s, g, old_g):
    """Apply only R3's frequency, Q and full-record S11 bars."""
    if not all(len(values) == 8 for values in (s, old_s, g, old_g)):
        raise Refused('R3 requires all eight cuts')
    def descriptive(a, b):
        return relative(a, b) if b != 0 and np.isfinite(a) and np.isfinite(b) else None
    result = dict(frequency_relative=relative(pole['f_hz'], old_pole['f_hz']),
                  Q_relative=relative(pole['Q'], old_pole['Q']),
                  S11_relative=relative(s[-1], old_s[-1]),
                  S11_relative_per_T=[descriptive(a, b) for a, b in zip(s, old_s)],
                  G_relative_per_T=[descriptive(a, b) for a, b in zip(g, old_g)])
    result['passed'] = (result['frequency_relative'] <= 1e-5 and
                        result['Q_relative'] <= 2.5e-4 and result['S11_relative'] <= 1e-3)
    return result


def spectra(path, dt, frequency, full=True):
    'Numerical simulation or post-processing.'
    from s11_analyse import dft, wire
    with np.load(path, allow_pickle=False) as saved:
        y, dy = saved['y'][:, :2], saved['dy0'][:, :2]
    cuts = [int(math.floor(x / coeffs.ALPHA / dt + .5)) for x in CUTS]
    if full:
        cuts[-1] = len(y)
    if min(cuts) < 1 or max(cuts) > len(y):
        raise Refused('comparator record does not reach every cut')
    freqs = np.array([frequency], dtype=np.float64)
    values = dft(y.astype(np.float64), dy.astype(np.float64), dt, freqs, set(cuts))
    pairs = [wire(*values[n], freqs, dt) for n in cuts]
    return [complex(pair[0][0]) for pair in pairs], [complex(pair[1][0]) for pair in pairs], cuts


def compare(ident, nominal, stored):
    """Read separate arm-A ident and nominal products against stored board-2 data."""
    identification = json.loads((ident / 'ident.json').read_text())
    metadata = json.loads((nominal / 'reference.json').read_text())
    if identification['spec']['arm'] != 'A' or identification['spec']['kind'] != 'ident':
        raise Refused('R3 requires arm A ident output')
    if metadata['spec']['arm'] != 'A' or metadata['spec']['kind'] != 'nominal-tangent':
        raise Refused('R3 requires arm A nominal-tangent output')
    plan = json.loads((stored / 'plan.json').read_text())
    pole, old = identification['identification']['selected'], plan['identification']['selected']
    if pole is None:
        raise Refused('R3 no TM110 identified')
    s, g, cuts = spectra(nominal / 'reference.npz', metadata['dt_s'], old['f_hz'])
    old_s, old_g, old_cuts = spectra(stored / 'reference.npz', plan['dt'], old['f_hz'])
    result = comparator_values(pole, old, s, old_s, g, old_g)
    result.update(alpha_T=list(CUTS), frequency_hz=old['f_hz'], cuts=cuts, stored_cuts=old_cuts,
                  S11=s, stored_S11=old_s, G=g, stored_G=old_g,
                  full_record_bar='S11 only; G and all shorter cuts descriptive')
    return result


def probe_inputs(nominal, probe, n8_record):
    """Write the fresh amplitude-normalized spectra accepted by n13a_coeffs.py."""
    first = json.loads((nominal / 'reference.json').read_text())
    second = json.loads((probe / 'reference.json').read_text())
    if first['spec']['kind'] != 'nominal-tangent' or second['spec']['kind'] != 'probe':
        raise Refused('probe inputs require nominal-tangent and probe records')
    if first['spec']['arm'] != second['spec']['arm']:
        raise Refused('probe arms differ')
    if first['build']['device_name'] != second['build']['device_name']:
        raise Refused('C6 nominal/probe device classes differ')
    s1, g, cuts = spectra(nominal / 'reference.npz', first['dt_s'], coeffs.FREQUENCY)
    s11, g11, probe_cuts = spectra(probe / 'reference.npz', second['dt_s'], coeffs.FREQUENCY)
    old = json.loads((n8_record / 'reference.json').read_text())
    old_s, old_g, old_cuts = spectra(n8_record / 'reference.npz', old['dt_s'], coeffs.FREQUENCY)
    def discrepancy(a, b):
        return [None if b[i] == 0 else float(max(abs(a[j] - b[j]) for j in range(i + 1)) / abs(b[i]))
                for i in range(8)]
    return dict(alpha_T=list(CUTS), s1=s1, s11=s11, g_ad=g, g_probe=g11,
                nominal_build=first['build'], probe_build=second['build'],
                nominal_amplitude=first['spec']['amplitude'], probe_amplitude=second['spec']['amplitude'],
                cuts=cuts, probe_cuts=probe_cuts, stored_cuts=old_cuts,
                stored_S11=old_s, stored_G=old_g,
                amplitude_rescaling_discrepancy_S=discrepancy(s11, s1),
                amplitude_rescaling_discrepancy_G=discrepancy(g11, g),
                description='amplitude-rescaling discrepancy in ' + first['spec']['precision'])


def encode(value):
    """Convert NumPy and complex evidence to strict JSON without hiding nonfinite values."""
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if isinstance(value, np.ndarray):
        return encode(value.tolist())
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, complex):
        return [value.real, value.imag]
    return value


def main():
    """Dispatch one acquisition per process, or the read-only comparator."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='kind', required=True)
    for kind in ('ident', 'nominal', 'nominal-tangent', 'probe', 'diff'):
        command = sub.add_parser(kind)
        command.add_argument('--arm', choices=('A', 'A32', 'B'), required=True)
        command.add_argument('--n8-build', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True)
        if kind == 'diff':
            command.add_argument('--k', type=int, required=True)
            command.add_argument('--sign', choices=('+', '-'), required=True)
            command.add_argument('--choice', type=Path, required=True)
    command = sub.add_parser('comparator')
    command.add_argument('--ident', type=Path, required=True)
    command.add_argument('--nominal', type=Path, required=True)
    command.add_argument('--stored', type=Path, required=True)
    command.add_argument('--out', type=Path, required=True)
    command = sub.add_parser('twin-comparator')
    for name in ('ident', 'nominal', 'stored', 'arm-a-ident', 'readout-a', 'readout-twin', 'out'):
        command.add_argument('--' + name, type=Path, required=True)
    command = sub.add_parser('probe-inputs')
    command.add_argument('--nominal', type=Path, required=True)
    command.add_argument('--probe', type=Path, required=True)
    command.add_argument('--n8-record', type=Path, required=True)
    command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.kind == 'twin-comparator':
        from n13a_twin import compare_twin
        result = compare_twin(args.ident, args.nominal, args.stored, args.arm_a_ident,
                              args.readout_a, args.readout_twin)
        with args.out.open('x') as stream:
            stream.write(json.dumps(encode(result), indent=2, allow_nan=False) + '\n')
        print('N13_TWIN_COMPARATOR_COMPLETE')
        if not result['passed']:
            raise SystemExit(2)
        return
    if args.kind == 'probe-inputs':
        result = probe_inputs(args.nominal, args.probe, args.n8_record)
        args.out.write_text(json.dumps(encode(result), indent=2, allow_nan=False) + '\n')
        print('N13_PROBE_INPUTS', args.out)
        return
    if args.kind == 'comparator':
        result = compare(args.ident, args.nominal, args.stored)
        args.out.write_text(json.dumps(encode(result), indent=2, allow_nan=False) + '\n')
        print('N13_R3', result['passed'])
        if not result['passed']:
            raise SystemExit(2)
        return
    spec = request(args.arm, args.kind, getattr(args, 'k', None), getattr(args, 'sign', None))
    if args.kind == 'diff':
        choice = json.loads(args.choice.read_text())
        chosen = choice.get('chosen')
        if choice.get('arm') != args.arm or chosen is None or args.k not in (chosen, 2 * chosen, 4 * chosen):
            raise Refused('difference k is not a rung of this arm step choice')
        spec['choice_sha256'] = hashlib.sha256(args.choice.read_bytes()).hexdigest()
        if args.arm == 'B':
            spec['required_device_name'] = choice['build']['device_name']
    if spec['arm'] in ('A', 'A32'):
        os.environ['JAX_PLATFORMS'] = 'cpu'
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        def save_plan(plan):
            (args.out / 'run_plan.json').write_text(json.dumps(encode(plan), indent=2, allow_nan=False) + '\n')
        arrays, metadata = run(spec, json.loads(args.n8_build.read_text()), NativeSolver(), save_plan)
        if args.kind == 'ident':
            import h_smoke as hs
            metadata['identification'] = hs.poles(arrays['y'][:, :2], metadata['dt_s'],
                                                 metadata['steps'] // 2, metadata['steps'])
            if metadata['identification']['selected'] is None:
                raise Refused('R3 no TM110 identified')
        wall = time.perf_counter() - started
        metadata.update(wall_s=wall, cpu_h=wall * int(os.environ.get('N13_CPU', '4' if args.arm == 'B' else '8')) / 3600,
                        gpu_h=wall / 3600 if args.arm == 'B' else 0.,
                        peak_host_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        payload = json.dumps(encode(metadata), indent=2, allow_nan=False)
        stage = 'ident' if args.kind == 'ident' else 'reference'
        arrays['metadata_json'] = np.asarray(payload)
        np.savez(args.out / (stage + '.npz'), **arrays)
        (args.out / (stage + '.json')).write_text(payload + '\n')
        (args.out / 'build.json').write_text(json.dumps(encode(metadata['build']), indent=2, allow_nan=False) + '\n')
        print('N13_RUN_COMPLETE', args.arm, args.kind, metadata['steps'])
    except Exception as exc:
        (args.out / 'failure.json').write_text(json.dumps(dict(spec=spec, error=str(exc), error_type=type(exc).__name__), indent=2) + '\n')
        raise


if __name__ == '__main__':
    main()
