"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = (lambda name: name) if __name__ != '__main__' else _public_inputs(['n10-qext-input-1', 'n10-qext-record-1', 'n10-qext-record-2', 'n10-qext-record-3', 'n10-qext-record-4', 'n10-qext-record-5', 'n10-qext-record-6'])
import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time

import numpy as np


INPUTS = Path(_public_input('n10-qext-input-1'))
FORWARDS = {
    '0p5': _public_input('n10-qext-record-1'),
    '0p25': _public_input('n10-qext-record-2'),
    '0p167': _public_input('n10-qext-record-3'),
}
PRELIMS = {
    '0p5': _public_input('n10-qext-record-4'),
    '0p25': _public_input('n10-qext-record-5'),
    '0p167': _public_input('n10-qext-record-6'),
}
CLASSES = ('insert_interior', 'fill_interior', 'wall_plane', 'beyond_wall', 'wire_port')


def ca_steps(ca):
    """Express the float32 coefficient deficit as float64 multiples of 2**-24."""
    return (1.0 - np.asarray(ca, dtype=np.float32).astype(np.float64)) * 2**24


def distribution(ca):
    """Return every float32 bit pattern and its multiplicity without rounding."""
    values = np.asarray(ca)
    if values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('finite float32 coefficients required')
    bits, counts = np.unique(values.view(np.uint32), return_counts=True)
    return [dict(bits=int(b), count=int(n), ca_float64=float(v),
                 deficit_steps=float(s), integer_steps=bool(s == math.floor(s)))
            for b, n, v, s in zip(bits, counts, bits.view(np.float32), ca_steps(bits.view(np.float32)))]


def single_interior(components):
    """Stop unless both interior classes across all E components have one Ca."""
    bits = {entry['bits'] for groups in components.values()
            for name in ('insert_interior', 'fill_interior') for entry in groups[name]}
    if len(bits) != 1:
        raise RuntimeError(f'STOP: interior has {len(bits)} distinct Ca values: {sorted(bits)}')
    return float(np.asarray(next(iter(bits)), np.uint32).view(np.float32))


def edge_classes(shape, component, lo, hi, ports):
    """Simulation input or post-processing routine."""
    indices = np.indices(shape)
    wire = np.zeros(shape, bool)
    if component == 2:
        for port in ports:
            for cell in port['edge_indices']:
                wire[tuple(cell)] = True
    beyond = (indices[component] == shape[component] - 1) & ~wire
    wall = np.zeros(shape, bool)
    insert = np.ones(shape, bool)
    for axis in range(3):
        if axis != component:
            wall |= (indices[axis] == 0) | (indices[axis] == shape[axis] - 1)
        insert &= (indices[axis] >= lo[axis] + (axis != component)) & (indices[axis] <= hi[axis])
    wall &= ~(wire | beyond)
    interior = ~(wire | beyond | wall)
    return dict(insert_interior=interior & insert, fill_interior=interior & ~insert,
                wall_plane=wall, beyond_wall=beyond, wire_port=wire)


def budget(ca, dt, f_hz, q_l, alpha_l, spread, sigma, eps_r, eps0):
    """Form signed rates and Q values; preserve nonpositive port rates explicitly."""
    alpha_d = -math.log(ca) / (2 * dt)
    cayley = (1 - ca) / ((1 + ca) * dt)
    nominal = sigma / (2 * eps_r * eps0)
    def row(rate):
        """Use the preliminary Q_L and the two-equal-port inverse-Q formula."""
        q_d = math.pi * f_hz / rate
        inv_qext = (1 / q_l - 1 / q_d) / 2
        def sensitivity(a):
            inv = (a - rate) / (2 * math.pi * f_hz)
            return dict(alpha_l=a, inverse_qext=inv, qext=None if inv == 0 else 1 / inv)
        return dict(alpha_d=rate, q_d=q_d, inverse_qext=inv_qext,
                    qext=None if inv_qext == 0 else 1 / inv_qext,
                    port_rate=alpha_l - rate, predicted_s21_magnitude=2 * q_l * inv_qext,
                    sensitivity=[sensitivity(alpha_l * (1 - spread)),
                                 sensitivity(alpha_l * (1 + spread))])
    return dict(realized=row(alpha_d), nominal=row(nominal), alpha_cayley=cayley,
                log_vs_cayley_relative=(alpha_d - cayley) / cayley,
                log_vs_nominal_relative=(alpha_d - nominal) / nominal,
                cayley_vs_nominal_relative=(cayley - nominal) / nominal,
                alpha_l=alpha_l, alpha_relative_spread=spread,
                spread_convention='alpha_L * (1 +/- windows/alpha_relative), sensitivity endpoints, not a confidence interval')


def coefficient_read(scene, theta, steps, bins):
    """Read the native scan's materials and design Ca inside the preliminary JIT.

    The setup hook reads finalized coefficients and runs two source-free steps
    from uniform E=1, H=0 in the same trace. Forward arguments are unchanged.
    """
    import jax
    import jax.numpy as jnp
    import rfx.nonuniform as nu
    from rfx.core.yee import e_component_coeffs
    sim, _, box, mapping, _, _ = scene
    original = nu._build_nu_scan
    receipt = {}
    class ReadComplete(Exception):
        """Return coefficient tracers through their enclosing JIT trace."""
        def __init__(self, values):
            self.values = values
    def observed(*args, **kwargs):
        """Use the exact finalized materials and resolved design patch of this call."""
        setup = original(*args, **kwargs)
        coeffs, _ = e_component_coeffs(setup.invariants['materials'], setup.dt, (False, False, False))
        patch = setup.invariants['design_box_coeffs']
        if patch is None:
            raise RuntimeError('expected native design-box coefficient patch')
        values = overlay_coefficients(coeffs, patch)
        receipt.update(bounds=list(patch.bounds), dt_s=float(setup.dt),
                       builder=f'rfx/nonuniform.py:{inspect.getsourcelines(original)[1]}',
                       coefficient_function=f'rfx/core/yee.py:{inspect.getsourcelines(e_component_coeffs)[1]}')
        carry = dict(setup.carry_init)
        st = carry['fdtd']
        carry['fdtd'] = st._replace(**{
            name: jnp.ones_like(getattr(st, name)) if name.startswith('e')
            else jnp.zeros_like(getattr(st, name))
            for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')})
        xs = (jnp.arange(2, dtype=jnp.int32), jnp.zeros_like(setup.src_waveforms[:2]))
        stepped, _ = nu.recorded_scan(setup.step_fn, carry, xs)
        receipt['in_scan_e_is_tracer'] = {
            name: isinstance(getattr(stepped['fdtd'], name), jax.core.Tracer)
            for name in ('ex', 'ey', 'ez')}
        raise ReadComplete((values, tuple(getattr(stepped['fdtd'], name)
                                         for name in ('ex', 'ey', 'ez'))))
    def solve(t):
        """Enter the same native forward call as the preliminary, with a two-step source-free check."""
        try:
            sim.forward(design_box=box, design_eps_override=t[jnp.asarray(mapping)],
                        n_steps=steps, port_s11_freqs=np.asarray(bins, np.float32), checkpoint=False)
        except ReadComplete as result:
            return result.values
        raise RuntimeError('coefficient read did not intercept native NU setup')
    nu._build_nu_scan = observed
    try:
        values = jax.block_until_ready(jax.jit(solve)(jnp.asarray(theta, jnp.float32)))
    finally:
        nu._build_nu_scan = original
    coeffs, stepped = values
    return tuple(np.asarray(v) for v in coeffs), tuple(np.asarray(v) for v in stepped), receipt


def scan_check(ca, stepped, masks, ports):
    """Compare two-step E bits away from every wall and wire edge by class."""
    indices = np.indices(ca.shape)
    safe = np.ones(ca.shape, bool)
    for axis, size in enumerate(ca.shape):
        safe &= (indices[axis] >= 3) & (indices[axis] <= size - 4)
    for port in ports:
        for cell in port['edge_indices']:
            safe &= np.maximum.reduce([abs(indices[a] - cell[a]) for a in range(3)]) >= 3
    expected = np.multiply(ca, ca, dtype=np.float32)
    result = {}
    for kind in ('insert_interior', 'fill_interior'):
        mask = masks[kind] & safe
        if not mask.any():
            raise RuntimeError(f'STOP: no safe edges for {kind}')
        equal = np.array_equal(stepped[mask].view(np.uint32), expected[mask].view(np.uint32))
        result[kind] = dict(read_ca=distribution(ca[mask]),
                            expected_ca_squared=distribution(expected[mask]),
                            in_scan_e_after_two=distribution(stepped[mask]), equal=equal)
    print('N10_QEXT_SCAN_CHECK', json.dumps(result), flush=True)
    if not all(row['equal'] for row in result.values()):
        raise RuntimeError('STOP: in-scan E differs from read Ca squared: ' + json.dumps(result))
    return result


def overlay_coefficients(coeffs, patch):
    """Overlay the native design Ca on its exact half-open bounds."""
    slices = tuple(slice(patch.bounds[i], patch.bounds[i + 1]) for i in (0, 2, 4))
    return tuple(c.at[slices].set(patch.ca[i]) for i, c in enumerate(coeffs))


def compare(cpu, gpu):
    """Compare every class's bit-pattern counts and exact array hashes."""
    if set(cpu['meshes']) != set(gpu['meshes']):
        raise ValueError('comparison requires the same meshes')
    rows = {}
    for mesh, left in cpu['meshes'].items():
        right = gpu['meshes'][mesh]
        rows[mesh] = {comp: {name: dict(
            bit_counts_equal=left['components'][comp][name] == right['components'][comp][name],
            array_bits_equal=left['class_sha256'][comp][name] == right['class_sha256'][comp][name])
            for name in CLASSES} for comp in ('ex', 'ey', 'ez')}
    return rows


def measure(mesh, coeff_only):
    """Read only the preliminary inputs; GPU mode never reads raw traces."""
    from n10_scene import build, realized, START_HZ
    from r23_dl1 import s21_record
    from e4_scene import eps0
    path = INPUTS / FORWARDS[mesh]
    with np.load(path, allow_pickle=False) as saved:
        theta, dt, steps = saved['theta'], float(saved['dt']), int(saved['steps'])
    frozen = np.asarray(json.loads((INPUTS / 'frozen.json').read_text())['initial_theta'], np.float32)
    if theta.dtype != np.float32 or not np.array_equal(theta, frozen) or not np.all(theta == np.float32(2.2)):
        raise RuntimeError('STOP: preliminary theta differs from frozen homogeneous theta0')
    scene = build(mesh)
    grid = realized(scene)
    if dt != scene[1]['dt_s'] or dt != grid['dt_s']:
        raise RuntimeError('STOP: saved and built dt differ')
    values, stepped, route = coefficient_read(scene, theta, steps, [START_HZ])
    if route['dt_s'] != dt:
        raise RuntimeError('STOP: native scan dt differs from record')
    components, hashes, checks = {}, {}, {}
    for c, (name, ca) in enumerate(zip(('ex', 'ey', 'ez'), values)):
        masks = edge_classes(ca.shape, c, scene[1]['resolved_lo'], scene[1]['resolved_hi_inclusive'], grid['ports'])
        components[name] = {kind: distribution(ca[mask]) for kind, mask in masks.items()}
        hashes[name] = {kind: hashlib.sha256(ca[mask].astype('<f4').tobytes()).hexdigest()
                        for kind, mask in masks.items()}
    result = dict(record=str(path), dt_record=dt, dt_built=grid['dt_s'], requested_steps=steps,
                  theta=theta.tolist(), realized_grid=grid, route=route,
                  components=components, class_sha256=hashes, in_scan=checks)
    print('N10_QEXT_CLASSES', json.dumps(components), flush=True)
    for c, (name, ca) in enumerate(zip(('ex', 'ey', 'ez'), values)):
        masks = edge_classes(ca.shape, c, scene[1]['resolved_lo'], scene[1]['resolved_hi_inclusive'], grid['ports'])
        checks[name] = scan_check(ca, stepped[c], masks, grid['ports'])
    result['interior_ca'] = single_interior(components)
    result['interior_deficit_steps'] = float(ca_steps(result['interior_ca']))
    if not coeff_only:
        prelim = json.loads((INPUTS / PRELIMS[mesh]).read_text())
        if prelim['record_sha256'] != hashlib.file_digest(path.open('rb'), 'sha256').hexdigest():
            raise RuntimeError('STOP: preliminary was identified from another record')
        result['preliminary'] = str(INPUTS / PRELIMS[mesh])
        result['budget'] = budget(result['interior_ca'], dt, prelim['f_hz'], prelim['Q'],
                                  prelim['alpha_per_s'], prelim['windows']['alpha_relative'],
                                  scene[1]['sigma_S_m'], scene[1]['background_eps_r'], eps0())
        with np.load(path, allow_pickle=False) as saved:
            s21 = complex(s21_record(saved['raw'], scene, [prelim['f_hz']])[0])
        result['s21'] = dict(re=s21.real, im=s21.imag, magnitude=abs(s21), f_hz=prelim['f_hz'])
    return result


def main():
    """Write one immutable receipt; optionally compare completed CPU/GPU receipts."""
    p = argparse.ArgumentParser()
    p.add_argument('--mesh', action='append', choices=FORWARDS)
    p.add_argument('--coeff-only', action='store_true')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--pinned-archive', type=Path)
    p.add_argument('--compare', nargs=2, type=Path, metavar=('CPU_JSON', 'GPU_JSON'))
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.compare:
        result = compare(*(json.loads(path.read_text()) for path in a.compare))
    else:
        with contextlib.ExitStack() as stack:
            if a.pinned_archive:
                root = stack.enter_context(tempfile.TemporaryDirectory(prefix='n10-qext-', dir=os.environ.get('TMPDIR')))
                with tarfile.open(a.pinned_archive) as archive:
                    archive.extractall(root, filter='data')
                sys.path.insert(0, root)
            from n10_scene import environment
            env = environment(a.gpu)
            if a.pinned_archive and not Path(env['rfx_path']).resolve().is_relative_to(Path(root).resolve()):
                raise RuntimeError('pinned archive did not supply rfx')
            result = dict(environment=env, coefficient_only=a.coeff_only, meshes={})
            started = time.monotonic()
            for mesh in a.mesh or FORWARDS:
                result['meshes'][mesh] = measure(mesh, a.coeff_only)
                print('N10_QEXT_MESH', mesh, json.dumps(result['meshes'][mesh]), flush=True)
            result['wall_s'] = time.monotonic() - started
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            result['cpu_h'] = (usage.ru_utime + usage.ru_stime) / 3600
            result['gpu_h'] = result['wall_s'] / 3600 if a.gpu else 0
    (a.out / 'qext.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('N10_QEXT_WRITTEN', a.out / 'qext.json', flush=True)


if __name__ == '__main__':
    main()
