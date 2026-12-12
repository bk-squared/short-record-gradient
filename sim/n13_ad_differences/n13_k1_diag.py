"""Read the arm-B K1 comparator inputs without changing a gate or stepping fields."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n13-k1-diag-input-1'])

import argparse
from contextlib import redirect_stdout
import json
import os
import pickle
from pathlib import Path
import sys
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
import n13a_coeffs as coeffs

CLASSES = ('fill', 'air_background', 'PEC', 'lumped_port', 'mixed', 'other')


def bits(values):
    """Require finite float32 coefficients and expose their exact IEEE bits."""
    values = np.asarray(values)
    if values.dtype != np.dtype('float32') or not np.all(np.isfinite(values)):
        raise coeffs.Refused('diagnostic requires finite float32 coefficients')
    return np.ascontiguousarray(values).view(np.uint32).reshape(values.shape)


def ulps(left, right):
    """Count adjacent float32 encodings in numerical order; signed zeros are adjacent."""
    def ordered(values):
        raw = bits(values)
        return np.where(raw & np.uint32(0x80000000), ~raw,
                        raw | np.uint32(0x80000000)).astype(np.int64)
    if np.shape(left) != np.shape(right):
        raise coeffs.Refused('coefficient shapes differ')
    return np.abs(ordered(left) - ordered(right))


def scalar(value):
    """Keep the numeric value, dtype and hexadecimal encoding of one operand."""
    array = np.asarray(value)
    result = dict(dtype=str(array.dtype), bytes_hex=array.tobytes().hex())
    if np.isfinite(array):
        result['value'] = float(array)
    else:
        result['refusal'] = 'nonfinite scalar operand'
    return result


def classify(eps, sigma, sigma_lumped, eps_lumped, epsilon, pec_sigma):
    """Class each component's four incident unstamped cells, then its own stamp."""
    volume = eps.copy()
    conductivity = sigma.copy()
    for total, values in ((volume, eps_lumped), (conductivity, sigma_lumped)):
        for value in values:
            if value is not None:
                total -= value
    cells = np.full(eps.shape, 'other', dtype='<U14')
    cells[(volume == 1) & (conductivity == 0)] = 'air_background'
    cells[volume == epsilon] = 'fill'
    cells[conductivity == np.float32(pec_sigma)] = 'PEC'
    result = []
    for axis in range(3):
        labels = np.full(eps.shape, 'mixed', dtype='<U14')
        for name in CLASSES:
            labels[fill_edges(cells, axis, name)] = name
        for values in (sigma_lumped, eps_lumped):
            if values[axis] is not None:
                labels[values[axis] != 0] = 'lumped_port'
        result.append(labels)
    return tuple(result)


def bbox(mask):
    """Return inclusive index limits, or null for an empty selection."""
    indices = np.argwhere(mask)
    if not len(indices):
        return None
    return dict(min=indices.min(axis=0).tolist(), max=indices.max(axis=0).tolist())


def compare(left, right, labels, selected=None):
    """Count exact bit matches and report the first largest-ULP cell and each class."""
    distance = ulps(left, right)
    chosen = np.ones(left.shape, bool) if selected is None else selected
    mismatch = (bits(left) != bits(right)) & chosen
    classes = {}
    for name in CLASSES:
        cells = chosen & (labels == name)
        bad = mismatch & cells
        classes[name] = dict(total=int(cells.sum()), mismatches=int(bad.sum()),
                             mismatch_bbox=bbox(bad))
    maximum = None
    if np.any(chosen):
        ranked = np.where(chosen, distance, -1)
        index = np.unravel_index(np.argmax(ranked), left.shape)
        maximum = dict(index=[int(i) for i in index], ulp=int(distance[index]),
                       left=scalar(left[index]), right=scalar(right[index]),
                       material_class=str(labels[index]))
    return dict(total=int(chosen.sum()), bit_equal=int((chosen & ~mismatch).sum()),
                mismatches=int(mismatch.sum()), all_bit_equal=not bool(mismatch.any()),
                classes=classes, maximum=maximum)


def compare_devices(gpu, cpu, copied, labels):
    """Use the same counting path for GPU/replica, CPU/replica and CPU/GPU."""
    return dict(gpu_vs_replica=compare(gpu, copied, labels),
                cpu_vs_replica=compare(cpu, copied, labels),
                cpu_vs_gpu=compare(cpu, gpu, labels))


def fill_edges(labels, axis, material_class='fill'):
    """Select edges whose four incident cells all have the requested class."""
    selected = labels == material_class
    original = selected.copy()
    transverse = [a for a in range(3) if a != axis]
    for a in transverse:
        previous = np.take(original, np.maximum(np.arange(labels.shape[a]) - 1, 0), axis=a)
        selected &= previous
    diagonal = original
    for a in transverse:
        diagonal = np.take(diagonal, np.maximum(np.arange(labels.shape[a]) - 1, 0), axis=a)
    return selected & diagonal


def cell_inputs(index, axis, inputs, edge, native_edge):
    """Record the four source cells, all stamp components, edge operands and dt."""
    eps, sigma, dt, sig_l, eps_l = inputs
    transverse = [a for a in range(3) if a != axis]
    cells = []
    for da, db in ((0, 0), (1, 0), (0, 1), (1, 1)):
        cell = list(index)
        for a, delta in zip(transverse, (da, db)):
            cell[a] = max(0, cell[a] - delta)
        at = tuple(cell)
        cells.append(dict(index=cell, eps_r=scalar(eps[at]), sigma=scalar(sigma[at]),
                          sigma_lumped=[None if x is None else scalar(x[at]) for x in sig_l],
                          eps_lumped=[None if x is None else scalar(x[at]) for x in eps_l]))
    at = tuple(index)
    return dict(dt=scalar(dt), dt_operand_type=type(dt).__name__, cells=cells,
                replica_edge_eps_r=scalar(edge[0][axis][at]),
                replica_edge_sigma=scalar(edge[1][axis][at]),
                native_edge_eps_r=scalar(native_edge[0][axis][at]),
                native_edge_sigma=scalar(native_edge[1][axis][at]),
                native_edge_source='captured e_update_coeffs operands in native GPU call')


def capture_build(epsilon=coeffs.EPS_FILL):
    """Call the original arm-B build and stop at its first replica call, before K1.

    Native evaluation is unchanged. The replica hook only captures arguments
    and raises, so neither K1 nor subsequent coefficient/step gates are entered.
    The builder itself already intercepts both solver entries before stepping.
    """
    import jax
    import rfx.core.yee as yee
    native = yee.e_component_coeffs
    captured = {}
    update = yee.e_update_coeffs

    def remember_update(eps, sigma, dt, *args, **kwargs):
        captured['edge_pairs'].append((eps, sigma))
        return update(eps, sigma, dt, *args, **kwargs)

    class Captured(Exception):
        """Exit the build before the K1 comparison."""

    def remember(materials, dt, *args, **kwargs):
        captured['edge_pairs'] = []
        actual = native(materials, dt, *args, **kwargs)
        captured.update(materials=materials, dt=dt, gpu=actual)
        return actual

    def stop(*args, **kwargs):
        if kwargs or len(args) != 5 or 'gpu' not in captured:
            raise coeffs.Refused('unexpected build capture boundary')
        captured['inputs'] = args
        raise Captured

    with patch.object(yee, 'e_component_coeffs', remember), patch.object(
            yee, 'e_update_coeffs', remember_update), patch.object(coeffs, 'replica', stop):
        try:
            coeffs.build_scene('B', epsilon)
        except Captured:
            pass
        else:
            raise coeffs.Refused('diagnostic capture not reached')
    devices = {device.platform for family in captured['gpu'] for value in family for device in value.devices()}
    if devices != {'gpu'} or jax.config.jax_enable_x64:
        raise coeffs.Refused('requires native GPU float32 build')
    if len(captured['edge_pairs']) != 3:
        raise coeffs.Refused('native edge operand capture requires three components')
    captured['native_edge'] = tuple(tuple(pair[i] for pair in captured['edge_pairs']) for i in range(2))
    return captured


def check_arrival(name, received, arrived, scalar_type=False):
    """Refuse changed dtype, shape or bits, and preserve dt's Python scalar type."""
    before, after = np.asarray(received), np.asarray(arrived)
    if (scalar_type and type(received) is not type(arrived)) or not coeffs.bit_equal(before, after):
        raise coeffs.Refused(f'K1-B item 1: changed operand on CPU arrival: {name}')


def cpu_worker(source, destination, strict=False):
    """Evaluate captured native operands on CPU in a process with no CUDA backend."""
    import jax
    import rfx.core.yee as yee
    jax.config.update('jax_enable_x64', False)
    with Path(source).open('rb') as handle:
        payload = pickle.load(handle)
    materials, dt = payload[:2]
    if strict:
        expected = payload[2]
        if (type(dt).__module__ + '.' + type(dt).__qualname__ != expected['type']
                or np.asarray(dt).dtype.str != expected['dtype']
                or np.asarray(dt).shape != expected['shape']
                or np.asarray(dt).tobytes() != expected['bits']):
            raise coeffs.Refused('K1-B item 1: changed operand on CPU arrival: dt')
    device = jax.devices('cpu')[0]
    with jax.default_device(device):
        def put(value):
            arrived = jax.device_put(value, device)
            if strict:
                check_arrival('material leaf', value, arrived)
            return arrived
        materials = jax.tree.map(put, materials)
        received_dt = dt
        dt = dt if type(dt) is float or strict else jax.device_put(jax.numpy.asarray(dt), device)
        if strict:
            check_arrival('dt', received_dt, dt, scalar_type=True)
        values = yee.e_component_coeffs(materials, dt)
        if any(d.platform != 'cpu' for f in values for x in f for d in x.devices()):
            raise coeffs.Refused('CPU comparison evaluated on another device')
        result = tuple(tuple(np.asarray(x) for x in f) for f in values)
    with Path(destination).open('wb') as handle:
        pickle.dump((result, str(device)), handle)


def cpu_comparison(captured, strict=False):
    """Transfer every material leaf losslessly; keep the parent's CUDA selection."""
    import jax
    materials = jax.tree.map(np.asarray, captured['materials'])
    with tempfile.TemporaryDirectory(prefix='n13-k1-cpu-') as folder:
        source, destination = Path(folder) / 'inputs.pkl', Path(folder) / 'outputs.pkl'
        with source.open('wb') as handle:
            dt = captured['dt']
            payload = (materials, dt)
            if strict:
                payload += (dict(type=type(dt).__module__ + '.' + type(dt).__qualname__,
                                 dtype=np.asarray(dt).dtype.str, shape=np.asarray(dt).shape,
                                 bits=np.asarray(dt).tobytes()),)
            pickle.dump(payload, handle)
        environment = dict(os.environ, JAX_PLATFORMS='cpu')
        subprocess.run([sys.executable, str(Path(__file__).resolve()),
                        '--k1b-cpu-worker' if strict else '--cpu-worker',
                        str(source), str(destination)], env=environment, check=True,
                       stdout=sys.stderr)
        if strict and not destination.is_file():
            raise RuntimeError('K1-B CPU worker exited without outputs; failed job, rerun')
        with destination.open('rb') as handle:
            result = pickle.load(handle)
        if strict and isinstance(result, dict) and 'refused' in result:
            raise coeffs.Refused(result['refused'])
        return result


def require_finite(name, value):
    """Name a nonfinite diagnostic operand before it reaches strict JSON."""
    if value is not None and not np.all(np.isfinite(value)):
        raise coeffs.Refused(f'nonfinite operand: {name}')


def diagnose_component(family, axis, gpu, cpu, copied, labels, inputs, edge, native_edge):
    """Record a component's refusal and leave subsequent components available."""
    item = dict(family=family, coefficient=('Ca', 'Cb')[family], axis=axis)
    try:
        for name, value in zip(('eps_r', 'sigma', 'dt'), inputs[:3]):
            require_finite(name, value)
        for name, values in zip(('sigma_lumped', 'eps_lumped'), inputs[3:]):
            for component, value in enumerate(values):
                require_finite(f'{name}[{component}]', value)
        for name, values in (('native_edge', native_edge), ('replica_edge', edge)):
            for operand, values_axis in zip(('eps_r', 'sigma'), values):
                require_finite(f'{name}_{operand}[{axis}]', values_axis[axis])
        for name, values in (('gpu', gpu), ('cpu', cpu), ('replica', copied)):
            require_finite(f'{name}[{family}][{axis}]', values[family][axis])
        comparisons = compare_devices(gpu[family][axis], cpu[family][axis], copied[family][axis], labels)
        fill = compare(gpu[family][axis], copied[family][axis], labels, labels == 'fill')
        for result in (*comparisons.values(), fill):
            if result['maximum'] is not None:
                result['maximum']['inputs'] = cell_inputs(result['maximum']['index'], axis, inputs, edge, native_edge)
        item.update(comparisons=comparisons, realized_fill=fill)
    except coeffs.Refused as exc:
        item['refusal'] = str(exc)
    return item


def diagnose():
    'Numerical simulation or post-processing.'
    import jax
    from rfx.api._spec import MATERIAL_LIBRARY
    pec_sigma = MATERIAL_LIBRARY['pec']['sigma']
    with redirect_stdout(sys.stderr):
        captured = capture_build()
    inputs = captured['inputs']
    eps, sigma, effective_dt, sig_l, eps_l = inputs
    copied, edge = coeffs.replica(*inputs)
    labels = classify(eps, sigma, sig_l, eps_l, coeffs.EPS_FILL, pec_sigma)
    cpu, cpu_device = cpu_comparison(captured)
    gpu = tuple(tuple(np.asarray(x) for x in f) for f in captured['gpu'])
    native_edge = tuple(tuple(np.asarray(x) for x in f) for f in captured['native_edge'])
    components = [diagnose_component(family, axis, gpu, cpu, copied, labels[axis], inputs, edge, native_edge)
                  for family in range(2) for axis in range(3)]
    for item in range(1, 6):
        print(f'item {item} complete', flush=True)
    return dict(arm='B', epsilon=scalar(np.float32(coeffs.EPS_FILL)),
                time_steps_executed=0, rfx_commit=coeffs.RFX_SHA, scene_commit=coeffs.SCENE_SHA,
                source_commit=(Path(__file__).parents[3] / 'SOURCE_COMMIT').read_text().strip(),
                jax_version=jax.__version__, jax_enable_x64=bool(jax.config.jax_enable_x64),
                gpu_device=str(jax.devices('gpu')[0]), cpu_device=str(cpu_device),
                shape=list(eps.shape), native_dt=scalar(captured['dt']), effective_dt=scalar(effective_dt),
                native_dt_operand_type=type(captured['dt']).__name__,
                classification='per-axis edges: four incident unstamped cells agree, else mixed; own-component stamp wins; '
                               'PEC is the library volume material, not wall faces; fill compares unstamped eps_r; '
                               'realized_fill selects edges classified fill',
                pec_sigma=scalar(pec_sigma), ulp_definition='ordered IEEE float32 encodings; -0 and +0 adjacent',
                material_counts=[{name: int((axis_labels == name).sum()) for name in CLASSES}
                                 for axis_labels in labels],
                components=components)


def main(argv=None):
    """Refuse an existing output directory and write one strict diagnostic JSON."""
    if argv is None and len(sys.argv) == 4 and sys.argv[1] in ('--cpu-worker', '--k1b-cpu-worker'):
        strict = sys.argv[1] == '--k1b-cpu-worker'
        try:
            cpu_worker(sys.argv[2], sys.argv[3], strict=strict)
        except coeffs.Refused as error:
            if not strict:
                raise
            with Path(sys.argv[3]).open('wb') as handle:
                pickle.dump(dict(refused=str(error)), handle)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.out is None:
        job = os.environ['JOB_ID']
        if not job or Path(job).name != job or job in ('.', '..'):
            raise coeffs.Refused('invalid JOB_ID')
        args.out = Path(_public_input('n13-k1-diag-input-1')) / f'k1diag-{job}'
    args.out.mkdir(parents=True, exist_ok=False)
    result = diagnose()
    (args.out / 'k1_diag.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
