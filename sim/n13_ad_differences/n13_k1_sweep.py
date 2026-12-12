"""Measure every arm-B coefficient build without entering K1 or stepping fields."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n13-k1-sweep-input-1'])

import argparse
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import n13_k1_diag as diag

coeffs = diag.coeffs


def builds():
    """Yield nominal, then positive and negative candidates in prepare's order."""
    yield coeffs.EPS_FILL, 0, 0
    for magnitude in sorted({mult * value for value in range(16, 513) for mult in (1, 2, 4)}):
        for sign in (1, -1):
            yield coeffs.EPS_FILL + sign * magnitude * coeffs.DELTA, sign, magnitude


def hex32(value):
    """Encode one finite float32 value in hexadecimal IEEE notation."""
    return f'0x{int(diag.bits(np.asarray(value, np.float32))):08x}'


def compare_arrays(gpu, copied, labels, edge, native_edge):
    """Count each class and list every non-port or larger-than-one-ULP difference."""
    counts, entries = {}, []
    for family, name in enumerate(('Ca', 'Cb')):
        for axis in range(3):
            left, right = np.asarray(gpu[family][axis]), np.asarray(copied[family][axis])
            distance = diag.ulps(left, right)
            if left.shape != labels[axis].shape:
                raise coeffs.Refused('coefficient and classification shapes differ')
            lb, rb = diag.bits(left), diag.bits(right)
            different = lb != rb
            for material in diag.CLASSES:
                selected = different & (labels[axis] == material)
                key = f'{name}_{axis}_{material}'
                counts[key + '_count'] = int(selected.sum())
                counts[key + '_max_ulp'] = int(distance[selected].max()) if selected.any() else 0
            listed = different & ((labels[axis] != 'lumped_port') | (distance > 1))
            for index in np.argwhere(listed):
                at = tuple(int(i) for i in index)
                operands = {}
                for source, values in (('replica', edge), ('native', native_edge)):
                    for operand, arrays in zip(('eps_r', 'sigma'), values):
                        value = np.asarray(arrays[axis])[at]
                        diag.bits(np.asarray(value))
                        operands[f'{source}_edge_{operand}'] = dict(
                            value=float(value), bits=hex32(value))
                entries.append(dict(family=name, axis=axis, index=list(at),
                                    **{'class': str(labels[axis][at])},
                                    gpu_bits=f'0x{int(lb[at]):08x}',
                                    replica_bits=f'0x{int(rb[at]):08x}',
                                    ulp=int(distance[at]), **operands))
    return counts, entries


def measure(epsilon, sign, magnitude):
    """Capture one build, including a CPU chain for nominal or listed differences."""
    from rfx.api._spec import MATERIAL_LIBRARY
    row = dict(epsilon_hex=hex32(epsilon), epsilon=float(epsilon), sign=sign,
               magnitude=magnitude, listed_entries=0, cpu_chain_equals_replica=None,
               refusal='')
    entries = []
    with redirect_stdout(sys.stderr):
        captured = diag.capture_build(epsilon)
    copied = None
    try:
        copied, edge = coeffs.replica(*captured['inputs'])
        eps, sigma, dt, sig_l, eps_l = captured['inputs']
        labels = diag.classify(eps, sigma, sig_l, eps_l, epsilon, MATERIAL_LIBRARY['pec']['sigma'])
        counts, entries = compare_arrays(captured['gpu'], copied, labels, edge, captured['native_edge'])
        row.update(counts)
        for entry in entries:
            entry.update(epsilon_hex=row['epsilon_hex'], dt=diag.scalar(dt))
        row['listed_entries'] = len(entries)
    except coeffs.Refused as error:
        row['refusal'] = str(error)
    if magnitude == 0 or entries:
        try:
            with redirect_stdout(sys.stderr):
                cpu, device = diag.cpu_comparison(captured, strict=True)
            for family in cpu:
                for array in family:
                    diag.bits(array)
            row['cpu_device'] = str(device)
            row['cpu_chain_equals_replica'] = copied is not None and all(
                coeffs.bit_equal(cpu[f][a], copied[f][a]) for f in range(2) for a in range(3))
        except coeffs.Refused as error:
            row['cpu_refusal'] = str(error)
    return row, entries


def isolated_call():
    """Evaluate the specified one-element native call without an enclosing jit."""
    import jax
    import jax.numpy as jnp
    from rfx.core.yee import e_update_coeffs
    jax.config.update('jax_enable_x64', False)
    eps = np.array([0x400ccccd], np.uint32).view(np.float32)
    sigma = np.array([0x42200024], np.uint32).view(np.float32)
    values = e_update_coeffs(jnp.asarray(eps), jnp.asarray(sigma), 9.532874347654823e-13)
    return dict(Ca=hex32(np.asarray(values[0])[0]), Cb=hex32(np.asarray(values[1])[0]),
                device=str(jax.devices()[0]))


def isolated_devices():
    """Run the isolated CPU call in a fresh CPU-only process beside the GPU call."""
    gpu = isolated_call()
    with tempfile.TemporaryDirectory(prefix='n13-k1-isolated-') as folder:
        destination = Path(folder) / 'cpu.json'
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--isolated-cpu', str(destination)],
                       env=dict(os.environ, JAX_PLATFORMS='cpu'), check=True, stdout=sys.stderr)
        cpu = json.loads(destination.read_text())
    return dict(gpu=gpu, cpu=cpu, epsilon_bits='0x400ccccd', sigma_bits='0x42200024',
                dt=9.532874347654823e-13, dt_operand_type='float')


def atomic_text(path, value):
    """Replace a complete file on the same filesystem after flushing its contents."""
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save(folder, result):
    """Commit JSON first as the resume authority, then regenerate its CSV projection."""
    atomic_text(folder / 'sweep.json', json.dumps(result, allow_nan=False) + '\n')
    fields = ['epsilon_hex', 'epsilon', 'sign', 'magnitude', 'listed_entries',
              'cpu_chain_equals_replica', 'refusal', 'cpu_refusal', 'cpu_device', 'entries_file']
    fields += [f'{family}_{axis}_{material}_{stat}' for family in ('Ca', 'Cb')
               for axis in range(3) for material in diag.CLASSES for stat in ('count', 'max_ulp')]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(result['rows'])
    atomic_text(folder / 'sweep.csv', output.getvalue())


def sweep(folder, metadata, cases=None, evaluate=None, isolated=None):
    """Resume completed rows by epsilon bits, saving after every new build."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'sweep.json'
    if path.exists():
        result = json.loads(path.read_text())
        if result['metadata'] != metadata:
            raise coeffs.Refused('resume provenance differs')
    else:
        result = dict(metadata=metadata, rows=[], entries_folder='entries',
                      isolated_call=(isolated or isolated_devices)())
    save(folder, result)
    completed = {row['epsilon_hex'] for row in result['rows']}
    for epsilon, sign, magnitude in builds() if cases is None else cases:
        key = hex32(epsilon)
        if key in completed:
            continue
        row, entries = (evaluate or measure)(epsilon, sign, magnitude)
        if entries:
            (folder / 'entries').mkdir(exist_ok=True)
            atomic_text(folder / 'entries' / f'{key}.json', json.dumps(entries, allow_nan=False) + '\n')
            row['entries_file'] = f'entries/{key}.json'
        result['rows'].append(row)
        save(folder, result)
        completed.add(key)
        if len(result['rows']) % 100 == 0:
            print('100 builds complete', flush=True)
    print('sweep complete', flush=True)
    return result


def main():
    """Use a stable destination independent of the scheduler's job identifier."""
    if len(sys.argv) == 3 and sys.argv[1] == '--isolated-cpu':
        Path(sys.argv[2]).write_text(json.dumps(isolated_call(), allow_nan=False) + '\n')
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(_public_input('n13-k1-sweep-input-1')))
    args = parser.parse_args()
    import jax
    if {device.platform for device in jax.devices()} != {'gpu'}:
        raise coeffs.Refused('requires native GPU sweep')
    metadata = dict(device_name=jax.devices('gpu')[0].device_kind,
                    rfx_commit=coeffs.RFX_SHA, scene_commit=coeffs.SCENE_SHA,
                    source_commit=(Path(__file__).parents[3] / 'SOURCE_COMMIT').read_text().strip(),
                    jax_version=jax.__version__)
    sweep(args.out, metadata)


if __name__ == '__main__':
    main()
