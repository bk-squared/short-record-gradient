'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from fractions import Fraction
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

DT = 9.532874347654823e-13
EPS_0 = 8.8541878128e-12
DT_BITS = '0x2b8629cd'
EPS_0_BITS = '0x2d1bc3b8'
SHIFTED_S_BITS = '0x3f7a9177'
EDGES = {
    'E1': dict(eps_r='0x400ccca1', sigma='0x42200024',
               gpu={'o7': '0x3c2fae40'}, ieee={'o7': '0x3c2fae62'}),
    'E2': dict(eps_r='0x400ccce0', sigma='0x39111afc',
               gpu={'o9': '0x3d4873ac'}, ieee={'o9': '0x3d4873ab'}),
    'E3': dict(eps_r='0x400ccccd', sigma='0x42200024',
               gpu={'o7': '0x3c2fb878', 'o9': '0x3cca9a51'},
               ieee={'o7': '0x3c2fb878', 'o9': '0x3cca9a50'}),
}
OPS = tuple(f'o{i}' for i in range(1, 10))
EXPRESSIONS = dict(zip(OPS, ('eps_r * EPS_0', 'sigma * dt', '2.0 * eps',
                            'sdt / two', '1.0 - s', '1.0 + s', 'num / den',
                            'dt / eps', 'q / den')))
KINDS = dict(zip(OPS, ('mul', 'mul', 'mul', 'div', 'sub', 'add', 'div', 'div', 'div')))


class Refused(RuntimeError):
    """A named diagnostic prerequisite was not satisfied."""


def assert32(value, name):
    """Require one finite shape-(1,) float32 intermediate without conversion."""
    array = np.asarray(value)
    if array.dtype != np.float32 or array.shape != (1,) or not np.isfinite(array).all():
        raise Refused(f'{name}: requires finite shape-(1,) float32')
    return value


def from_bits(value):
    """Decode a literal into a one-element float32 array."""
    return np.array([int(value, 16)], np.uint32).view(np.float32)


def bits(value):
    """Encode a checked intermediate without narrowing its dtype."""
    return f'0x{int(np.asarray(assert32(value, "bits")).view(np.uint32)[0]):08x}'


def operation(name, left, right):
    """Evaluate a single eager Python expression without jit."""
    kind = KINDS[name]
    if kind == 'mul':
        result = left * right
    elif kind == 'div':
        result = left / right
    elif kind == 'sub':
        result = left - right
    else:
        result = left + right
    return assert32(result, name)


def operands(name, edge, chain, backend):
    """Keep JAX's Python scalars and NumPy's explicitly float32 constants."""
    constant = (lambda x: np.array([x], np.float32)) if backend == 'numpy' else float
    inputs = {
        'o1': lambda: (edge['eps_r'], constant(EPS_0)),
        'o2': lambda: (edge['sigma'], constant(DT)),
        'o3': lambda: (constant(2.0), chain['o1']),
        'o4': lambda: (chain['o2'], chain['o3']),
        'o5': lambda: (constant(1.0), chain['o4']),
        'o6': lambda: (constant(1.0), chain['o4']),
        'o7': lambda: (chain['o5'], chain['o6']),
        'o8': lambda: (constant(DT), chain['o1']),
        'o9': lambda: (chain['o8'], chain['o6']),
    }
    return inputs[name]()


def chain(edge, backend='numpy', convert=lambda x: x):
    """Form o1-o9 with the same dependencies and operand kinds as rfx."""
    values = {}
    edge = {name: convert(from_bits(edge[name])) for name in ('eps_r', 'sigma')}
    for name in OPS:
        values[name] = operation(name, *operands(name, edge, values, backend))
    return values


def encoded(values):
    """Serialize all intermediate bit patterns."""
    return {name: bits(value) for name, value in values.items()}


def fraction32(value):
    """Decode normal float32 bits exactly, allowing signed zero."""
    raw = int(value, 16)
    exponent, mantissa = (raw >> 23) & 255, raw & 0x7fffff
    if exponent == 255:
        raise Refused('M3 nonfinite operand')
    if exponent == 0:
        if mantissa:
            raise Refused('M3 subnormal operand')
        return Fraction(0)
    result = Fraction((1 << 23) + mantissa) * Fraction(2) ** (exponent - 150)
    return -result if raw >> 31 else result


def round32(value):
    """Round an exact rational to normal binary32, nearest with ties to even."""
    value = Fraction(value)
    if not value:
        return '0x00000000'
    sign = 0x80000000 if value < 0 else 0
    value = abs(value)
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    if exponent < -126:
        raise Refused('M3 subnormal result')
    if exponent > 127:
        raise Refused('M3 overflow result')
    scaled = value / Fraction(2) ** (exponent - 23)
    quotient, remainder = divmod(scaled.numerator, scaled.denominator)
    if 2 * remainder > scaled.denominator or (2 * remainder == scaled.denominator and quotient % 2):
        quotient += 1
    if quotient == 1 << 24:
        quotient >>= 1
        exponent += 1
    if exponent > 127:
        raise Refused('M3 overflow result')
    return f'0x{sign | ((exponent + 127) << 23) | (quotient - (1 << 23)):08x}'


def exact_operation(name, left, right, outputs):
    """Record exact operands, exact arithmetic and each side's rounding match."""
    a, b = fraction32(left), fraction32(right)
    kind = KINDS[name]
    if kind == 'mul':
        exact = a * b
    elif kind == 'div':
        if not b:
            raise Refused('M3 division by zero')
        exact = a / b
    elif kind == 'sub':
        exact = a - b
    else:
        exact = a + b
    rounded = round32(exact)
    return dict(operands_bits=[left, right], operands_fraction=[str(a), str(b)],
                exact_fraction=str(exact), rounded_bits=rounded,
                equals_rounding={side: value == rounded for side, value in outputs.items()})


def ulp_distance(left, right):
    """Give signed representable-float distance, including negative operands."""
    def ordered(value):
        raw = int(value, 16)
        return (~raw & 0xffffffff) if raw & 0x80000000 else raw | 0x80000000
    return ordered(left) - ordered(right)


def single_operations(edge, reference, convert):
    """Use NumPy's operands on the device, retaining Python scalar constants."""
    native_edge = {name: convert(from_bits(edge[name])) for name in ('eps_r', 'sigma')}
    native_chain = {name: convert(value) for name, value in reference.items()}
    rows = {}
    for name in OPS:
        left, right = operands(name, native_edge, native_chain, 'jax')
        np_left, np_right = operands(name, {k: from_bits(edge[k]) for k in native_edge}, reference, 'numpy')
        output = bits(operation(name, left, right))
        rows[name] = dict(operands_bits=[bits(np_left), bits(np_right)], output_bits=output,
                          numpy_bits=bits(reference[name]),
                          signed_ulp=ulp_distance(output, bits(reference[name])))
    return rows


def reading(chain_device, chain_numpy, m2, cpu, m3):
    """Apply per-edge GPU/NumPy readings with every R2 taking precedence."""
    dependencies = dict(o1=(), o2=(), o3=('o1',), o4=('o2', 'o3'),
                        o5=('o4',), o6=('o4',), o7=('o5', 'o6'),
                        o8=('o1',), o9=('o8', 'o6'))
    first = next((name for name in OPS if chain_device[name] != chain_numpy[name]), None)
    different = [name for name in OPS if m2[name]['output_bits'] != chain_numpy[name]]
    agreeing = [name for name in different if chain_device[name] == chain_numpy[name]]
    comparable = [name for name in OPS if all(chain_device[parent] == chain_numpy[parent]
                                             for parent in dependencies[name])]
    conflicting = [name for name in agreeing if name in comparable]
    cpu_failures = [name for name in OPS if cpu['M1'][name] != chain_numpy[name]
                    or cpu['M2'][name]['output_bits'] != chain_numpy[name]]
    reason = None
    if cpu_failures:
        reason = 'CPU control fails'
    elif conflicting:
        reason = 'M2 differs but M1 agrees on identical inputs: ' + ', '.join(conflicting)
    elif first is None:
        reason = 'no M1 GPU/NumPy difference'
    elif first not in different:
        reason = 'M2 agrees at first M1 difference: ' + first
    elif (not m3.get(first, {}).get('equals_rounding', {}).get('numpy', False)
          or m3.get(first, {}).get('equals_rounding', {}).get('gpu', True)):
        reason = 'reference not IEEE at o_k'
    result = dict(status=f'operation named: {first}' if reason is None else 'not decided',
                  first_M1_difference=first, M2_differences=different,
                  M2_differences_with_M1_agreement=agreeing,
                  M1_inputs_equal_numpy=comparable, M2_conflicts_on_identical_inputs=conflicting,
                  CPU_control_failures=cpu_failures,
                  values=dict(M1_gpu=chain_device, M1_numpy=chain_numpy, M2=m2,
                              CPU=cpu, M3=m3), conclusion='')
    if reason is not None:
        result['reason'] = reason
    return result


def port_reading(e1, gpu_chain, extra, factor):
    """Read R3 only after E1 R1 and require reproducible num, den and Ca."""
    found = [name for name in ('o5', 'o6', 'o7')
             if extra[name]['gpu_bits'] != extra[name]['numpy_same_operands_bits']]
    result = dict(factor=factor, own_operand_differences=found,
                  first_own_operand_difference=found[0] if found else None,
                  values=extra, E1=e1, conclusion='')
    if not e1['status'].startswith('operation named: '):
        result.update(status='not decided', reason='E1 is not R1')
    elif gpu_chain['o4'] != SHIFTED_S_BITS:
        result.update(status='does not follow', reason='s_GPU != 0x3f7a9177')
    elif any(extra[name]['gpu_bits'] != gpu_chain[name] for name in ('o5', 'o6', 'o7')):
        result.update(status='not decided (GPU not reproducible)',
                      reason='separate GPU o5-o7 run disagrees with M1')
    elif extra['o7']['gpu_bits'] != '0x3c2fae40':
        result.update(status='does not follow', reason='separate GPU Ca != 0x3c2fae40')
    elif not found:
        result.update(status='does not follow', reason='no o5-o7 difference on GPU own operands')
    else:
        result['status'] = 'follows'
    return result


def amplification(s_bits, ca_bits):
    """Compute 2/(1+s)^2 times the ULP ratio from measured normal operands."""
    s, ca = fraction32(s_bits), fraction32(ca_bits)
    def spacing(value):
        return Fraction(2) ** (((int(value, 16) >> 23) & 255) - 150)
    factor = 2 / (1 + s) ** 2 * spacing(s_bits) / spacing(ca_bits)
    return dict(s_bits=s_bits, Ca_bits=ca_bits, factor=float(factor),
                exact_factor=str(factor), formula='2/(1+s)^2 * ulp(s)/ulp(Ca)',
                signed_derivative=float(-2 / (1 + s) ** 2))


def versions(jax, gpu):
    """Capture installed runtime versions and GPU driver/card when present."""
    packages = {}
    for name in ('jax', 'jaxlib', 'jax-cuda12-plugin', 'jax-cuda11-plugin', 'numpy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = 'not installed'
    result = dict(packages=packages, devices=[str(d) for d in jax.devices()],
                  device_kinds=[d.device_kind for d in jax.devices()],
                  jax_enable_x64=jax.config.jax_enable_x64,
                  numpy_python_scalar_policy='all NumPy constants are shape-(1,) float32 arrays')
    if gpu:
        try:
            result['driver_and_card'] = subprocess.run(
                ['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
                check=True, text=True, capture_output=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as error:
            result['driver_and_card_error'] = f'{type(error).__name__}: {error}'
    return result


def device_measurements(gpu=False, include_m2=True):
    """Measure only the eager chain and single operations on the selected device."""
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', False)
    expected = 'gpu' if gpu else 'cpu'
    if {d.platform for d in jax.devices()} != {expected}:
        raise Refused(f'device requires {expected}')
    result = dict(versions=versions(jax, gpu), edges={})
    for label, edge in EDGES.items():
        reference = chain(edge)
        result['edges'][label] = dict(M1=encoded(chain(edge, 'jax', jnp.asarray)))
        if include_m2:
            result['edges'][label]['M2'] = single_operations(edge, reference, jnp.asarray)
    return result


def native_outputs():
    """Call the pinned top-level coefficient function in the isolated shape."""
    import jax.numpy as jnp
    from rfx.core.yee import e_update_coeffs
    result = {}
    for label, edge in EDGES.items():
        ca, cb = e_update_coeffs(jnp.asarray(from_bits(edge['eps_r'])),
                                 jnp.asarray(from_bits(edge['sigma'])), DT)
        result[label] = {'o7': bits(ca), 'o9': bits(cb)}
    return result


def port_extra():
    """Evaluate o5-o7 from shifted s and M2 on the GPU's own operands."""
    import jax.numpy as jnp
    gpu_values = {'o4': jnp.asarray(from_bits(SHIFTED_S_BITS))}
    numpy_values = {'o4': from_bits(SHIFTED_S_BITS)}
    rows = {}
    for name in ('o5', 'o6', 'o7'):
        left, right = operands(name, {}, gpu_values, 'jax')
        gpu_values[name] = operation(name, left, right)
        numpy_values[name] = operation(name, *operands(name, {}, numpy_values, 'numpy'))
        own = [np.array([x], np.float32) if isinstance(x, float) else np.asarray(x)
               for x in (left, right)]
        own_np = bits(operation(name, *own))
        gpu_output = bits(gpu_values[name])
        row = dict(operands_bits=[bits(x) for x in own], gpu_bits=gpu_output,
                   numpy_same_operands_bits=own_np, numpy_continuation_bits=bits(numpy_values[name]),
                   signed_ulp=ulp_distance(gpu_output, own_np))
        if gpu_output != own_np:
            row['M3'] = exact_operation(name, *row['operands_bits'],
                                         {'gpu': gpu_output, 'numpy': own_np})
        rows[name] = row
    return rows


def complete(name):
    """Print a measurement receipt without values."""
    print(f'{name} complete', flush=True)


def run(folder, mode):
    """Save partial records on M0 failure and never reuse an output directory."""
    folder.mkdir(parents=True, exist_ok=False)
    gpu = mode == 'gpu'
    path = folder / ('k1_cause.json' if gpu else 'k1_cause_plumbing.json')
    record = dict(mode=mode, literals=dict(edges=EDGES, dt=DT, EPS_0=EPS_0,
                  dt_bits=DT_BITS, EPS_0_bits=EPS_0_BITS), expressions=EXPRESSIONS,
                  M0={}, conclusion='')
    try:
        reference = {label: encoded(chain(edge)) for label, edge in EDGES.items()}
        record['numpy'] = dict(version=np.__version__, M1=reference)
        constant_bits = dict(dt=bits(np.array([DT], np.float32)),
                             EPS_0=bits(np.array([EPS_0], np.float32)))
        expected_constants = dict(dt=DT_BITS, EPS_0=EPS_0_BITS)
        constant_failures = [name for name in constant_bits
                             if constant_bits[name] != expected_constants[name]]
        check = not constant_failures and all(reference[e][op] == value for e, edge in EDGES.items()
                    for op, value in edge['ieee'].items())
        record['M0']['a'] = dict(passed=check, actual=reference,
                                expected={e: v['ieee'] for e, v in EDGES.items()},
                                constant_bits=constant_bits, expected_constants=expected_constants)
        if not check:
            raise Refused('M0(a)' + (': ' + ', '.join(constant_failures) + ' bits mismatch'
                                     if constant_failures else ''))
        complete('M0(a)')
        import jax
        jax.config.update('jax_enable_x64', False)
        record['versions'] = versions(jax, gpu)
        if gpu:
            if {d.platform for d in jax.devices()} != {'gpu'}:
                raise Refused('device requires gpu')
            native = native_outputs()
            record['M0']['b'] = dict(passed=all(native[e][op] == value for e, edge in EDGES.items()
                                              for op, value in edge['gpu'].items()), actual=native,
                                    expected={e: v['gpu'] for e, v in EDGES.items()})
            if not record['M0']['b']['passed']:
                record['readings'] = dict(R2=dict(status='not decided', reason='M0(b)',
                                                  values=record['M0']['b'], conclusion=''))
                raise Refused('M0(b)')
            complete('M0(b)')
        device = device_measurements(gpu, include_m2=False)
        record['gpu' if gpu else 'cpu'] = device
        complete('M1')
        if gpu:
            check = all(device['edges'][e]['M1'][op] == native[e][op]
                        for e in EDGES for op in ('o7', 'o9'))
            record['M0']['c'] = dict(passed=check, actual={e: device['edges'][e]['M1'] for e in EDGES},
                                    expected=native)
            if not check:
                record['readings'] = dict(R2=dict(status='not decided', reason='M0(c)',
                                                  values=record['M0']['c'], conclusion=''))
                raise Refused('M0(c)')
            complete('M0(c)')
        import jax.numpy as jnp
        for label, edge in EDGES.items():
            device['edges'][label]['M2'] = single_operations(edge, chain(edge), jnp.asarray)
        complete('M2')
        if gpu:
            with tempfile.TemporaryDirectory(prefix='n13-k1-cause-') as temporary:
                destination = Path(temporary) / 'cpu.json'
                try:
                    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--cpu-worker', str(destination)],
                                   env=dict(os.environ, JAX_PLATFORMS='cpu'), check=True)
                except subprocess.CalledProcessError as error:
                    raise Refused(f'CPU control fails: worker exit {error.returncode}') from error
                record['cpu'] = json.loads(destination.read_text())
            complete('CPU M1 M2')
            record['M3'] = {}
            for label in EDGES:
                record['M3'][label] = {}
                for name in OPS:
                    rows = {side: record[side]['edges'][label]['M2'][name] for side in ('gpu', 'cpu')}
                    if any(row['signed_ulp'] for row in rows.values()):
                        outputs = {side: row['output_bits'] for side, row in rows.items()}
                        outputs['numpy'] = reference[label][name]
                        record['M3'][label][name] = exact_operation(
                            name, *rows['gpu']['operands_bits'], outputs)
            complete('M3')
            extra = port_extra()
            record['R3_extra'] = extra
            complete('R3 extra')
            readings = {label: reading(device['edges'][label]['M1'], reference[label],
                                      device['edges'][label]['M2'], record['cpu']['edges'][label],
                                      record['M3'][label]) for label in EDGES}
            factor = amplification(reference['E1']['o4'], reference['E1']['o7'])
            record['readings'] = dict(R1_R2=readings, R3=port_reading(
                readings['E1'], device['edges']['E1']['M1'], extra, factor), R4=dict(
                E2=readings['E2'], E3=readings['E3'],
                E2_factor_formula='Cb/(1+s) * ulp(s)/ulp(Cb)',
                E2_s_to_Cb_ulp_factor=float(fraction32(reference['E2']['o9']) /
                    (1 + fraction32(reference['E2']['o4'])) *
                    Fraction(2) ** ((((int(reference['E2']['o4'], 16) >> 23) & 255) -
                                     ((int(reference['E2']['o9'], 16) >> 23) & 255)))),
                conclusion=''))
            complete('R1 R2 R3 R4')
        record['completed'] = True
    except Refused as error:
        record['refusal'] = str(error)
        record.setdefault('readings', {})['R1_R2'] = {
            label: dict(status='not decided', reason=str(error), conclusion='')
            for label in EDGES}
        record['readings']['R3'] = dict(status='not decided', reason=str(error),
                                       conclusion='')
        record['readings']['R4'] = {label: record['readings']['R1_R2'][label]
                                    for label in ('E2', 'E3')}
        raise
    finally:
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    return record


def main():
    """Support one CPU-only subprocess or a fresh diagnostic output directory."""
    if len(sys.argv) == 3 and sys.argv[1] == '--cpu-worker':
        Path(sys.argv[2]).write_text(json.dumps(device_measurements(), allow_nan=False) + '\n')
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('gpu', 'cpu-plumbing'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.mode)


if __name__ == '__main__':
    main()
