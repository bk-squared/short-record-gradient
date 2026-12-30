"""Recompute text quantities at their printed precision; list solver-only quantities."""
import argparse
import ast
import csv
from functools import lru_cache
from decimal import Decimal, ROUND_HALF_EVEN
import json
import math
from pathlib import Path
import statistics
import sys

from _dense import (cavity, dense, exceptions, gain, minimum_snr, noisy, parameter, passing_time,
                    port_cells, setting_range, shorter_differences, table_value, tau)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'


def load(name):
    return json.loads((DATA / name).read_text())


def rows(name, numeric=True):
    with (DATA / name).open(newline='') as stream:
        result = list(csv.DictReader(stream))
    if numeric:
        for row in result:
            for key, value in row.items():
                if value in ('True', 'False'):
                    row[key] = value == 'True'
                elif value not in ('inf', 'Infinity'):
                    try:
                        row[key] = float(value)
                    except (ValueError, TypeError):
                        pass
    return result


def first(name, **selection):
    return next(row for row in rows(name) if all(row[k] == v for k, v in selection.items()))


def files(pattern):
    return sorted(str(p.relative_to(DATA)) for p in DATA.glob(pattern))


def root_error(tolerance):
    lo, hi = 0., 100.
    for _ in range(100):
        mid = (lo + hi) / 2
        if (1 + mid) * math.exp(-mid) > tolerance:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@lru_cache(None)
def settings(name):
    return json.loads(first('extrapolation/settings.csv', arm=name)['rungs'])


def crossing(name):
    values = sorted(settings(name), key=lambda r: r['T_ns'])
    failures = [r['T_ns'] for r in values if r['epsilon_tm110'] is None or r['epsilon_tm110'] > .01]
    passing = [r['T_ns'] for r in values if r['T_ns'] > max(failures, default=-math.inf)]
    return min(passing, default=math.inf)


def every_step(added=False):
    cases = {
        'rfx_Q2607': ('TM110', 'TM210', 'TM120'),
        'rfx_Q5025': ('TM110', 'TM210', 'TM120'),
        'meep_Qd1000': ('TM',),
        'meep_Qd3000': ('TM',),
        'openems_QL582': ('TM110',),
    }
    if added:
        cases = {f'own_poles_Qd{q}': ('TM110', 'TM210', 'TM120') for q in (1000, 3000)}
    result = []
    for case, modes in cases.items():
        for mode in modes:
            row = load(f'error_every_step/row_{case}_{mode}.json')
            if (row['case'], row['mode']) != (case, mode) or not row['control_ok'] or row['times'] < 1:
                raise ValueError(f'Invalid record for {case} {mode}')
            if added:
                rates = row['alpha_per_window']
                if len(rates) != 3 or max(abs(v / rates[0] - 1) for v in rates) > .0025:
                    raise ValueError(f'Inconsistent decay rates for {case} {mode}')
            elif not row['controls'] or row['control_worst'] > .001:
                raise ValueError(f'Failed control for {case} {mode}')
            result.append(row)
    return result


def rms_deviations():
    groups = {}
    for row in every_step():
        case = row['case']
        curve = rows(f"error_every_step/curves/curve_{case}_{row['mode']}.csv")
        values = groups.setdefault(case.split('_')[0], [])
        values.extend((r['ratio'] - 1)**2 for r in curve)
    return [100 * math.sqrt(statistics.mean(group)) for group in groups.values()]


def mesh_change(mode):
    data = (load('n9_three_mesh/fig_n9_three_mesh_tm110.json') if mode == 'TM110' else
            load('n9_three_mesh/fig_n9_step3_two_mesh.json')[mode])
    samples = [{r['x']: r['rho'] for r in mesh['rows']} for mesh in data['meshes']]
    coarse, fine = samples[0], samples[-1]
    if coarse.keys() != fine.keys():
        raise ValueError('Unequal mesh comparison times')
    return 100 * max(abs(fine[t] / coarse[t] - 1) for t in coarse)


MESHES = ('0p5', '0p25', '0p167')


def dense_fit(mesh):
    result = load(f'one_pole_dense/judge_{mesh}.json')
    if result['mesh'] != mesh or not result['control_ok'] or result['failed_fits']:
        raise ValueError(f'Invalid single-pole fit on {mesh}')
    return result


def largest_shift(mesh):
    result = dense_fit(mesh)
    curve = rows(f'one_pole_dense/curve_{mesh}.csv')
    for n in (3, 5):
        value, time = result[f'largest_{n}']
        if not any(r['alpha_T'] == time and r[f'shift_{n}'] == value for r in curve):
            raise ValueError(f'Missing {n}-point extreme on {mesh}')
    return max(abs(r[k]) for r in curve for k in ('shift_3', 'shift_5'))


def objective_weights():
    samples = rows('onepole_scan_round39.csv')
    centre = []
    edges = []
    objective = []
    for r in samples:
        power = [abs(complex(r[f'S21_T_2.0_bin{i}_re'], r[f'S21_T_2.0_bin{i}_im']))**2 for i in range(3)]
        centre.append(power[1])
        edges.append(power[0] + power[2])
        objective.append(r['J_T_2.0'])
    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))
    cc, ce, ee = dot(centre, centre), dot(centre, edges), dot(edges, edges)
    cj, ej = dot(centre, objective), dot(edges, objective)
    determinant = cc*ee - ce*ce
    return (cj*ee - ej*ce)/determinant, (ej*cc - cj*ce)/determinant


def scene_input(name, path='cavity_rfx/e4_scene.py'):
    tree = ast.parse((ROOT / 'sim' / path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == name:
            value = node.value
            if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult) and isinstance(value.right, ast.Name) and value.right.id == 'MM':
                return ast.literal_eval(value.left) * scene_input('MM')
            return ast.literal_eval(value)
    raise KeyError(name)


def source_nodes(path, kind):
    tree = ast.parse((ROOT / 'sim' / path).read_text())
    return [node for node in ast.walk(tree) if isinstance(node, kind)]


def assigned(path, name):
    value, = (a.value for a in source_nodes(path, ast.Assign)
              if getattr(a.targets[0], 'id', '') == name)
    return value


def meep_slope():
    path = 'meep_2d/xm_meep.py'
    upper, = (k.value.value for k in source_nodes(path, ast.keyword)
              if k.arg == 'epsilon' and isinstance(k.value, ast.Constant))
    return upper - scene_input('EPS', path)


def circular_geometry(field):
    path = 'two_pole_circular/r32_common.py'
    if field == 'blocks':
        blocks, = (f for f in source_nodes(path, ast.FunctionDef) if f.name == 'blocks')
        x, y = (ast.literal_eval(loop.iter.args[0]) for loop in ast.walk(blocks) if isinstance(loop, ast.For))
        if x != y:
            raise ValueError('Unequal insert dimensions')
        return x
    x, y = scene_input('CENTRE_MM', path)
    a, b = (ast.literal_eval(k.value) for port in assigned(path, 'PORTS').elts
            for k in port.keywords if k.arg == 'xy')
    u, v = (a[0]-x, a[1]-y), (b[0]-x, b[1]-y)
    return math.degrees(math.acos((u[0]*v[0]+u[1]*v[1]) / (math.hypot(*u)*math.hypot(*v))))


def criterion(name):
    if name == 'decay':
        run, = (f for f in source_nodes('meep_2d/xm_round4.py', ast.FunctionDef) if f.name == 'run')
        return next(ast.literal_eval(v) for k, v in zip(run.args.kwonlyargs, run.args.kw_defaults) if k.arg == name)
    if name == 'dft':
        call, = (c for c in source_nodes('end_criteria/dft_stop.py', ast.Call) if getattr(c.func, 'id', '') == 'meep_rule')
        return ast.literal_eval(call.args[3])
    if name == 'floor':
        keep = assigned('error_every_step/common.py', 'keep')
        return ast.literal_eval(keep.right.comparators[0].left)
    if name == 'qualifies':
        test, = (k.value for k in source_nodes('filter_one_pole/r23_dl1.py', ast.keyword) if k.arg == name)
        fraction = ast.literal_eval(test.comparators[0].left)
        comparisons = rows('optimization/gradient_comparisons.csv')
        threshold = fraction * comparisons[0]['truth_gradient_norm']
        if any((r['truth_gradient_norm'] > threshold) != r['qualifies'] for r in comparisons):
            raise ValueError('Inconsistent gradient inclusion flags')
        return fraction
    path = 'end_criteria/s12_port_signal_stop.py'
    if name == 'interval':
        return ast.literal_eval(assigned(path, name).left)
    if name == 'power':
        return ast.literal_eval(assigned(path, 'stop').args[0].comparators[0].left)
    raise KeyError(name)


def design_input(name):
    return json.loads((ROOT / 'sim/single_pole/inputs' / name).read_text())


def previous_time_factor():
    path = rows('rule/R.csv')
    return statistics.median(b['T_s']*a['alpha_id']/6.64 for a, b in zip(path, path[1:]))


def numerical_audit(item):
    return next(r['recomputed'] for r in load('numbers_recompute/checks.json')['items'] if r['item'] == item)


def band_response_error(phase=False):
    import cmath
    data = load('numbers_recompute/b1pf.json')
    unpack = lambda z: complex(z['real'], z['imag'])
    ratios = [unpack(a)/unpack(b) for a, b in
              zip(data['methods']['P+F']['s'], data['per_bin']['reference_s'])]
    return max(abs(math.degrees(cmath.phase(z))) if phase else abs(20*math.log10(abs(z))) for z in ratios)


def ring_mode():
    return sorted((r for r in rows('n7_ring/curves.csv') if r['kind'] == 'resonance'
                   and math.pi*r['frequency']*r['T']/r['alphaT'] >= 500), key=lambda r: r['T'])


def matches(value, printed):
    operator = next((op for op in ('<=', '>=', '<', '>') if printed.startswith(op)), '')
    target = Decimal(printed[len(operator):])
    number = Decimal(str(value))
    if not number.is_finite():
        return False
    rounded = number.quantize(Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_EVEN)
    if operator == '<=':
        return number <= target
    if operator == '>=':
        return number >= target
    if operator == '<':
        return number < target
    if operator == '>':
        return number > target
    return rounded == target


def evaluate(expression):
    functions = dict(meep_slope=meep_slope, circular_geometry=circular_geometry, criterion=criterion, load_json=json.loads, load=load, rows=rows,
                     first=first, files=files, settings=settings, every_step=every_step, rms_deviations=rms_deviations, mesh_change=mesh_change,
                     meshes=MESHES, dense_fit=dense_fit, largest_shift=largest_shift, scene_input=scene_input, design_input=design_input, objective_weights=objective_weights,
                     previous_time_factor=previous_time_factor, crossing=crossing, root_error=root_error, median=statistics.median, cavity=cavity, dense=dense,
                     exceptions=exceptions, gain=gain, minimum_snr=minimum_snr, noisy=noisy, parameter=parameter, passing_time=passing_time,
                     port_cells=port_cells, setting_range=setting_range, shorter_differences=shorter_differences, table_value=table_value, tau=tau,
                     pi=math.pi, log=math.log, log10=math.log10, exp=math.exp, ceil=math.ceil,
                     min=min, max=max, abs=abs, len=len, set=set, next=next, range=range,
                     str=str, float=float, complex=complex, sum=sum, sorted=sorted, ring_mode=ring_mode, numerical_audit=numerical_audit, band_response_error=band_response_error)
    return eval(expression, dict(__builtins__={}, **functions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    failures, count, pending = [], 0, 0
    with (TABLES / 'text_values.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            label = row['id'] + ' ' + row['section'] + ': ' + row['quantity']
            if row['kind'] == 'iii':
                pending += 1
                print('RERUN ' + label + ' | ' + row['printed'] + ' | ' + row['source'])
                continue
            try:
                value = evaluate(row['expression'])
                same = matches(value, row['printed'])
            except Exception as error:
                failures.append(label + ': ' + repr(error))
                continue
            count += 1
            print(('OK ' if same else 'MISMATCH ') + label + f" | {value:.12g} | printed {row['printed']}")
            if not same:
                failures.append(label + f" computed {value:.16g}; printed {row['printed']}")
    for failure in failures:
        print('MISMATCH ' + failure)
    print(f'Text values: {count} checks; {len(failures)} mismatches; {pending} require a rerun')
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
