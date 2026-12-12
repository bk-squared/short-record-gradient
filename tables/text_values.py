"""Recompute text quantities at their printed precision; list solver-only quantities."""
import csv
from decimal import Decimal, ROUND_HALF_EVEN
import json
import math
from pathlib import Path
import statistics
import sys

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


def settings(name):
    return json.loads(first('extrapolation/settings.csv', arm=name)['rungs'])


def crossing(name):
    values = sorted(settings(name), key=lambda r: r['T_ns'])
    failures = [r['T_ns'] for r in values if r['epsilon_tm110'] is None or r['epsilon_tm110'] > .01]
    passing = [r['T_ns'] for r in values if r['T_ns'] > max(failures, default=-math.inf)]
    return min(passing, default=math.inf)


def cavity_ratios():
    result = []
    reference = load('table1/cavity_tm110_floor.json')['B2']
    for board in (1, 2):
        for row in load(f'H_board{board}_h_tables.json')['H-e']['rows']:
            group = row['H_e']
            index = group['bin_indices'].index(reference[f'board_{board}']['nearest_bin_index'])
            if group['error_ge_10_floor'][0][index]:
                result.append(group['ratio'][0][index])
    result.extend(r['ratio'] for r in rows('cavity_other_modes.csv')
                  if r['parameter'] == 'ln_eps_r' and r['observable'] == 's11' and r['counts'])
    result.extend(r['ratio'] for r in rows('meep_law_round5.csv') if r['q_d'] == 1000 and r['counts'])
    result.extend(r['ratio'] for r in rows('meep_law_round6_q3000.csv') if r['counts'])
    result.extend(r['ratio'] for r in rows('openems_law.csv') if r['structure'] == 'cavity_q1000' and r['counts'])
    return result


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
        return rounded <= target
    if operator == '>=':
        return rounded >= target
    if operator == '<':
        return number < target
    if operator == '>':
        return number > target
    return rounded == target


def evaluate(expression):
    functions = dict(load_json=json.loads, load=load, rows=rows, first=first, files=files, settings=settings,
                     cavity_ratios=cavity_ratios, crossing=crossing, root_error=root_error, median=statistics.median,
                     pi=math.pi, log=math.log, log10=math.log10, exp=math.exp, ceil=math.ceil,
                     min=min, max=max, abs=abs, len=len, set=set, next=next, range=range,
                     str=str, float=float, complex=complex, sum=sum, sorted=sorted, ring_mode=ring_mode, numerical_audit=numerical_audit, band_response_error=band_response_error)
    return eval(expression, dict(__builtins__={}, **functions))


def main():
    failures, count, pending = [], 0, 0
    with (TABLES / 'text_values.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            label = row['id'] + ' ' + row['section'] + ': ' + row['quantity']
            if row['kind'] == 'iii':
                pending += 1
                print('RERUN ' + label + ' | ' + row['printed'] + ' | ' + row['source'])
                continue
            count += 1
            try:
                value = evaluate(row['expression'])
                same = matches(value, row['printed'])
            except Exception as error:
                failures.append(label + ': ' + repr(error))
                continue
            print(('OK ' if same else 'MISMATCH ') + label + f" | {value:.12g} | printed {row['printed']}")
            if not same:
                failures.append(label + f" computed {value:.16g}; printed {row['printed']}")
    for failure in failures:
        print('MISMATCH ' + failure)
    print(f'Text values: {count} checks; {len(failures)} mismatches; {pending} require a rerun')
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
