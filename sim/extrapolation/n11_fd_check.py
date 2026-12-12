''
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n11-fd-check-input-1'])

import argparse
import csv
import hashlib
import importlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from pf_primal_diag import compare_pole_order, historical, relative_difference

BASE = Path(__file__).resolve().parent.parent


def cell_order(rows):
    """Put P 55,156 first, retaining the stored order of every other cell."""
    first = [r for r in rows if int(r['steps']) == 55156 and r['channels'] == 'P']
    if len(first) != 1:
        raise ValueError('exactly one P 55156 cell is required')
    return first + [r for r in rows if r is not first[0]]


def reading(e, s, reorder):
    """Transcribe the desk's three readings without adding a gate."""
    if s > 1e-4 or reorder:
        return 'differences not formed'
    if e <= max(10*s, 1e-6):
        return 'stored value stands'
    return 'stored value wrong'


def differences(evaluate, y, dy, h0):
    """Return six direct calls, three central differences and Richardson R."""
    calls, derivatives = [], []
    for h in (h0, h0/2, h0/4):
        plus, minus = evaluate(y+h*dy), evaluate(y-h*dy)
        calls.append(dict(h=float(h), plus=plus, minus=minus))
        derivatives.append((plus-minus)/(2*h))
    d_half, d_quarter = derivatives[1:]
    s = relative_difference(d_half, d_quarter)
    richardson = (4*d_quarter-d_half)/3
    return dict(calls=calls, D=derivatives, s=s, R=richardson)


def pole_change(nominal, perturbed):
    """Record fixed-index changes and perturbed-to-nominal nearest partners."""
    result = compare_pole_order(nominal, perturbed)
    partners = result['nearest_partner']['reverse']['partner_indices']
    result['reorder'] = bool(np.any(partners != np.arange(len(perturbed))))
    return result


def sha256(path):
    """Hash a record's exact bytes without loading it into memory."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def measure_cell(stored, record_path, dt, frequencies, n3, x36, gate):
    """Evaluate the fixed R36 route directly and through one arm_a JVP."""
    import jax
    import jax.numpy as jnp

    n = int(stored['steps'])
    channels = 2 if stored['channels'] == 'P' else 5
    start = round(n/2)
    with np.load(record_path) as record:
        y, dy = record['y'][:, :channels], record['dy0'][:, :channels]
    if y.shape != (n, channels) or dy.shape != y.shape:
        raise ValueError('original record shape differs from the stored cell')
    model = x36.d1.identify(y, dt, start, n)
    fun, config = x36.make_pencil(y[start:], dt, model)
    yy, ddy = jnp.asarray(y), jnp.asarray(dy)
    s0, mask, status, arg, count = x36.rj.host_poles(
        lambda _: model.s, yy[start:], len(model.s), dt, frequencies)
    if int(status) != x36.rj.STATUS_OK:
        raise RuntimeError(f'host_poles status={int(status)}')

    def arm_a(v):
        """Use R36's fixed indices and poles_constant completion verbatim."""
        return x36.s11(x36.rj.completion(
            v, dt, frequencies, start, fun(v[start:]), mask, arg,
            mutation='poles_constant'), dt, frequencies)

    def scalar(value):
        ''
        return complex(np.asarray(jax.device_get(jax.block_until_ready(value)))[0])

    nominal_poles = np.asarray(fun(yy[start:]))
    nominal = scalar(arm_a(yy))
    perturbations = []

    def evaluate(v):
        """Evaluate A directly and inspect the same input's fixed-index poles."""
        value = scalar(arm_a(v))
        poles = np.asarray(fun(v[start:]))
        perturbations.append(dict(value=value, poles=poles,
                                  comparison=pole_change(nominal_poles, poles)))
        return value

    h0 = float(1e-5*np.linalg.norm(y)/np.linalg.norm(dy))
    if not np.isfinite(h0) or h0 <= 0:
        raise ValueError('h0 must be positive and finite')
    fd = differences(evaluate, yy, ddy, h0)
    for index, item in enumerate(perturbations):
        item.update(h=fd['calls'][index//2]['h'], sign=1 if index % 2 == 0 else -1)
    primal, tangent = jax.jvp(arm_a, (yy,), (ddy,))
    primal, tangent = scalar(primal), scalar(tangent)
    traced, _ = jax.jvp(lambda v: fun(v[start:]), (yy,), (ddy,))
    traced = np.asarray(jax.device_get(jax.block_until_ready(traced)))
    g36 = complex(float(stored['g_a_real']), float(stored['g_a_imag']))
    reference = complex(float(stored['reference_real']), float(stored['reference_imag']))
    e = relative_difference(g36, fd['R'])
    reordered = any(item['comparison']['reorder'] for item in perturbations)
    nominal_host = scalar(x36.s11(x36.rj.completion(
        yy, dt, frequencies, start, s0, mask, arg), dt, frequencies))
    return dict(cell=f"{stored['channels']} {n}", steps=n, channels=stored['channels'],
                route='R36', start=start, dt_s=dt, bin_hz=float(frequencies[0]),
                h0=h0, **fd, perturbations=perturbations, reorder=reordered,
                A=nominal, A_JVP=primal, p=relative_difference(primal, nominal),
                A_relative_difference_from_round36=relative_difference(
                    nominal, complex(gate['arm_a_s11_real'], gate['arm_a_s11_imag'])),
                g36=g36, e=e, g_node=tangent, e_node=relative_difference(tangent, fd['R']),
                reference=reference, R_relative_error=relative_difference(fd['R'], reference),
                stored_relative_error_a=float(stored['relative_error_a']),
                reading=reading(e, fd['s'], reordered),
                pencil_poles=dict(direct=nominal_poles, jvp_primal=traced,
                                  comparison=compare_pole_order(nominal_poles, traced)),
                pole_gate_value=float(np.max(abs(nominal_poles-model.s)/abs(model.s))),
                nominal_host=nominal_host,
                direct_relative_difference_from_host=relative_difference(nominal, nominal_host),
                rank=int(model.rank), n_kept=len(model.s), decimation=list(model.factors),
                model_D=int(model.D), configuration=config,
                round36_stored=dict(rank=int(stored['rank']), n_kept=int(stored['n_kept']),
                                    decimation=gate['configuration']['factors']),
                round36_difference=dict(rank=int(model.rank)-int(stored['rank']),
                    n_kept=len(model.s)-int(stored['n_kept']),
                    decimation_equal=list(model.factors)==gate['configuration']['factors']),
                host_poles=dict(status=int(status), count=int(count), mask=np.asarray(mask),
                                arg=np.asarray(arg)),
                record=dict(path=str(record_path), sha256=sha256(record_path)))


def save(out, rows, n3):
    """Atomically replace each receipt after every completed cell."""
    n3.write(out/'fd_check.json', rows)
    path = out/'fd_check.csv'
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['cell', 'p', 'e', 's', 'reading'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
    temporary.replace(path)


def run(args):
    """Read original records only, saving P 55,156 before the other 17 cells."""
    import jax
    jax.config.update('jax_enable_x64', True)
    with (BASE.parent/'data/round36_pencilad/arm_a.csv').open() as stream:
        cells = cell_order(list(csv.DictReader(stream)))
    if len(cells) != 18 or len({(r['steps'], r['channels']) for r in cells}) != 18:
        raise ValueError('18 distinct stored cells are required')
    for steps in sorted({int(row['steps']) for row in cells}):
        path = args.inputs/f'record_{steps}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'not found: {path}')
    plan = json.loads((args.inputs/'plan.json').read_text())
    with (BASE.parent/'data/round35_extrapfd/arm_x.csv').open() as stream:
        bin_index = int(next(csv.DictReader(stream))['bin_index'])
    frequencies = np.loadtxt(args.inputs/'bins_hz.txt')[[bin_index]]
    gates = json.loads((BASE/'round36_pencilad/gates.json').read_text())['rows']
    n3, x36 = historical()
    environment = dict(job=os.environ['JOB_ID'], node=os.environ['COMPUTE_NODE'],
                       hostname=platform.node(), python=platform.python_version(),
                       platform=platform.platform(), x64=jax.config.jax_enable_x64,
                       versions={name: importlib.import_module(name).__version__
                                 for name in ('jax', 'jaxlib', 'numpy', 'scipy')},
                       product_commit=n3.RFX_SHA, script_sha256=sha256(Path(__file__)),
                       devices=[str(device) for device in jax.devices()])
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    receipt = args.out/'fd_check.json'
    if receipt.is_file():
        rows = json.loads(receipt.read_text())
        for stored, row in zip(cells, rows):
            path = args.inputs/f"record_{stored['steps']}.npz"
            if (row['steps'] != int(stored['steps']) or row['channels'] != stored['channels']
                    or row['environment']['script_sha256'] != environment['script_sha256']
                    or row['record']['sha256'] != sha256(path)):
                raise ValueError('checkpoint provenance differs')
        if len(rows) > len(cells):
            raise ValueError('checkpoint has excess cells')
        mark = os.environ.get('RESUME_MARK')
        if rows and mark:
            Path(mark+'.tmp').write_text(str(rows[-1]['checkpoint_t']))
            os.replace(mark+'.tmp', mark)
        save(args.out, rows, n3)
    elif any(args.out.iterdir()):
        raise ValueError('output folder has no checkpoint receipt')
    for stored in cells[len(rows):]:
        tick = time.monotonic()
        gate = next(g for g in gates if g['steps']==int(stored['steps'])
                    and g['channels']==stored['channels'])
        row = measure_cell(stored, args.inputs/f"record_{stored['steps']}.npz",
                           plan['dt'], frequencies, n3, x36, gate)
        row.update(environment=environment, bin_index=bin_index, wall_s=time.monotonic()-tick,
                   checkpoint_t=int(time.time()))
        rows.append(row)
        save(args.out, rows, n3)
        print(stored['steps'], stored['channels'], 'done', flush=True)
        jax.clear_caches()


def main():
    ''
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--out', type=Path, default=Path(_public_input('n11-fd-check-input-1')))
    args = parser.parse_args()
    if not os.environ.get('JOB_ID') or not os.environ.get('COMPUTE_NODE'):
        parser.error('JOB_ID and COMPUTE_NODE are required')
    run(args)


if __name__ == '__main__':
    main()
