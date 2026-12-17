"""Comparator receipts only; no N-11 prediction or cause verdict is produced."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n11-comparator-input-1', 'n11-comparator-input-2', 'n11-comparator-input-3', 'n11-comparator-input-4'])

import argparse
import csv
import gc
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np

from n11_routes import historical, routes

def compare(value, stored, tolerance, **metadata):
    """Apply a relative comparison, with exact equality required for stored zero."""
    difference = abs(value-stored)
    relative = float(difference/abs(stored)) if abs(stored)>0 else (0. if difference==0 else float('inf'))
    return dict(**metadata,value=value,stored=stored,relative_difference=relative,
                tolerance=tolerance,passed=bool(np.isfinite(relative) and relative<=tolerance))


def compare_flag(value, stored, **metadata):
    """Require exact pole-count agreement flags, independently of raw values."""
    return dict(**metadata,value=value,stored=stored,passed=bool(value==stored))


def compare_error_image(value, stored, g_x_stored, g_ref, **metadata):
    """Compare errors with the absolute image of the stored-gradient bound."""
    check = compare(value,stored,1e-6,**metadata)
    difference = abs(value-stored)
    g_x_abs,g_ref_abs = abs(g_x_stored),abs(g_ref)
    bound = 1e-6*g_x_abs/g_ref_abs if g_ref_abs>0 else float('nan')
    check.update(absolute_difference=float(difference),bound=float(bound),
                 g_x_stored_abs=float(g_x_abs),g_ref_abs=float(g_ref_abs),
                 rule='',
                 passed=bool(np.isfinite(difference) and np.isfinite(bound) and difference<=bound))
    return check


def csv_rows(path):
    """Read the committed historical CSV without changing its values."""
    with path.open() as stream:
        return list(csv.DictReader(stream))


def fd_readings(path, cells):
    """Require one recognized FD reading for each of the 18 stored cells."""
    if path is None:
        raise ValueError('--fd-table is required')
    rows = csv_rows(Path(path))
    expected = {f'{channels} {steps}' for steps,channels in cells}
    readings = {r['cell']:r['reading'] for r in rows}
    if len(expected)!=18 or len(rows)!=18 or set(readings)!=expected:
        raise ValueError('FD table must cover all 18 stored cells exactly once')
    if not set(readings.values()) <= {'stored value stands','stored value wrong','differences not formed'}:
        raise ValueError('unrecognized FD table reading')
    return readings


def pencil_check(row, stored, tolerance, reading=None, partner=None, **metadata):
    """Keep every applicable inability to judge separate from numeric misses."""
    reasons = []
    if row['pencil_status']!='formed':
        reasons.append('pencil not formed (JVP primal)')
    if reading=='stored value wrong':
        reasons.append('stored value wrong')
    if reading=='differences not formed':
        reasons.append('stored value not checked')
    if partner is not None and partner['pencil_status']!='formed':
        reasons.append('stored-board2 partner pencil not formed (JVP primal)')
    if reasons:
        return dict(**metadata,route='pencil_error',status='cannot judge',passed=None,reasons=reasons)
    return compare(row['pencil_error'],stored,tolerance,route='pencil_error',**metadata)


def receipt(out, rows, checks, began, n3, failure=None, complete=False):
    """Save even failed and undefined cells before stopping."""
    cannot_judge = [{key:c[key] for key in ('record','steps','channels','route','reasons')}
                    for c in checks if c['passed'] is None]
    missed = any(c['passed'] is False for c in checks)
    passed = complete and bool(checks) and not missed and failure is None
    cells = ', '.join(f"{c['record']} {c['channels']} {c['steps']} {c['route']}" for c in cannot_judge)
    outcome = ('passed on formed checks; cannot judge: '+cells if cannot_judge else 'passed') if passed else (
        'missed' if missed else 'failed')
    n3.write(out/'comparator.json',dict(rows=rows,checks=checks,complete=complete,passed=passed,
             cannot_judge=cannot_judge,outcome=outcome,failure=failure,
             wall_s=time.perf_counter()-began,peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
             cpu_s=sum(resource.getrusage(resource.RUSAGE_SELF)[:2])))


def run(a):
    """Reproduce stored board 2 first, then N-8 d0.5 at every shared rung."""
    table = csv_rows(a.round36)
    readings = fd_readings(getattr(a,'fd_table',None),[(int(r['steps']),r['channels']) for r in table])
    import jax
    jax.config.update('jax_enable_x64',True)
    began = time.perf_counter()
    n3,x36 = historical()
    a.out.mkdir(parents=True,exist_ok=True)
    checks,rows = [],[]
    try:
        plan,y,dy,frequencies,tm = n3.read_input(a.stored)
        dt = plan['dt']
        selected = plan['identification']['selected']
        ns = [n for n in plan['completed_steps'] if n*dt*1e9<=52.59]
        if len(ns)!=9:
            raise ValueError(f'expected nine comparator rungs, got {ns}')
        _,reference = n3.plain(y,dy,dt,frequencies)
        raw_table = csv_rows(a.round35)
        if {(int(r['steps']),r['channels']) for r in table}!={(n,c) for n in ns for c in ('P','P+F')}:
            raise ValueError('round36 rung/channel coverage differs from the nine-rung ladder')
        n8_meta = json.loads((a.n8/'reference.json').read_text())
        n8_ident = json.loads((a.n8/'ident.json').read_text())
        if n8_meta['dt_s']!=dt or n8_ident['method_channels']!=['V_port','I','ez_far_antinode','ez_mid_centre','hy_corner']:
            raise ValueError('N8 sample clock or channel layout differs')
        with np.load(a.n8/'reference.npz') as z:
            y8,dy8 = z['y'],z['dy0']
        _,reference8 = n3.plain(y8,dy8,dt,frequencies)
        n3.write(a.out/'inputs.json',dict(stored=str(a.stored),n8=str(a.n8),stored_shape=y.shape,
             n8_shape=y8.shape,dt_s=dt,bin_index=tm,bin_hz=frequencies[tm],steps=ns,
             round36_sha256=hashlib.sha256(a.round36.read_bytes()).hexdigest(),
             round35_sha256=hashlib.sha256(a.round35.read_bytes()).hexdigest(),
             fd_table=str(a.fd_table),fd_table_sha256=hashlib.sha256(a.fd_table.read_bytes()).hexdigest(),product_commit=n3.RFX_SHA))
        for channels,count,name in [('P',2,'channels_2'),('P+F',5,'default')]:
            for n in ns:
                row = routes(y[:n,:count],dy[:n,:count],dt,frequencies,reference,
                             selected['f_hz'],selected['decay_per_s'],plan,n3,x36)
                row.update(record='stored-board2',steps=n,T_ns=n*dt*1e9,channels=channels)
                rows.append(row)
                old = json.loads((a.n3_results/f'{name}_rung_{n}.json').read_text())
                common = dict(record='stored-board2',steps=n,channels=channels)
                checks.append(compare(row['frozen_error'],old['epsilon_tm110'],1e-6,route='frozen_error',**common))
                old36 = next(r for r in table if int(r['steps'])==n and r['channels']==channels)
                checks.append(pencil_check(row,float(old36['relative_error_a']),1e-6,
                                          reading=readings[f'{channels} {n}'],**common))
                for label,pert in row['perturbed'].items():
                    old35 = next(r for r in raw_table if int(r['steps'])==n and r['channels']==channels and float(r['h'])==pert['eta'])
                    checks.extend([
                        compare_error_image(pert['raw_error'],float(old36['relative_error_x_'+label]),
                                complex(float(old35['g_x_real']),float(old35['g_x_imag'])),
                                complex(float(old35['reference_real']),float(old35['reference_imag'])),route='perturbed_error_'+label,
                                defined=pert['defined'],**common),
                        compare(pert['raw_gradient'],complex(float(old35['g_x_real']),float(old35['g_x_imag'])),1e-6,
                                route='perturbed_gradient_'+label,defined=pert['defined'],**common),
                        compare_flag(pert['same_count'],old36['same_count_x_'+label]=='True',route='same_count_'+label,**common)])
                n3.write(a.out/f'stored_{name}_{n}.json',row)
                receipt(a.out,rows,checks,began,n3)
                if any(c['passed'] is False for c in checks):
                    raise RuntimeError('stored comparator miss; stopping before any further cell')
                gc.collect()
        for n in ns:
            srow = next(r for r in rows if r['record']=='stored-board2' and r['channels']=='P' and r['steps']==n)
            plan8 = dict(plan,pulse=json.loads((a.n8/'build.json').read_text())['pulse'])
            sel8 = n8_ident['identification']['selected']
            row = routes(y8[:n,:2],dy8[:n,:2],dt,frequencies,reference8,sel8['f_hz'],sel8['decay_per_s'],plan8,n3,x36)
            row.update(record='n8-d0.5',steps=n,T_ns=n*dt*1e9,channels='P')
            rows.append(row)
            common = dict(record='n8-d0.5',steps=n,channels='P')
            checks.append(compare(row['frozen_error'],srow['frozen_error'],1e-3,route='frozen_error',**common))
            checks.append(pencil_check(row,srow['pencil_error'],1e-3,partner=srow,**common))
            for label,pert in row['perturbed'].items():
                stored = srow['perturbed'][label]
                checks.extend([
                    compare(pert['raw_error'],stored['raw_error'],1e-3,route='perturbed_error_'+label,defined=pert['defined'],**common),
                    compare(pert['raw_gradient'],stored['raw_gradient'],1e-3,route='perturbed_gradient_'+label,defined=pert['defined'],**common),
                    compare_flag(pert['same_count'],stored['same_count'],route='same_count_'+label,**common)])
            n3.write(a.out/f'n8_port_{n}.json',row)
            receipt(a.out,rows,checks,began,n3)
            if any(c['passed'] is False for c in checks):
                raise RuntimeError('N8 shared-rung comparator miss; stopping')
            gc.collect()
    except Exception as exc:
        receipt(a.out,rows,checks,began,n3,f'{type(exc).__name__}: {exc}')
        raise
    receipt(a.out,rows,checks,began,n3,complete=True)


def main():
    """Accept comparator inputs only; smoke imports and exits before data reads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--fd-table',type=Path)
    parser.add_argument('--stored',type=Path,default=Path(_public_input('n11-comparator-input-1')))
    parser.add_argument('--n8',type=Path,default=Path(_public_input('n11-comparator-input-2')))
    parser.add_argument('--n3-results',type=Path,default=Path(_public_input('n11-comparator-input-3')))
    parser.add_argument('--round36',type=Path,default=Path(__file__).resolve().parents[2]/'data/round36_pencilad/arm_a.csv')
    parser.add_argument('--round35',type=Path,default=Path(__file__).resolve().parents[2]/'data/round35_extrapfd/arm_x.csv')
    parser.add_argument('--out',type=Path,default=Path(_public_input('n11-comparator-input-4')))
    args = parser.parse_args()
    if args.smoke:
        n3,x36 = historical()
        print('N11_IMPORT_SMOKE',n3.RFX_SHA,x36.jax.__version__,x36.rd.__file__,flush=True)
        return
    if args.fd_table is None:
        parser.error('--fd-table is required')
    run(args)


if __name__=='__main__':
    main()
