"""Inspect direct and optional JVP primals with historical functions only."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['pf-primal-diag-input-1', 'pf-primal-diag-input-2'])

import argparse
import csv
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from n11_routes import historical

STEPS = 5246
BASE = Path(__file__).resolve().parent.parent


def relative_difference(value, reference):
    """Return |value-reference|/|reference|; zero against zero is zero."""
    difference = abs(value-reference)
    return float(difference/abs(reference)) if abs(reference)>0 else (0. if difference==0 else float('inf'))


def match_poles(reference, candidate):
    """Match each reference independently to its nearest candidate, allowing reuse.

    Relative differences are |candidate[j]-reference[i]|/|reference[i]|.
    The direction matters when counts differ; no one-to-one assignment is made.
    """
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.ndim!=1 or candidate.ndim!=1 or not len(reference) or not len(candidate):
        raise ValueError('pole sets must be nonempty one-dimensional arrays')
    indices = np.argmin(abs(reference[:,None]-candidate[None,:]),axis=1)
    differences = [relative_difference(candidate[j],pole) for pole,j in zip(reference,indices)]
    return dict(partner_indices=indices,relative_differences=differences,
                max_relative_difference=max(differences))


def pole_pairs(sets):
    """Record both nearest-partner directions for every pair of pole sets."""
    return {left+'__'+right:dict(forward=match_poles(sets[left],sets[right]),
                               reverse=match_poles(sets[right],sets[left]))
            for left,right in combinations(sets,2)}


def compare_pole_order(direct, traced):
    """Compare fixed indices and both nearest-partner directions without a gate."""
    direct, traced = np.asarray(direct), np.asarray(traced)
    if direct.shape!=traced.shape:
        raise ValueError('pole arrays must have the same shape')
    forward, reverse = match_poles(direct,traced), match_poles(traced,direct)
    differences = [relative_difference(b,a) for a,b in zip(direct,traced)]
    return dict(relative_differences=differences,max_relative_difference=max(differences),
                reordered_indices=np.flatnonzero(forward['partner_indices']!=np.arange(len(direct))),
                nearest_partner=dict(forward=forward,reverse=reverse))


def jvp_gate_diagnostics(fun, arm_a, yy, dy, start, model_poles, nominal):
    ''
    import jax
    import jax.numpy as jnp
    direct_poles = np.asarray(fun(yy[start:]))
    direct = np.asarray(arm_a(yy))
    primal, tangent = jax.jvp(arm_a,(yy,),(jnp.asarray(dy),))
    primal, tangent = jax.device_get(jax.block_until_ready((primal,tangent)))
    del tangent
    traced_poles, tangent = jax.jvp(lambda v:fun(v[start:]),(yy,),(jnp.asarray(dy),))
    traced_poles, tangent = jax.device_get(jax.block_until_ready((traced_poles,tangent)))
    del tangent
    return dict(pole_gate_value=float(np.max(abs(direct_poles-model_poles)/abs(model_poles))),
                direct_arm_a=dict(value=direct,relative_difference_from_nominal=float(np.max(abs(direct-nominal)/abs(nominal)))),
                jvp_primal=dict(value=primal,relative_difference_from_nominal=float(np.max(abs(primal-nominal)/abs(nominal)))),
                pencil_poles=dict(direct=direct_poles,jvp_primal=traced_poles,
                                  comparison=compare_pole_order(direct_poles,traced_poles)))


def record_difference(path, y):
    """Compare both port channels of the historical record with the input prefix."""
    if path is None or not path.is_file():
        return dict(path=None if path is None else str(path),status='not found')
    with np.load(path) as record:
        old = record['y'][:,:2]
    current = y[:,:2]
    if old.shape!=current.shape:
        raise ValueError('round36 record and prefix shapes differ')
    return dict(path=str(path),status='found',shape=list(old.shape),
                max_absolute_difference=float(np.max(abs(old-current))),
                channel_max_absolute_difference=np.max(abs(old-current),axis=0))


def measure(y, dt, frequencies, route, n3, x36, dy=None, jvp=False):
    """Call the selected historical identification and round-36 primal paths."""
    import jax.numpy as jnp
    n = len(y)
    start = round(.5*n)
    if route=='R36':
        model = x36.d1.identify(y,dt,start,n)
    else:
        arm = dict(n3.DEFAULT,name='default' if y.shape[1]==5 else 'channels_2')
        arm['channels'] = y.shape[1]
        with n3.settings(arm) as rd:
            model = rd.identify(y,dt,start,n,freq_max=12e9,guard=.9,sv_rel=1e-6,unit_tol=1e-6)
    fun,config = x36.make_pencil(y[start:],dt,model)
    yy = jnp.asarray(y)
    s0,mask,status,arg,count = x36.rj.host_poles(lambda _:model.s,yy[start:],len(model.s),dt,frequencies)
    pencil = fun(yy[start:])
    poles = dict(model=np.asarray(model.s),P=np.asarray(pencil),s0=np.asarray(s0))
    host = dict(mask=np.asarray(mask),status=int(status),count=int(count),arg=np.asarray(arg))
    result = dict(route=route,rank=int(model.rank),n_kept=len(model.s),
                  decimation=list(model.factors),D=int(model.D),configuration=config,
                  poles=poles,pole_pairs=pole_pairs(poles),host_poles=host)
    if int(status)!=x36.rj.STATUS_OK:
        raise RuntimeError(f'host_poles status={int(status)}')
    nominal = complex(np.asarray(x36.s11(
        x36.rj.completion(yy,dt,frequencies,start,s0,mask,arg),dt,frequencies))[0])
    values = dict(s0_nominal=nominal)
    for name,p,mutation in [('P',pencil,None),('P_poles_constant',pencil,'poles_constant'),
                            ('model',model.s,None)]:
        kwargs = {} if mutation is None else dict(mutation=mutation)
        values[name] = complex(np.asarray(x36.s11(
            x36.rj.completion(yy,dt,frequencies,start,p,mask,arg,**kwargs),dt,frequencies))[0])
    result['s11'] = {name:dict(value=value,relative_difference_from_nominal=relative_difference(value,nominal))
                     for name,value in values.items()}
    if jvp:
        def arm_a(v):
            """Use the original fixed pencil with the VP correction disabled."""
            return x36.s11(x36.rj.completion(v,dt,frequencies,start,fun(v[start:]),mask,arg,
                                           mutation='poles_constant'),dt,frequencies)
        result['jvp_gate'] = jvp_gate_diagnostics(fun,arm_a,yy,dy,start,model.s,np.asarray([nominal]))
    return result


def run(args):
    """Write selected cells without applying a comparator or judging a gate."""
    import jax
    jax.config.update('jax_enable_x64',True)
    args.out.mkdir(parents=True,exist_ok=False)
    n3,x36 = historical()
    plan,y,dy,frequencies,tm = n3.read_input(args.stored)
    steps = args.steps
    with (BASE/'round35_extrapfd/arm_x.csv').open() as stream:
        bins = {int(row['bin_index']) for row in csv.DictReader(stream) if int(row['steps'])==steps}
    if bins!={tm}:
        raise ValueError('stored bin differs from round 35')
    with (BASE/'round36_pencilad/arm_a.csv').open() as stream:
        stored = {row['channels']:dict(rank=int(row['rank']),n_kept=int(row['n_kept']))
                  for row in csv.DictReader(stream) if int(row['steps'])==steps}
    if steps>len(y) or steps<=0:
        raise ValueError('steps must select a nonempty stored prefix')
    output = dict(steps=steps,start=round(.5*steps),dt_s=plan['dt'],bin_index=tm,
                  bin_hz=float(frequencies[tm]),stored=str(args.stored),cells=[],cross_route={},
                  job=os.environ['JOB_ID'],conclusion='')
    if args.jvp:
        import json
        with (BASE/'round36_pencilad/gates.json').open() as stream:
            historical_gates = json.load(stream)['rows']
        output['round36_record'] = record_difference(args.round36_record,y[:steps])
    for channels,count in [('P',2),('P+F',5)]:
        if args.channels is not None and args.channels!=channels:
            continue
        models = {}
        for route in (('N11','R36') if args.jvp else ('R36','N11')):
            kwargs = dict(dy=dy[:steps,:count],jvp=True) if args.jvp else {}
            row = measure(y[:steps,:count],plan['dt'],frequencies[[tm]],route,n3,x36,**kwargs)
            row.update(channels=channels,round36_stored=stored[channels])
            if args.jvp:
                old = next(r for r in historical_gates if r['steps']==steps and r['channels']==channels)
                row['round36_stored']['decimation'] = old['configuration']['factors']
                row['round36_difference'] = dict(rank=row['rank']-stored[channels]['rank'],
                    n_kept=row['n_kept']-stored[channels]['n_kept'],
                    decimation_equal=row['decimation']==old['configuration']['factors'])
            output['cells'].append(row)
            models[route] = row
            n3.write(args.out/'diag.json',output)
            if args.jvp:
                for item in ('pole_gate','direct_arm_a','jvp_primal','pencil_poles','historical_record'):
                    print('DIAG_COMPLETE',channels,route,item,flush=True)
            else:
                print('DIAG_COMPLETE',channels,route,flush=True)
            jax.clear_caches()
        output['cross_route'][channels] = {
            name:dict(R36_to_N11=match_poles(models['R36']['poles'][name],models['N11']['poles'][name]),
                      N11_to_R36=match_poles(models['N11']['poles'][name],models['R36']['poles'][name]))
            for name in ('model','P','s0')}
        n3.write(args.out/'diag.json',output)


def main():
    """Accept the stored record and refuse reuse of a diagnostic destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stored',type=Path,default=Path(_public_input('pf-primal-diag-input-1')))
    parser.add_argument('--steps',type=int,default=STEPS)
    parser.add_argument('--channels',choices=('P','P+F'))
    parser.add_argument('--jvp',action='store_true')
    parser.add_argument('--round36-record',type=Path)
    parser.add_argument('--out',type=Path,default=Path(_public_input('pf-primal-diag-input-2'))/f"diag-pf-primal-{os.environ.get('JOB_ID','unset')}")
    args = parser.parse_args()
    if not os.environ.get('JOB_ID'):
        parser.error('JOB_ID is required')
    run(args)


if __name__=='__main__':
    main()
