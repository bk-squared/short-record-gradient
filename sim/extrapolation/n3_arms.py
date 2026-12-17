"""Compare the nominal fits, sweep settings and noise, and check the reference pole."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n3-arms-rfx-sha'])

import argparse
import contextlib
import csv
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import time
from types import SimpleNamespace

import numpy as np

RFX_SHA = _public_input('n3-arms-rfx-sha')
DEFAULT = dict(channels=5, sv_rel=1e-6, pencil=.33, spp=4., window=.5, snr=math.inf, seed=0)
def write(path, value):
    """Atomically save strict JSON with explicit infinity strings."""
    def clean(v):
        if isinstance(v, dict):
            return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v, (tuple,list,np.ndarray)):
            return [clean(x) for x in v]
        if isinstance(v, np.generic):
            return clean(v.item())
        if isinstance(v, complex):
            return dict(real=v.real,imag=v.imag)
        if isinstance(v, float) and not math.isfinite(v):
            return 'Infinity' if v > 0 else ('-Infinity' if v < 0 else 'NaN')
        return v
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)
    mark = os.environ.get('CHECKPOINT_MARK')
    if mark:
        Path(mark+'.tmp').write_text(str(int(time.time())))
        os.replace(mark+'.tmp',mark)


def arms():
    """Enumerate unique one-setting arms, retaining all five noiseless seeds."""
    rows = [dict(name='default',family='channels',**DEFAULT)]
    for family,key,values in [('channels','channels',[2]),('rank','sv_rel',[1e-4,1e-5,1e-7,1e-8]),
            ('pencil','pencil',[.2,.25,.4,.5]),('decimation','spp',[3.,6.,8.]),
            ('window','window',[.25,.4,.6,.75])]:
        for value in values:
            rows.append(dict(name=f'{key}_{value:g}',family=family,**{**DEFAULT,key:value}))
    for snr in [math.inf,80.,60.,40.,30.,20.]:
        for seed in range(5):
            rows.append(dict(name=f'noise_{snr:g}_seed{seed}',family='noise',**{**DEFAULT,'snr':snr,'seed':seed}))
    for snr in (80., 60., 40., 30., 20.):
        for seed in range(5):
            rows.append(dict(name=f'noise_matched_{snr:g}_seed{seed}', family='noise_matched',
                             **{**DEFAULT, 'snr': snr, 'seed': seed,
                                'sv_rel': float(np.float64(10.) ** (-np.float64(snr) / 20.))}))
    return rows


def t_one_percent(rows):
    """First rung whose entire suffix has finite TM110 error at most 0.01."""
    ordered = sorted(rows,key=lambda r:r['steps'])
    for i,row in enumerate(ordered):
        if all(math.isfinite(float(r['epsilon_tm110'])) and float(r['epsilon_tm110'])<=.01 for r in ordered[i:]):
            return float(row['T_ns'])
    return math.inf


@contextlib.contextmanager
def settings(arm):
    """Vary the product's pencil global and decimation target, restoring both."""
    rd = importlib.import_module('rfx.ringdown')
    oldp,oldplan = rd.PENCIL_PARAMETER,rd.decimation_plan
    rd.PENCIL_PARAMETER = arm['pencil']
    if arm['spp'] != 4:
        def plan(n,dt,fmax):
            """Keep the original guard and capacity, changing only the target."""
            h = rd._harminv
            if n < h._MIN_PENCIL_SAMPLES:
                return (),n
            columns = h._pencil_columns(n,rd.PENCIL_PARAMETER)
            capacity = min(rd.HARMINV_MAX_MODES+1,columns,n-columns)
            factors = []
            if 1/dt > h.DECIMATION_GUARD*fmax:
                target = int(1/dt/(arm['spp']*fmax))
                for factor in h._decimation_factors(target):
                    kept = (n+factor-1)//factor-2*h._FIR_HALF_OUTPUT_SAMPLES
                    columns = h._pencil_columns(kept,rd.PENCIL_PARAMETER)
                    if kept < h._MIN_PENCIL_SAMPLES or min(columns,kept-columns)<capacity:
                        break
                    factors.append(factor)
                    n = kept
            return tuple(factors),int(n)
        rd.decimation_plan = plan
    try:
        yield rd
    finally:
        rd.PENCIL_PARAMETER,rd.decimation_plan = oldp,oldplan


def to_s(c,dt,f):
    """Use the original driven-port observable and half-step I alignment."""
    import jax.numpy as jnp
    from rfx.probes.probes import driven_port_reflection
    return driven_port_reflection(c[:,0],c[:,1]*jnp.exp(1j*jnp.pi*jnp.asarray(f)*dt),50.)


def plain(y,dy,dt,f):
    """Product DFT and JVP of S11 for the ln epsilon tangent."""
    import jax
    import jax.numpy as jnp
    rd = importlib.import_module('rfx.ringdown')
    c,dc = [rd.plain_dft(v[:,:2],dt,f) for v in (y,dy)]
    s,g = jax.jvp(lambda x:to_s(x,dt,f),(jnp.asarray(c),),(jnp.asarray(dc),))
    return np.asarray(s),np.asarray(g)


def fit(y,dy,dt,f,start,arm):
    """Differentiate the pinned product completion with every retained pole."""
    import jax
    import jax.numpy as jnp
    from rfx import _ringdown_jax as rj
    began = time.perf_counter()
    with settings(arm) as rd:
        model = rd.identify(y,dt,start,len(y),freq_max=12e9,guard=.9,sv_rel=arm['sv_rel'],unit_tol=1e-6)
    identify_s = time.perf_counter()-began
    if not np.any((model.s.imag/(2*np.pi)>=f.min()) & (model.s.imag/(2*np.pi)<=f.max())):
        raise ValueError('no pole kept in the evaluated band')
    yy = jnp.asarray(y)
    poles,mask,status,arg,count = rj.host_poles(lambda _:model.s,yy[start:],len(model.s),dt,f)
    if int(status)!=rj.STATUS_OK:
        raise ValueError(f'host_poles status={int(status)}')
    def fun(v):
        return to_s(rj.completion(v,dt,f,start,poles,mask,arg),dt,f)
    s,g = jax.jvp(fun,(yy,),(jnp.asarray(dy),))
    s,g = jax.device_get(jax.block_until_ready((s,g)))
    if not np.isfinite(g).all():
        raise ValueError('completion gradient is not finite')
    result = dict(poles=model.s,n_poles=len(model.s),rank=model.rank,decimation=model.factors,
                  identify_s=identify_s,fit_wall_s=time.perf_counter()-began)
    del yy,poles,mask,arg,model
    jax.clear_caches()
    gc.collect()
    return np.asarray(s),np.asarray(g),result


def measure_rung(y,dy,dt,f,gr,tm,n,arm,plan=None,completed=True,*,w2='raise'):
    "\n    epsilon_tm110 = |g[tm]-gr[tm]| / |gr[tm]|, the gradient error at TM110 against the reference there\n    reading's per-bin array, and epsilon_band is its maximum, max_band |g-gr| / max_band |gr|.\n    "
    began = time.perf_counter()
    row = dict(steps=n,T_ns=n*dt*1e9,arm=arm['name'],epsilon_tm110=math.inf,epsilon_band=math.inf,
               check='WE',check_formed=False,check_accepts=False,check_value=math.inf,n_poles=0)
    try:
        if completed:
            s,g,info = fit(y[:n],dy[:n],dt,f,round(n*arm['window']),arm)
        else:
            s,g = plain(y[:n],dy[:n],dt,f)
            info = dict(poles=[],n_poles=0)
        e = abs(g-gr)/np.max(abs(gr))
        row.update(info,epsilon_tm110=float(abs(g[tm]-gr[tm])/abs(gr[tm])),epsilon_band=float(e.max()),
                   gradient=g,s11=s,epsilon_per_bin=e,reference_gradient=gr,frequencies_hz=f)
        if completed:
            start = round(n*arm['window']/2)
            if plan is not None:
                pulse = plan['pulse']
                t = np.arange(n)*dt
                u = (t-pulse['t0_s'])/pulse['tau_s']
                x = abs(-2*u*np.exp(-u*u))
                row['source_ratio_early'] = float(x[start:].max()/x.max())
            if row.get('source_ratio_early',0) > 1e-6:
                row['check'] = 'W2'
                if w2 == 'record':
                    row['check_failure'] = 'W2 not implemented'
                    row.update(wall_s=time.perf_counter()-began,
                               peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                    return row
                raise RuntimeError('W2 gradient route is not implemented; cannot substitute a different witness')
            try:
                _,ge,early = fit(y[:n],dy[:n],dt,f,start,arm)
                rd = importlib.import_module('rfx.ringdown')
                ctx = SimpleNamespace(plan=SimpleNamespace(spec=rd.RingdownSpec(window_start=arm['window']),source_ratio_long=row.get('source_ratio_early',0)))
                result = rd.RingdownForwardResult(None,None,None,None,None,None,np.zeros(2,dtype=int),None,
                             np.array([info['n_poles'],early['n_poles']]),np.array([info['n_poles'],early['n_poles']]),ctx)
                witness = rd.gradient_witness(g,ge,ringdown=result)._asdict()
                row.update(check_value=witness['value'],check_accepts=witness['ok'],check_formed=witness['judged'],
                           witness=witness,early_n_poles=early['n_poles'],early_gradient=ge)
            except (ValueError,np.linalg.LinAlgError) as exc:
                row['check_failure'] = f'{type(exc).__name__}: {exc}'
    except (ValueError,np.linalg.LinAlgError) as exc:
        row.update(failure=f'{type(exc).__name__}: {exc}',epsilon_tm110=math.inf,epsilon_band=math.inf,check_accepts=False)
    row.update(wall_s=time.perf_counter()-began,peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    return row


def read_input(src):
    """Read only the verified stored simulation and frozen bins."""
    plan = json.loads((src/'plan.json').read_text())
    with np.load(src/'reference.npz') as z:
        y,dy = z['y'],z['dy0']
    f = np.loadtxt(src/'bins_hz.txt')
    if hashlib.sha256((src/'bins_hz.txt').read_bytes()).hexdigest()!=plan['bins_sha256']:
        raise ValueError('frozen bin SHA mismatch')
    tm = int(np.argmin(abs(f-plan['identification']['selected']['f_hz'])))
    return plan,y,dy,f,tm


def run(a):
    """Resume atomic rung outputs, and refuse arms before a comparator receipt."""
    import jax
    jax.config.update('jax_enable_x64',True)
    if a.disk:
        from n3_storage import verify_storage
        verify_storage(a.disk)
    began = time.perf_counter()
    out = a.out
    out.mkdir(parents=True,exist_ok=True)
    plan,y,dy,f,tm = read_input(a.data)
    dt = plan['dt']
    cache = out/'direct_reference.npz'
    if cache.exists():
        with np.load(cache) as z:
            gr = z['gradient']
    else:
        _,gr = plain(y,dy,dt,f)
        np.savez(cache,gradient=gr,frequencies_hz=f)
    if a.phase=='comparator':
        facts = {}
        with np.load(a.data/'record_275777.npz') as z:
            facts.update(prefix_y_max_abs=float(np.max(abs(z['y']-y[:275777]))),
                         prefix_dy0_max_abs=float(np.max(abs(z['dy0']-dy[:275777]))))
            with np.load(a.data/'reference.npz') as ref:
                facts['prefix_dy1_max_abs'] = float(np.max(abs(z['dy1']-ref['dy1'][:275777])))
        write(out/'assumptions.json',facts)
        chosen = arms()[:2]
    elif a.phase=='arms':
        receipt = json.loads((out/'comparator.json').read_text())
        if not receipt['within_FACT_rounding']:
            raise RuntimeError('comparator gate did not pass')
        chosen = [r for r in arms() if r['name'] not in ('default','channels_2')]
        if a.arm:
            chosen = [r for r in chosen if r['name']==a.arm]
    else:
        raise ValueError(a.phase)
    steps = plan['completed_steps']
    if a.part == 'short':
        steps = steps[:-1]
    elif a.part == 'long':
        steps = steps[-1:]
    for arm in chosen:
        yy = y[:,:arm['channels']]
        ddy = dy[:,:arm['channels']]
        if math.isfinite(arm['snr']):
            sigma = np.sqrt(np.mean(y[round(27578/2):27578]**2,axis=0))*10**(-arm['snr']/20)
            noise = np.random.default_rng(arm['seed']).normal(size=y.shape)
            yy = y+noise*sigma
            write(out/(arm['name']+'_noise.json'),dict(sigma=sigma,seed=arm['seed'],snr=arm['snr'],draw_shape=y.shape,
                  calibration_steps=[round(27578/2),27578],tangent_noise=0))
            del noise
        for n in steps:
            path = out/f"{arm['name']}_rung_{n}.json"
            if path.exists():
                resume = os.environ.get('RESUME_MARK')
                if resume:
                    Path(resume+'.tmp').write_text(str(int(path.stat().st_mtime)))
                    os.replace(resume+'.tmp',resume)
                continue
            row = measure_rung(yy,ddy,dt,f,gr,tm,n,arm,plan)
            row.update(settings=arm,product_commit=RFX_SHA,job=os.environ.get('JOB_ID'))
            write(path,row)
            print('RUNG',arm['name'],n,row['epsilon_tm110'],row['epsilon_band'],row.get('identify_s'),row['wall_s'],flush=True)
        del yy,ddy
        gc.collect()
    if a.phase=='comparator':
        compared = []
        for channels,name in [('P+F','default'),('P','channels_2')]:
            stored = {int(r['steps']):r for r in csv.DictReader((Path(__file__).parent/'comparator.csv').open()) if r['channels']==channels}
            for n in plan['completed_steps']:
                r = json.loads((out/f'{name}_rung_{n}.json').read_text())
                old = stored.get(n)
                compared.append(dict(arm=name,steps=n,T_ns=r['T_ns'],epsilon_tm110=r['epsilon_tm110'],epsilon_band=r['epsilon_band'],
                     stored_epsilon=None if old is None else float(old['relative_error_m']),
                     difference=None if old is None else float(r['epsilon_tm110'])-float(old['relative_error_m'])))
        default = [r for r in compared if r['arm']=='default']
        port = [r for r in compared if r['arm']=='channels_2' and 12<=r['T_ns']<=53]
        gates = dict(default_late_band=all(float(r['epsilon_band'])<=.01 for r in default if r['T_ns']>=26),
                     default_26ns_tm110=round(100*float(next(r for r in default if r['steps']==27578)['epsilon_tm110']),1)==.5,
                     default_10_25ns=all(.0105<=float(r['epsilon_tm110'])<=.0265 for r in default if 10<=r['T_ns']<=25.01),
                     port_12_53ns=all(.095<=float(r['epsilon_tm110'])<=.425 for r in port))
        write(out/'comparator.json',dict(rows=compared,FACT_rounding_checks=gates,within_FACT_rounding=all(gates.values()),
              wall_s=time.perf_counter()-began,peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        if not all(gates.values()):
            raise RuntimeError('comparator differs from FACT; no varied arm may run')
    if not a.part and not a.defer_summary:
        summarize(out,plan)


def group(arm):
    if not math.isfinite(arm['snr']):
        return 'settings'
    return 'fixed' if arm['family'] == 'noise' else 'matched'


def pieces(a):
    """Run serial children so completed arms release all allocator and JAX state."""
    from n3_storage import disk_command
    if not json.loads((a.out/'comparator.json').read_text())['within_FACT_rounding']:
        raise RuntimeError('comparator gate did not pass')
    steps = json.loads((a.data/'plan.json').read_text())['completed_steps']
    names = []
    for arm in arms()[2:]:
        if group(arm) != a.group:
            continue
        name = arm['name']
        names.append(name)
        parts = [('short', steps[:-1]), ('long', steps[-1:])] if a.group == 'fixed' else [('all', steps)]
        for part, lengths in parts:
            paths = [a.out/f'{name}_rung_{n}.json' for n in lengths]
            if all(path.is_file() for path in paths):
                continue
            cmd = [_public_sys.executable, str(Path(__file__).resolve()), '--phase', 'arms',
                   '--data', str(a.data), '--out', str(a.out), '--arm', name, '--part', part,
                   '--n3-arms-rfx-sha', RFX_SHA]
            if part == 'long':
                cmd = disk_command(cmd, a.out)
            subprocess.run(cmd, check=True)
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
    write(a.out/f'{a.group}.json', dict(arms=names, steps=steps))


def summarize(out,plan,*,complete=False):
    """Write one arm summary, preserving infinite suffix failures."""
    rows = []
    refpath = out/'reference_check.json'
    refcheck = json.loads(refpath.read_text()) if refpath.exists() else {}
    reference_pole = refcheck.get('selected',{}).get('reference') if refcheck.get('P_b_reference_usable') else None
    if complete:
        if not json.loads((out/'comparator.json').read_text())['within_FACT_rounding']:
            raise ValueError('Failed comparator gate')
        if not reference_pole:
            raise ValueError('A usable reference pole is required for the final summary')
        for arm in arms():
            for n in plan['completed_steps']:
                path = out/f"{arm['name']}_rung_{n}.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
    accurate = []
    for arm in arms():
        files = [out/f"{arm['name']}_rung_{n}.json" for n in plan['completed_steps']]
        if not complete and not all(p.exists() for p in files):
            continue
        rungs = [json.loads(p.read_text()) for p in files]
        if complete:
            for path, n, r in zip(files, plan['completed_steps'], rungs):
                if (r['arm'], r['steps'], r['product_commit']) != (arm['name'], n, RFX_SHA):
                    raise ValueError(f'Inconsistent rung {path}')
        if reference_pole:
            for path,r in zip(files,rungs):
                if r.get('poles'):
                    poles = [complex(v['real'],v['imag']) for v in r['poles']]
                    p = min(poles,key=lambda s:abs(s.imag/(2*np.pi)-reference_pole['physical_frequency_hz']))
                    df = abs(p.imag/(2*np.pi)-reference_pole['physical_frequency_hz'])/(reference_pole['alpha_per_s']/(2*np.pi))
                    da = abs(-p.real/reference_pole['alpha_per_s']-1)
                    r.update(nearest_tm110_frequency_hz=p.imag/(2*np.pi),nearest_tm110_alpha_per_s=-p.real,
                             pole_frequency_error_halfwidths=df,pole_decay_relative_error=da,
                             pole_within_P_b_bars=df<=.1 and da<=.01)
                    write(path,r)
                    if not arm['family'].startswith('noise') and float(r['epsilon_tm110']) <= .01:
                        accurate.append((df, da))
        t = t_one_percent(rungs)
        at = next((r for r in rungs if r['T_ns']==t),None)
        ratios = [float(r['check_value'])/float(r['epsilon_tm110']) for r in rungs
                  if math.isfinite(float(r['epsilon_tm110'])) and float(r['epsilon_tm110'])>.01 and r['check_formed']]
        rows.append(dict(arm=arm['name'],family=arm['family'],T_1percent_ns=t,poles_at_T_1percent=None if at is None else at['n_poles'],
             accepted=sum(r['check_accepts'] for r in rungs),check_failures=sum(not r['check_formed'] for r in rungs),
             identification_failures=sum('failure' in r for r in rungs),P_d_min_ratio=min(ratios,default=math.inf),
             P_d_below_point3=sum(v<.3 for v in ratios),
             P_b_accurate_gradient_wrong_pole=sum(float(r['epsilon_tm110'])<=.01 and r.get('pole_within_P_b_bars') is False for r in rungs),
             P_b_inaccurate_gradient_right_pole=sum(float(r['epsilon_tm110'])>.01 and r.get('pole_within_P_b_bars') is True for r in rungs)))
    if rows:
        with (out/'arms.csv').open('w') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = dict(arms=rows)
    times = {r['arm']: r['T_1percent_ns'] for r in rows}
    medians = {}
    for family in ('noise', 'noise_matched'):
        for level in (80, 60, 40, 30, 20):
            label = f'{family}_{level}'
            seeds = [f'{label}_seed{i}' for i in range(5)]
            if all(name in times for name in seeds):
                medians[label] = statistics.median(times[name] for name in seeds)
    summary['median_T_1percent_ns'] = medians
    counts = [r['poles_at_T_1percent'] for r in rows
              if not r['family'].startswith('noise') and r['poles_at_T_1percent'] is not None]
    if counts:
        summary['noiseless_poles_at_T_1percent'] = dict(min=min(counts), max=max(counts))
    if accurate:
        summary['accurate_noiseless_max'] = dict(pole_frequency_error_halfwidths=max(x[0] for x in accurate),
                                                pole_decay_relative_error=max(x[1] for x in accurate))
    write(out/'summary.json',summary)


def reference(a):
    ''
    from n3_reference import identify_window,select_pole,BASEBAND_HZ
    plan,y,dy,f,tm = read_input(a.data)
    del dy
    selected = plan['identification']['selected']
    alpha = 1/plan['tau_s']; dt = plan['dt']
    te = plan['pulse']['t0_s']+plan['pulse']['cutoff']*plan['pulse']['tau_s']
    centre = selected['f_hz']-.2e9
    a.out.mkdir(parents=True,exist_ok=True)
    fitted = {}
    for name,bounds,c,full in [('reference',(2.,8.),centre,False),('fullband',(2.,3.2),0.,True),('baseband',(2.,3.2),centre,False)]:
        fitted[name] = identify_window(y,dt,te,alpha,bounds,c,a.out,name,full)
    chosen = {name:select_pole(v,selected['f_hz'] if name=='fullband' else .2e9,alpha,0. if name=='fullband' else centre) for name,v in fitted.items()}
    result = dict(selected=chosen,baseband_hz=BASEBAND_HZ)
    if all(p['status']=='selected' for p in chosen.values()):
        pf,pb = chosen['fullband'],chosen['baseband']
        da = abs(pb['alpha_per_s']/pf['alpha_per_s']-1)
        df = abs(pb['physical_frequency_hz']/pf['physical_frequency_hz']-1)
        result.update(alpha_relative_difference=da,frequency_relative_difference=df,P_b_reference_usable=da<=1e-4 and df<=1e-6)
    else:
        result['P_b_reference_usable'] = False
    write(a.out/'reference_check.json',result)
    if not a.defer_summary:
        summarize(a.out,plan)


def main():
    """Dispatch comparator, varied arms, or the separate reference job."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n3-reference-ident-sha', default=os.environ.get('IDENT_REV'))
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=['comparator','arms','pieces','reference','merge'],required=True)
    p.add_argument('--arm', choices=[r['name'] for r in arms()[2:]])
    p.add_argument('--group', choices=['settings','matched','fixed'])
    p.add_argument('--part', choices=['all','short','long'], help='write individual rungs without updating shared summaries')
    p.add_argument('--disk', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--defer-summary', action='store_true')
    a = p.parse_args()
    if (a.phase == 'pieces') != bool(a.group):
        p.error('--group is required only for pieces')
    if (a.arm and a.phase != 'arms') or (a.part and not a.arm):
        p.error('--arm is for the arms phase and --part requires --arm')
    if a.phase == 'pieces':
        pieces(a)
    elif a.phase == 'merge':
        summarize(a.out, json.loads((a.data/'plan.json').read_text()), complete=True)
    elif a.phase=='reference':
        if not a.n3_reference_ident_sha:
            p.error('reference requires --n3-reference-ident-sha or IDENT_REV')
        os.environ['IDENT_REV'] = a.n3_reference_ident_sha
        reference(a)
    else:
        run(a)


if __name__=='__main__':
    main()
