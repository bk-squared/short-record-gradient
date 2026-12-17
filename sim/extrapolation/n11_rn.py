"""Simulation input or post-processing routine."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n11-rn-input-1'])

import argparse
import csv
import copy
import importlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from pf_primal_diag import historical
from n11_fd_check import cell_order, sha256

BASE = Path(__file__).resolve().parent.parent
FORMS = {'amended': 'amended', 'as_written_sfun': 'D1'}


class NotFormed(ValueError):
    """Name a failed precondition, retaining its call and disk in the receipt."""


def require(checks, name, passed, call='nominal', disk=None, **values):
    """Record each tested condition before refusing a failed one."""
    checks.append(dict(check=name, passed=bool(passed), call=call, disk=disk, **values))
    if not passed:
        raise NotFormed(f'{name}: call={call}, disk={disk}')


def finite(value, name, checks, call='nominal', nonzero=False, disk=None):
    """Simulation input or post-processing routine."""
    a = np.asarray(value)
    require(checks, name, np.all(np.isfinite(a)) and (not nonzero or np.all(abs(a)>0)),
            call, disk, value=value if a.size<=64 else dict(shape=list(a.shape)))
    return value


def choose_form(value):
    """Require the desk's explicit choice, including when called without the CLI."""
    if value not in FORMS:
        raise ValueError('N11_RN_FORM must be amended or as_written_sfun')
    return FORMS[value]


def reading(e, s):
    """Transcribe item 5 with both equalities admitted."""
    if not np.isfinite(e) or not np.isfinite(s) or s > 1e-4:
        return 'not formed'
    return 'stands' if e <= max(10*s, 1e-6) else 'wrong'


def richardson(values, h0):
    """Compute the two central differences and Richardson quantities of item 4."""
    if not np.isfinite(h0) or h0 <= 0:
        raise NotFormed('h0 must be positive and finite')
    a = np.asarray(values, dtype=np.complex128)
    if a.shape != (4,) or not np.all(np.isfinite(a)):
        raise NotFormed('four A_D values must be finite')
    G_half = (a[0]-a[1])/h0
    G_quarter = (a[2]-a[3])/(h0/2)
    if not np.isfinite(h0) or h0 <= 0 or not np.isfinite(G_quarter) or abs(G_quarter)==0:
        raise NotFormed('G(h0/4) denominator is zero or nonfinite')
    s = float(abs(G_half-G_quarter)/abs(G_quarter))
    R = (4*G_quarter-G_half)/3
    if not np.isfinite(R) or abs(R)==0 or not np.isfinite(s):
        raise NotFormed('R or A is nonfinite, or R denominator is zero')
    if not np.isfinite(G_half):
        raise NotFormed('G(h0/2) or e is nonfinite')
    return dict(G_half=complex(G_half), G_quarter=complex(G_quarter), s=s, R=complex(R))


def summarize(values, h0, A):
    """Retain the original RN comparison against the supplied stored tangent."""
    result = richardson(values, h0)
    if not np.isfinite(A):
        raise NotFormed('R or A is nonfinite, or R denominator is zero')
    R = np.complex128(result['R'])
    e = float(abs(A-R)/abs(R))
    if not np.isfinite(e):
        raise NotFormed('G(h0/2) or e is nonfinite')
    return dict(**result, e=e)


def disks(lam, kept, checks):
    """Construct the two-minimum open disks using every rank eigenvalue."""
    radii = []
    for i in kept:
        finite(lam[i], 'nominal eigenvalue', checks, nonzero=True, disk=int(i))
        separation = min((abs(lam[i]-other) for b, other in enumerate(lam) if b!=i),
                         default=np.inf)
        radius = min(0.5*separation, 0.5*abs(lam[i]))
        finite(radius, 'disk radius', checks, nonzero=True, disk=int(i))
        radii.append(radius)
    return np.asarray(radii)


def match_disks(lam, kept, radii, candidate, checks, call):
    """Match by open disks, never by a perturbed fixed eigenvalue index."""
    matched, margins = [], []
    for i, radius in zip(kept, radii):
        inside = np.flatnonzero(np.isfinite(candidate) & (abs(candidate)>0)
                                & (abs(candidate-lam[i]) < radius))
        require(checks, 'one eigenvalue in open disk', len(inside)==1, call, int(i),
                candidate_indices=inside)
        value = candidate[inside[0]]
        ratio = finite(value/lam[i], 'eigenvalue ratio', checks, call, True, int(i))
        require(checks, 'ratio real part > 0.5', ratio.real > 0.5, call, int(i), value=ratio)
        matched.append(value)
        margins.append(float((radius-abs(value-lam[i]))/radius))
    return np.asarray(matched), margins


def eager_eigenvalues(w, config, x36):
    """Use item 3's eager host round trip without a JIT or JVP."""
    import jax.numpy as jnp
    return np.asarray(jnp.linalg.eigvals(jnp.asarray(np.asarray(
        x36.reduced(jnp.asarray(w), config)))))


def nominal_indices(lam, model, dt, x36):
    """Repeat make_pencil's unchanged admissibility and assignment on this call."""
    valid = np.isfinite(lam) & (abs(lam)>0) & (abs(lam)<=1+x36.d1.SPEC.unit_tol)
    if model.D>1 and model.guard is not None:
        valid &= abs(np.angle(lam))<=model.guard*np.pi
    candidates = np.flatnonzero(valid)
    if len(candidates)!=len(model.s):
        raise NotFormed('nominal matching kept count differs')
    mapped = np.log(lam[candidates])/(model.D*dt)
    rows, cols = linear_sum_assignment(abs(model.s[:,None]-mapped[None,:]))
    return candidates[cols[np.argsort(rows)]]


def host(s, v, start, dt, f, x36, checks, call):
    """Use host_poles and retain its status, count, mask and argument."""
    import jax.numpy as jnp
    s0, mask, status, arg, count = x36.rj.host_poles(
        lambda _: s, jnp.asarray(v[start:]), len(s), dt, f)
    info = dict(status=int(status), count=int(count), mask=np.asarray(mask), arg=np.asarray(arg))
    require(checks, 'host status and count', int(status)==x36.rj.STATUS_OK and int(count)==len(s),
            call, **info)
    return s0, mask, arg, info


def amplitude_value(v, start, dt, f, s_amp, s_tail, x36, checks, call):
    """Keep the two base points distinct in the amended completion."""
    import jax.numpy as jnp
    _, mask, arg, info = host(s_tail, v, start, dt, f, x36, checks, call)
    value = complex(np.asarray(x36.s11(x36.rj.completion(
        jnp.asarray(v), dt, f, start, jnp.asarray(s_amp), mask, arg,
        mutation='poles_constant'), dt, f))[0])
    finite(value, 'A_D value', checks, call)
    return value, info


def form_points(form, s_fun, s_model, delta):
    """Simulation input or post-processing routine."""
    s_amp = s_fun + delta
    s_tail = s_model + delta
    if form == 'D1':
        return s_amp, s_amp
    if form == 'D2':
        return s_tail, s_tail
    return s_amp, s_tail


def undefined_call(function):
    """Keep failures in item 6 separate from the reading already computed."""
    try:
        return function()
    except Exception as exc:
        return dict(status='undefined', exception_type=type(exc).__name__, exception=str(exc))


def prepare_cell(stored, record_path, dt, f, x36, gate, form, xrows=()):
    """Form the nominal quantities and disks once for every requested step."""
    selected = choose_form(form)
    n, channels = int(stored['steps']), stored['channels']
    row = dict(cell=f'{channels} {n}', steps=n, channels=channels, form=form,
               selected_form=selected, checks=[], calls=[], forms={}, reading='not formed',
               e=None, s=None, p_D=None, record=dict(path=str(record_path), sha256=None))
    checks = row['checks']
    failure_call = 'nominal'
    try:
        import jax.numpy as jnp
        row['record']['sha256'] = sha256(record_path)
        C, a = (2 if channels=='P' else 5), round(n*.5)
        row.update(start=a, dt_s=dt, bin_hz=float(f[0]))
        with np.load(record_path) as record:
            y = np.asarray(record['y'][:, :C], dtype=np.float64)
            dy = np.asarray(record['dy0'][:, :C], dtype=np.float64)
        require(checks, 'record shape', y.shape==(n,C) and dy.shape==y.shape)
        finite(y, 'record y finite', checks)
        finite(dy, 'record dy finite', checks)
        model = x36.d1.identify(y, dt, a, n)
        fun, config = x36.make_pencil(y[a:], dt, model)
        kept = np.asarray(config['kept_indices'], dtype=int)
        row.update(configuration=config, rank=int(model.rank), n_kept=len(model.s),
                   factors=list(model.factors), model_D=int(model.D), model_s=model.s,
                   round36_stored=dict(rank=int(stored['rank']), n_kept=int(stored['n_kept']),
                                       factors=gate['configuration']['factors']))
        require(checks, '2a rank kept count factors', int(model.rank)==int(stored['rank'])
                and len(model.s)==int(stored['n_kept'])
                and list(model.factors)==gate['configuration']['factors'])
        lam = eager_eigenvalues(y[a:], config, x36)
        row['lambda_nom'] = lam
        finite(lam, 'nominal eigenvalues finite', checks)
        require(checks, '2b matching equals K', np.array_equal(nominal_indices(lam,model,dt,x36),kept))
        finite(lam[kept], 'kept eigenvalues nonzero', checks, nonzero=True)
        s_fun = np.log(lam[kept])/(config['D']*dt)
        row['s_fun'] = s_fun
        finite(model.s, 'model poles denominator', checks, nonzero=True)
        pole_gate = float(np.max(abs(s_fun-model.s)/abs(model.s)))
        require(checks, '2c pole gate', np.isfinite(pole_gate) and pole_gate<=1e-7, value=pole_gate)
        yy = jnp.asarray(y)
        _, mask, status, arg, count = x36.rj.host_poles(lambda _: model.s, yy[a:], len(kept),dt,f)
        require(checks, '2e nominal host status and count', int(status)==x36.rj.STATUS_OK
                and int(count)==len(kept), status=int(status), count=int(count))
        arm = complex(np.asarray(x36.s11(x36.rj.completion(
            yy,dt,f,a,fun(yy[a:]),mask,arg,mutation='poles_constant'),dt,f))[0])
        A36 = complex(gate['arm_a_s11_real'], gate['arm_a_s11_imag'])
        finite(A36, 'A36 denominator', checks, nonzero=True)
        primal_error = float(abs(arm-A36)/abs(A36))
        row.update(arm_a=arm, A36=A36, primal_error=primal_error)
        require(checks, '2d arm_a gate', np.isfinite(primal_error) and primal_error<=1e-10,
                value=primal_error)
        radii = disks(lam, kept, checks)
        row['radii'] = radii
        finite(np.linalg.norm(dy), 'dy norm denominator', checks, nonzero=True)
        h0 = float(1e-5*np.linalg.norm(y)/np.linalg.norm(dy))
        finite(h0, 'h0', checks, nonzero=True)
        row['h0'] = h0
        return row, dict(y=y, dy=dy, a=a, config=config, lam=lam, kept=kept,
                         radii=radii, s_fun=s_fun, model=model, arm=arm, h0=h0)
    except Exception as exc:
        row.update(exception_type=type(exc).__name__, exception=str(exc))
        if not checks or checks[-1]['passed']:
            checks.append(dict(check='exception', passed=False, call=failure_call, disk=None,
                               exception_type=type(exc).__name__, exception=str(exc)))
        return row, dict(setup_error=exc)


def measure_step(row, context, stored, dt, f, x36, form, xrows, divisor, *, study=False):
    """Keep the original four-call order and diagnostics at h0 divided by divisor."""
    row = copy.deepcopy(row)
    selected = choose_form(form)
    checks = row['checks']
    n, channels = int(stored['steps']), stored['channels']
    failure_call = 'nominal'
    try:
        if 'setup_error' in context:
            raise context['setup_error']
        y, dy, a = context['y'], context['dy'], context['a']
        config, lam, kept = context['config'], context['lam'], context['kept']
        radii, s_fun = context['radii'], context['s_fun']
        model, arm = context['model'], context['arm']
        h0 = context['h0']/divisor
        for h, sign in ((h0/2,1),(h0/2,-1),(h0/4,1),(h0/4,-1)):
            call = f'h0/{2 if h==h0/2 else 4} {sign:+d}'
            failure_call = call
            detail = dict(call=call, h=h, sign=sign, values={}, hosts={})
            row['calls'].append(detail)
            v = np.asarray(y+sign*h*dy, dtype=np.float64)
            candidate = eager_eigenvalues(v[a:],config,x36)
            detail['eigenvalues'] = candidate
            matched, margins = match_disks(lam,kept,radii,candidate,checks,call)
            delta = np.log(np.asarray(matched/lam[kept],dtype=np.complex128))/(config['D']*dt)
            finite(delta, 'pole delta', checks, call)
            detail.update(matched=matched, margins=margins, delta=delta)
            amp, tail = form_points(selected,s_fun,model.s,delta)
            value, info = amplitude_value(v,a,dt,f,amp,tail,x36,checks,call)
            detail['values'][selected], detail['hosts'][selected] = value, info
        A = None if study else complex(float(stored['g_a_real']),float(stored['g_a_imag']))
        failure_call = 'differences'
        values = [c['values'][selected] for c in row['calls']]
        result = richardson(values,h0) if study else summarize(values,h0,A)
        row.update(A=A, **result)
        row['forms'][selected] = result
        row['reading'] = 'formed' if study else reading(result['e'],result['s'])
        checks.append(dict(check='s <= 1e-4', passed=result['s']<=1e-4,call='differences',disk=None))
    except Exception as exc:
        row.update(reading='not formed',exception_type=type(exc).__name__,exception=str(exc))
        if not checks or checks[-1]['passed']:
            checks.append(dict(check='exception',passed=False,call=failure_call,disk=None,
                               exception_type=type(exc).__name__,exception=str(exc)))
    if study:
        row['e'] = None
        row['status'] = 'formed' if selected in row['forms'] else 'not formed'
        row['reason'] = row.get('exception')
        return row
    if selected in row['forms']:
        for other in ('amended','D1','D2'):
            if other==selected:
                continue
            def diagnostic(other=other):
                """Reuse the four matched pole calls for an unjudged form."""
                values, form_checks = [], []
                for c in row['calls']:
                    v = np.asarray(y+c['sign']*c['h']*dy,dtype=np.float64)
                    amp,tail = form_points(other,s_fun,model.s,c['delta'])
                    value,info = amplitude_value(v,a,dt,f,amp,tail,x36,form_checks,c['call'])
                    c['values'][other],c['hosts'][other] = value,info
                    values.append(value)
                return dict(**summarize(values,h0,A),checks=form_checks)
            row['forms'][other] = undefined_call(diagnostic)
        def nominal_check():
            """Evaluate the selected A_D at zero pole displacement."""
            amp,tail = form_points(selected,s_fun,model.s,np.zeros_like(s_fun))
            value,_ = amplitude_value(y,a,dt,f,amp,tail,x36,[], 'delta=0')
            if abs(arm)==0:
                raise ZeroDivisionError('arm_a denominator')
            return float(abs(value-arm)/abs(arm))
        row['p_D'] = undefined_call(nominal_check)
        def reference_value():
            """Parse the stored reference after the reading has been decided."""
            return complex(float(stored['reference_real']),float(stored['reference_imag']))
        row['reference'] = undefined_call(reference_value)
        def reference_error():
            """Report the stored reference comparison without a gate."""
            reference = row['reference']
            if not np.isfinite(reference) or abs(reference)==0:
                raise ZeroDivisionError('reference denominator is zero or nonfinite')
            return float(abs(row['R']-reference)/abs(reference))
        row.update(R_relative_error=undefined_call(reference_error),
                   stored_relative_error_a=undefined_call(lambda:float(stored['relative_error_a'])),
                   smallest_disk_margin=undefined_call(lambda:min(
                       m for c in row['calls'] for m in c['margins'])))
    for name in ('amended','D1','D2'):
        row['forms'].setdefault(name,dict(status='undefined',reason='items 2-4 not formed'))
    for name in ('D1','D2'):
        def form_gap(name=name):
            """Report the measured Richardson gap without changing the reading."""
            R = row['R']
            gap = float(abs(row['forms'][name]['R']-R)/abs(R))
            if not np.isfinite(gap):
                raise ValueError('nonfinite Richardson gap')
            return gap
        row['forms'][name]['relative_R_difference'] = undefined_call(form_gap)
    row['X'] = []
    for h in (1e-6,1e-5):
        def x_diagnostic(h=h):
            """Report X and its count flag without deciding the cell."""
            x = next(x for x in xrows if float(x['h'])==h)
            value = complex(float(x['g_x_real']),float(x['g_x_imag']))
            A = complex(float(stored['g_a_real']),float(stored['g_a_imag']))
            if not np.isfinite(value) or abs(value)==0:
                raise ZeroDivisionError('X denominator is zero or nonfinite')
            return dict(h=h,value=value,same_count=x['same_count']=='True',
                        relative_difference=float(abs(A-value)/abs(value)))
        row['X'].append(undefined_call(x_diagnostic))
    j_mark = (channels=='P' and n==55156) or (channels=='P+F' and n in (5246,20981,26226,27578,55156))
    x_mark = (channels=='P' and n in (20981,55156)) or (channels=='P+F' and n in (5246,20981,26226,55156))
    row['marks'] = dict(J=j_mark,X=x_mark)
    xsmall = row['X'][0]
    row['comparator_first_review_required'] = (row['reading']=='wrong' and
        xsmall.get('same_count',False) and xsmall['relative_difference']<=2.5e-5)
    if row['comparator_first_review_required']:
        row['comparator_first_review'] = 'not evaluated before wrong applies'
    return row



def choose_step_divisors(value):
    """Simulation input or post-processing routine."""
    if value not in ('1', '1,4,16'):
        raise ValueError('N11_RN_STEP_DIVISORS must be 1 or 1,4,16')
    return tuple(int(part) for part in value.split(','))


def route_steps(steps):
    """Apply section B using only the judged form and items 2-4 checks."""
    first = steps[1]
    failed = [check for check in first['checks'] if not check['passed']]
    s_only = (first['reading']=='not formed' and len(failed)==1
              and failed[0]['check']=='s <= 1e-4')
    result = dict(h0_reading=first['reading'], not_formed_by_s_only=s_only,
                  route_reading=first['reading'], would_differ=False,
                  comparator_first_review_required=first['comparator_first_review_required'])
    if not s_only:
        result['would_differ'] = any(step['reading']!=first['reading']
                                     for d,step in steps.items() if d!=1)
        return result
    if 4 not in steps or 16 not in steps:
        return result
    ratios, failures = [], []
    for numerator, denominator in ((1,4),(4,16)):
        invalid = []
        for d in (numerator,denominator):
            step = steps[d]
            invalid.extend(dict(divisor=d, **check) for check in step['checks']
                           if not check['passed'] and check['check']!='s <= 1e-4')
            s = step['forms'].get(step['selected_form'],{}).get('s')
            if s is None or not np.isfinite(s) or s==0:
                invalid.append(dict(divisor=d,check='s denominator zero or nonfinite'))
        ratio = None
        if not invalid:
            ratio = float(steps[numerator]['forms'][steps[numerator]['selected_form']]['s'] /
                          steps[denominator]['forms'][steps[denominator]['selected_form']]['s'])
            if not np.isfinite(ratio):
                invalid.append(dict(check='s ratio nonfinite',numerator=numerator,denominator=denominator))
                ratio = None
        ratios.append(ratio)
        failures.append(invalid)
    result.update(ratios=ratios, ratio_failures=failures,
                  route_reading=(steps[16]['reading'] if all(r is not None and 8 <= r <= 32 for r in ratios)
                                 else 'not formed (s trend)'),
                  comparator_first_review_required=steps[16]['comparator_first_review_required'])
    return result


def measure_cell(stored, record_path, dt, f, x36, gate, form, xrows=(), step_divisors=None):
    """Return the original row by default, or all steps with section B's route fields."""
    divisors = (1,) if step_divisors is None else tuple(step_divisors)
    choose_step_divisors(','.join(str(d) for d in divisors))
    nominal, context = prepare_cell(stored,record_path,dt,f,x36,gate,form,xrows)
    steps = {d:measure_step(nominal,context,stored,dt,f,x36,form,xrows,d) for d in divisors}
    if step_divisors is None:
        return steps[1]
    row = copy.deepcopy(steps[1])
    row.update(steps_by_divisor=steps, step_divisors=list(divisors),
               reading_by_step={d:step['reading'] for d,step in steps.items()}, **route_steps(steps))
    return row


def save(out, rows, n3, steps=False):
    """Atomically replace the two receipts after every cell."""
    def clean(value):
        """Make complex components strict JSON before the historical writer sees them."""
        if isinstance(value,dict):
            return {str(key):clean(item) for key,item in value.items()}
        if isinstance(value,np.ndarray):
            return clean(value.tolist())
        if isinstance(value,(tuple,list)):
            return [clean(item) for item in value]
        if isinstance(value,(complex,np.complexfloating)):
            return dict(real=clean(float(value.real)),imag=clean(float(value.imag)))
        if isinstance(value,np.generic):
            return clean(value.item())
        if isinstance(value,float) and not np.isfinite(value):
            return 'NaN' if np.isnan(value) else ('Infinity' if value>0 else '-Infinity')
        return value
    if steps:
        n3.write(out/'rn_steps.json',clean(rows))
        temporary = out/'rn_steps.csv.tmp'
        fields = ['cell','h0_reading','route_reading','would_differ']
        for d in rows[0]['step_divisors'] if rows else ():
            fields.extend(f'd{d}_{name}' for name in ('s','e','reading','D1_e','D2_e'))
        with temporary.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            for row in rows:
                flat = {key:row[key] for key in fields[:4]}
                for d in row['step_divisors']:
                    step = row['steps_by_divisor'].get(d,row['steps_by_divisor'].get(str(d)))
                    flat.update({f'd{d}_{name}':step[name] for name in ('s','e','reading')})
                    flat.update({f'd{d}_{name}_e':step['forms'][name].get('e','undefined') for name in ('D1','D2')})
                writer.writerow(flat)
        temporary.replace(out/'rn_steps.csv')
        return
    n3.write(out/'rn.json',clean(rows))
    temporary = out/'rn.csv.tmp'
    fields = ['cell','reading','e','s','p_D','form','X_1e_6','same_count_1e_6','X_1e_5','same_count_1e_5',
              'comparator_first_review_required','D1_e','D2_e',
              'D1_relative_R_difference','D2_relative_R_difference']
    with temporary.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {k:row[k] for k in fields[:6]}
            for label,x in zip(('1e_6','1e_5'),row['X']):
                flat['X_'+label] = x.get('value','undefined')
                flat['same_count_'+label] = x.get('same_count','undefined')
            flat['comparator_first_review_required'] = row['comparator_first_review_required']
            for name in ('D1','D2'):
                for quantity in ('e','relative_R_difference'):
                    flat[name+'_'+quantity] = row['forms'][name].get(quantity,'undefined')
            writer.writerow(flat)
    temporary.replace(out/'rn.csv')


def run(args):
    """Resume with matching inputs, script and selected form; clear caches per cell."""
    import jax
    jax.config.update('jax_enable_x64',True)
    form = os.environ.get('N11_RN_FORM')
    choose_form(form)
    divisors = choose_step_divisors(os.environ.get('N11_RN_STEP_DIVISORS'))
    with (BASE.parent/'data/round36_pencilad/arm_a.csv').open() as stream:
        cells = cell_order(list(csv.DictReader(stream)))
    if len(cells)!=18 or len({(c['steps'],c['channels']) for c in cells})!=18:
        raise ValueError('18 distinct stored cells required')
    plan = json.loads((args.inputs/'plan.json').read_text())
    with (BASE.parent/'data/round35_extrapfd/arm_x.csv').open() as stream:
        xs = list(csv.DictReader(stream))
    bin_index = int(xs[0]['bin_index'])
    f = np.loadtxt(args.inputs/'bins_hz.txt')[[bin_index]]
    gates = json.loads((BASE/'round36_pencilad/gates.json').read_text())['rows']
    n3,x36 = historical()
    environment = dict(job=os.environ['JOB_ID'],node=os.environ['COMPUTE_NODE'],
        hostname=platform.node(),python=platform.python_version(),platform=platform.platform(),
        x64=jax.config.jax_enable_x64,versions={name:importlib.import_module(name).__version__
        for name in ('jax','jaxlib','numpy','scipy')},product_commit=n3.RFX_SHA,
        script_sha256=sha256(Path(__file__)),devices=[str(d) for d in jax.devices()])
    args.out.mkdir(parents=True,exist_ok=True)
    receipt = args.out/'rn_steps.json'
    rows = json.loads(receipt.read_text()) if receipt.is_file() else []
    if not receipt.is_file() and any(args.out.iterdir()):
        raise ValueError('output folder has no checkpoint receipt')
    if len(rows)>len(cells):
        raise ValueError('checkpoint has excess cells')
    for stored,row in zip(cells,rows):
        path = args.inputs/f"record_{stored['steps']}.npz"
        if (row['steps']!=int(stored['steps']) or row['channels']!=stored['channels']
            or row['form']!=form or row['step_divisors']!=list(divisors) or row['environment']['script_sha256']!=environment['script_sha256']
            or row['record']['sha256']!=sha256(path)):
            raise ValueError('checkpoint provenance differs')
    mark = os.environ.get('RESUME_MARK')
    if rows and mark:
        Path(mark+'.tmp').write_text(str(rows[-1]['checkpoint_t']))
        os.replace(mark+'.tmp',mark)
    for stored in cells[len(rows):]:
        tick = time.monotonic()
        gate = next(g for g in gates if g['steps']==int(stored['steps']) and g['channels']==stored['channels'])
        row = measure_cell(stored,args.inputs/f"record_{stored['steps']}.npz",plan['dt'],f,x36,gate,form,
            [x for x in xs if x['steps']==stored['steps'] and x['channels']==stored['channels']],
            step_divisors=divisors)
        row.update(environment=environment,bin_index=bin_index,wall_s=time.monotonic()-tick,
                   checkpoint_t=int(time.time()))
        rows.append(row)
        save(args.out,rows,n3,steps=True)
        print(stored['steps'],stored['channels'],'done',flush=True)
        jax.clear_caches()
    save(args.out,rows,n3)


def main():
    """Simulation input or post-processing routine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path(_public_input('n11-rn-input-1'))/f"rn-steps-{os.environ.get('JOB_ID','unset')}")
    args = parser.parse_args()
    if not os.environ.get('JOB_ID') or not os.environ.get('COMPUTE_NODE'):
        parser.error('JOB_ID and COMPUTE_NODE required')
    choose_form(os.environ.get('N11_RN_FORM'))
    choose_step_divisors(os.environ.get('N11_RN_STEP_DIVISORS'))
    run(args)


if __name__=='__main__':
    main()
