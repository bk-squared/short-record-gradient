'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['extrap-fd-output-root', 'extrap-fd-rfx-checkout', 'extrap-fd-record-root', 'extrap-fd-revision-4'])
import os
for key, value in dict(PYTHONDONTWRITEBYTECODE='1', JAX_PLATFORMS='cpu',
        JAX_ENABLE_X64='true', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
        VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1').items():
    os.environ[key] = value
import csv
import gc
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(_public_input('extrap-fd-output-root'))
PRODUCT = Path(_public_input('extrap-fd-rfx-checkout'))
ARCHIVE = Path(_public_input('extrap-fd-record-root'))
COMMIT = _public_input('extrap-fd-revision-4')
HS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
sys.path.insert(0, str(PRODUCT))
spec = importlib.util.spec_from_file_location('d1_diagnose', ARCHIVE / 'diagnose.py')
d1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d1)
np, jax, jnp, rd, rj = d1.np, d1.jax, d1.jnp, d1.rd, d1.rj


def emit_csv(name, rows, fields=None):
    with (OUT / name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def forward(y, dt, f, a):
    """Independent identify -> host_poles -> completion, without a JVP."""
    model = d1.identify(y, dt, a, len(y))
    yy = jnp.asarray(y)
    s0, mask, status, arg, count = rj.host_poles(
        lambda _: model.s, yy[a:], len(model.s), dt, f)
    if int(status) != rj.STATUS_OK:
        raise RuntimeError('host_poles failed')
    spectra = rj.completion(yy, dt, f, a, s0, mask, arg)
    s11 = d1.driven_port_reflection(spectra[:, 0],
        spectra[:, 1] * jnp.exp(1j * jnp.pi * jnp.asarray(f) * dt), 50.)
    value = complex(np.asarray(jax.block_until_ready(s11))[0])
    order = len(model.s)
    metadata = dict(rank=int(model.rank), decimation=list(model.factors),
                    guard_dropped=int(model.n_guard_dropped))
    del yy, spectra, s11, model
    jax.clear_caches()
    gc.collect()
    return value, order, metadata


def table(rows, fields):
    def fmt(x):
        return f'{x:.12g}' if isinstance(x, float) else str(x)
    return '\n'.join(['| ' + ' | '.join(fields) + ' |',
        '| ' + ' | '.join(['---'] * len(fields)) + ' |'] +
        ['| ' + ' | '.join(fmt(r[k]) for k in fields) + ' |' for r in rows])


def report(checks, xs, provenance, status):
    pass
    if xs:
        pass
        comparisons = []
        for c in checks:
            pair = [r for r in xs if r['steps']==c['steps'] and r['channels']==c['channels']]
            x4 = next(r for r in pair if r['h']==1e-4)
            x5 = next(r for r in pair if r['h']==1e-5)
            comparisons.append(dict(steps=c['steps'], T_ns=c['T_ns'], channels=c['channels'],
                error_m_pct=100*c['relative_error_m'], error_x_1e_4_pct=100*x4['relative_error_x'],
                error_x_1e_5_pct=100*x5['relative_error_x'],
                abs_x4_minus_m_pp=100*abs(x4['relative_error_x']-c['relative_error_m']),
                abs_x5_minus_m_pp=100*abs(x5['relative_error_x']-c['relative_error_m']),
                abs_x4_minus_x5_pp=100*abs(x4['relative_error_x']-x5['relative_error_x'])))
        pass
    pass
    pass


def main():
    start = time.monotonic()
    commit = subprocess.check_output(['git','-C',str(PRODUCT),'rev-parse','HEAD'], text=True).strip()
    assert commit == COMMIT, commit
    assert not subprocess.check_output(['git','-C',str(PRODUCT),'status','--porcelain'], text=True).strip()
    assert jax.__version__ == '0.10.2'
    assert platform.system() == 'Darwin'
    assert all(d.platform == 'cpu' for d in jax.devices())
    assert jax.config.jax_enable_x64
    assert os.getpriority(os.PRIO_PROCESS, 0) == 15
    assert Path(rd.__file__).resolve() == PRODUCT / 'rfx/ringdown.py'
    manifest = json.loads((ARCHIVE / 'manifest.json').read_text())
    audited = ['report.md','diagnose.py','summarize.py','gradients_and_witness.csv'] + sorted(p.name for p in ARCHIVE.glob('source_*.py'))
    hashes = {}
    for name in audited:
        content = (ARCHIVE/name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        assert hashes[name] == manifest[name], name
        if name.endswith('.py'):
            content.decode('utf-8')
    path = d1.SOURCES[2]
    plan = json.loads((path/'plan.json').read_text())
    dt = plan['dt']
    f_all = np.loadtxt(path/'bins_hz.txt')
    target = plan['identification']['selected']['f_hz']
    ib = int(np.argmin(abs(f_all-target)))
    f = f_all[[ib]]
    rows = [r for r in csv.DictReader((ARCHIVE/'gradients_and_witness.csv').open())
            if r['board']=='2' and r['parameter']=='ln_eps_r' and r['method'] in ('P','P+F')]
    ns = [n for n in plan['completed_steps'] if n<=d1.math.ceil(.2*plan['tau_s']/dt)]
    assert sorted({int(r['steps']) for r in rows}) == ns
    assert len(rows)==2*len(ns)==18
    inputs = {}
    for n in [None]+ns:
        p = path / ('reference.npz' if n is None else f'record_{n}.npz')
        count = plan['reference_steps'] if n is None else n
        with np.load(p) as z:
            inputs[str(p)] = {}
            for key in ('y','dy0','dy1'):
                a = z[key]
                assert a.shape==(count,5) and a.dtype==np.float64
                inputs[str(p)][key] = dict(shape=list(a.shape), dtype=str(a.dtype),
                    sha256_array=hashlib.sha256(a.tobytes()).hexdigest())
                del a
    provenance = dict(product_commit=commit, product_module=str(rd.__file__), python=sys.version,
        executable=sys.executable, platform=platform.platform(), jax=jax.__version__, numpy=np.__version__,
        devices=[str(d) for d in jax.devices()], nice=os.getpriority(os.PRIO_PROCESS,0),
        threads={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},
        d1_manifest_hashes=hashes, inputs=inputs, bin_index=ib, bin_hz=float(f[0]),
        dt=dt, tau_s=plan['tau_s'], reference_steps=plan['reference_steps'],
        settings=dict(freq_max=12e9, guard=d1.SPEC.guard, sv_rel=d1.SPEC.sv_rel,
            unit_tol=d1.SPEC.unit_tol, window='[round(n*.5),n)', all_poles=True),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print('ENVIRONMENT', json.dumps({k:v for k,v in provenance.items() if k not in ('inputs','d1_manifest_hashes')}), flush=True)
    checks, xs = [], []
    xfields = ['steps','T_ns','channels','n_channels','h','bin_index','bin_hz','reference_real','reference_imag',
        'g_x_real','g_x_imag','relative_error_x','g_m_real','g_m_imag','relative_error_m',
        'order_y','order_plus','order_minus','same_count','s_y_real','s_y_imag','s_plus_real','s_plus_imag',
        's_minus_real','s_minus_imag','wall_y_s','wall_pair_s']
    emit_csv('arm_x.csv', [], xfields)
    for r in rows:
        n = int(r['steps']); C = 2 if r['method']=='P' else 5
        with np.load(path/f'record_{n}.npz') as z:
            y, dy = z['y'][:,:C], z['dy0'][:,:C]
        assert int(r['bin_index'])==ib and float(r['bin_hz'])==f[0]
        stored = complex(float(r['gradient_real']),float(r['gradient_imag']))
        ref = complex(float(r['reference_real']),float(r['reference_imag']))
        m = d1.fit(y,[dy],dt,round(n*.5),f,target)
        g = m['gradient'][0,0]
        diff = float(abs(g-stored)/abs(stored))
        checks.append(dict(steps=n,T_ns=n*dt*1e9,channels=r['method'],n_channels=C,
            stored_real=stored.real,stored_imag=stored.imag,recomputed_real=float(g.real),recomputed_imag=float(g.imag),
            relative_difference=diff,within_1e_6=bool(diff<=1e-6),relative_error_m=float(r['relative_error']),
            reference_real=ref.real,reference_imag=ref.imag,order_m=m['n_poles'],wall_s=m['wall_s']))
        emit_csv('arm_m_check.csv',checks)
        print('ARM_M',json.dumps(checks[-1]),flush=True)
        if not diff<=1e-6:
            provenance['wall_s']=time.monotonic()-start
            (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
            report(checks,xs,provenance,'Stopped at Arm M: recomputed gradient relative difference exceeds 1e-6. Arm X was not run.')
            print('STOP_GATE_FAILURE wall_s',provenance['wall_s'],flush=True)
            return 2
    print('ALL_18_ARM_M_WITHIN_1E_6',flush=True)
    for c in checks:
        n, C = c['steps'], c['n_channels']
        with np.load(path/f'record_{n}.npz') as z:
            y,dy = z['y'][:,:C],z['dy0'][:,:C]
        a = round(n*.5)
        tick=time.monotonic()
        nominal,order,metadata = forward(y,dt,f,a)
        wall_y = time.monotonic()-tick
        print('ARM_X_NOMINAL',n,c['channels'],order,metadata,'wall_s',wall_y,flush=True)
        for h in HS:
            tick=time.monotonic()
            plus,op,mp = forward(y+h*dy,dt,f,a)
            minus,om,mm = forward(y-h*dy,dt,f,a)
            g = (plus-minus)/(2*h)
            ref = complex(c['reference_real'],c['reference_imag'])
            x=dict(steps=n,T_ns=c['T_ns'],channels=c['channels'],n_channels=C,h=h,bin_index=ib,bin_hz=float(f[0]),
                reference_real=ref.real,reference_imag=ref.imag,g_x_real=g.real,g_x_imag=g.imag,
                relative_error_x=float(abs(g-ref)/abs(ref)),g_m_real=c['stored_real'],g_m_imag=c['stored_imag'],
                relative_error_m=c['relative_error_m'],order_y=order,order_plus=op,order_minus=om,
                same_count=bool(order==op==om),s_y_real=nominal.real,s_y_imag=nominal.imag,
                s_plus_real=plus.real,s_plus_imag=plus.imag,s_minus_real=minus.real,s_minus_imag=minus.imag,
                wall_y_s=wall_y,wall_pair_s=time.monotonic()-tick)
            xs.append(x)
            emit_csv('arm_x.csv',xs,xfields)
            print('ARM_X',json.dumps(x),'plus_settings',mp,'minus_settings',mm,flush=True)
    provenance['wall_s']=time.monotonic()-start
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    report(checks,xs,provenance,'Completed 18 Arm M checks and 90 Arm X rung/channel/h rows.')
    print('COMPLETE wall_s',provenance['wall_s'],flush=True)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
