"""Reproduce D1 TM110 checks before reducing its P+F and P over the frozen band."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['recompute-b1pf-revision-1', 'recompute-b1pf-input-2'])
import os
for _key, _value in {'JAX_PLATFORMS': 'cpu', 'JAX_ENABLE_X64': 'true',
                     'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                     'VECLIB_MAXIMUM_THREADS': '1'}.items():
    os.environ[_key] = _value
import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

import numpy as np

REVISION = _public_input('recompute-b1pf-revision-1')
DIAGNOSE_SHA256 = 'ae2b38bfd00867f5c7d5075fd69f383ed1d3613c4f97e4b767a5ce70ec28893d'
PARAMETERS = ('ln_eps_r', 'ln_sigma')
EXPECTED = {'P+F': [0.005102652795673775, 0.005946307614296468],
            'P': [0.1654814011167961]}


@contextmanager
def producer(archive):
    """Load only the pinned archive's rfx in a fresh process."""
    with tempfile.TemporaryDirectory(prefix='recompute-b1pf-') as temporary:
        extracted = Path(temporary)
        with tarfile.open(archive) as bundle:
            bundle.extractall(extracted, filter='data')
        sys.path.insert(0, str(extracted))
        global rd, rj, jax, jnp, driven_port_reflection, SPEC
        import jax
        import jax.numpy as jnp
        rd = importlib.import_module('rfx.ringdown')
        rj = importlib.import_module('rfx._ringdown_jax')
        from rfx.probes.probes import driven_port_reflection
        SPEC = rd.RingdownSpec()
        yield


def identify(y,dt,a,b):
    return rd.identify(y,dt,a,b,freq_max=12e9,guard=SPEC.guard,
                       sv_rel=SPEC.sv_rel,unit_tol=SPEC.unit_tol)

def fit(y,dys,dt,a,f,target,origin=0):
    """Differentiate the actual product completion, including returned poles/residues."""
    start=time.monotonic()
    model=identify(y,dt,a,len(y))
    k=int(np.argmin(abs(model.s.imag/(2*np.pi)-target)))
    print('IDENTIFIED',len(y),a,y.shape[1],len(model.s),model.s[k],flush=True)
    if abs(model.s[k].imag/(2*np.pi)-target)>100e6:
        raise RuntimeError('No TM110 pole within 100 MHz of frozen target')
    n=len(y)
    yy=jnp.asarray(y)
    # host_poles performs the product's precision-preserving pole/tail transport.
    s0,mask,status,arg,count=rj.host_poles(lambda _:model.s,yy[a:],len(model.s),dt,f)
    if int(status)!=rj.STATUS_OK: raise RuntimeError('host_poles failed')
    def fun(v):
        spectra,aux=rj.completion(v,dt,f,a,s0,mask,arg,return_aux=True)
        s11=driven_port_reflection(spectra[:,0],spectra[:,1]*jnp.exp(1j*jnp.pi*jnp.asarray(f)*dt),50.)
        return s11,aux['s'][k],aux['c'][k]
    values=[]
    for dy in dys:
        primal,tangent=jax.jvp(fun,(yy,),(jnp.asarray(dy),))
        primal,tangent=jax.device_get(jax.block_until_ready((primal,tangent)))
        values.append(tangent)
    s,c=complex(primal[1]),np.asarray(primal[2])
    ds=np.array([v[1] for v in values]); dc=np.array([v[2] for v in values])
    t0=(origin+a)*dt
    # Common origin is acquisition sample 0, with theta-independent dt.
    r=c*np.exp(-s*t0)
    dr=(dc-c[None,:]*ds[:,None]*t0)*np.exp(-s*t0)
    row=dict(f_hz=model.s[k].imag/(2*np.pi),alpha_per_s=-model.s[k].real,
             df_dtheta=ds.imag/(2*np.pi),dalpha_dtheta=-ds.real,
             residue_at_window=c,dresidue_at_window=dc,residue_at_sample0=r,
             dresidue_at_sample0=dr,amplitude=np.abs(model.c[k])/model.window_rms,
             rms=model.window_rms,window_start=origin+a,window_stop=origin+n,
             n_poles=len(model.s),rank=model.rank,decimation=model.factors,
             s11=primal[0],gradient=np.array([v[0] for v in values]),
             wall_s=time.monotonic()-start)
    del yy,model,primal,tangent,values
    jax.clear_caches(); gc.collect()
    return row


def reference_dft(y, dys, dt, f):
    """D1 lines 132–135 with inputs supplied by the caller."""
    spectra=rd.plain_dft(y[:,:2],dt,f)
    dspectra=np.array([rd.plain_dft(v[:,:2],dt,f) for v in dys])
    def to_s(c):return driven_port_reflection(c[:,0],c[:,1]*jnp.exp(1j*jnp.pi*jnp.asarray(f)*dt),50.)
    sg=[jax.jvp(to_s,(jnp.asarray(spectra),),(jnp.asarray(v),)) for v in dspectra]
    return np.asarray(sg[0][0]), np.array([v[1] for v in sg])


def reductions(s, sr, g, gr, f, indices):
    """Reduce the supplied bin set, retaining global indices and frequencies."""
    indices = np.asarray(indices, dtype=int)
    def maximum(values):
        index = int(indices[np.argmax(values[indices])])
        return dict(value=float(values[index]), bin_index=index, frequency_hz=float(f[index]))
    return dict(magnitude_db=maximum(abs(20*np.log10(abs(s/sr)))),
                phase_deg=maximum(abs(np.degrees(np.angle(s/sr)))),
                **{label: maximum(abs(g[j]-gr[j])/np.max(abs(gr[j])))
                   for j, label in enumerate(PARAMETERS)})


def clean(value):
    """Serialize complex arrays as real/imaginary objects without losing precision."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, complex):
        return dict(real=value.real, imag=value.imag)
    return value


def pole(row):
    return dict(count=row['n_poles'], selected_pole_per_s=complex(-row['alpha_per_s'], 2*np.pi*row['f_hz']))


def compute(inputs, output, archive):
    """Verify inputs, run all three checks, then evaluate every frozen bin."""
    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=inputs, check=True)
    result = dict(status='running', producer_revision=REVISION,
                  diagnose_sha256=DIAGNOSE_SHA256, copied_lines=['48–90', '132–135'],
                  input_manifest_sha256=hashlib.sha256((inputs/'SHA256SUMS').read_bytes()).hexdigest(),
                  producer_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  self_checks={}, methods={})
    def save(status):
        result['status'] = status
        output.write_text(json.dumps(clean(result), indent=2, allow_nan=False)+'\n')
        print('RESULT_JSON_BEGIN', flush=True)
        print(json.dumps(clean(result), indent=2, allow_nan=False), flush=True)
        print('RESULT_JSON_END', flush=True)
        return 0 if status == 'completed' else 1
    with producer(archive):
        result.update(jax_version=jax.__version__, numpy_version=np.__version__,
                      devices=[str(d) for d in jax.devices()], precision='float64/complex128')
        folder = inputs/'board_2'
        plan = json.loads((folder/'plan.json').read_text())
        f = np.loadtxt(folder/'bins_hz.txt')
        dt = plan['dt']
        target = plan['identification']['selected']['f_hz']
        mode = int(np.argmin(abs(f-target)))
        fm = f[mode:mode+1]
        result.update(TM110_bin_index=mode, TM110_frequency_hz=f[mode], frequency_bins=len(f))
        with np.load(folder/'reference.npz') as z:
            sr_mode, gr_mode = reference_dft(z['y'], [z['dy0'], z['dy1']], dt, fm)
        result['TM110_reference'] = dict(s=sr_mode, gradients=gr_mode)
        with np.load(folder/'record_27578.npz') as z:
            y = z['y']; dys = [z['dy0'], z['dy1']]
        result['record_shape'] = y.shape
        checks = {}
        for method, channels in [('P+F', 5), ('P', 2)]:
            row = fit(y[:, :channels], [d[:, :channels] for d in dys], dt, round(len(y)*.5), fm, target)
            checks[method] = row
            for j, expected in enumerate(EXPECTED[method]):
                value = float(abs(row['gradient'][j,0]-gr_mode[j,0])/abs(gr_mode[j,0]))
                result['self_checks'][method+' '+PARAMETERS[j]] = dict(
                    observed=value, expected=expected, relative_difference=abs(value/expected-1),
                    relative_tolerance=1e-6, passed=abs(value/expected-1)<=1e-6)
            result['methods'][method] = dict(TM110_only_pole=pole(row))
        if not all(c['passed'] for c in result['self_checks'].values()):
            return save('stopped: D1 TM110 self-check failed')
        with np.load(folder/'reference.npz') as z:
            sr, gr = reference_dft(z['y'], [z['dy0'], z['dy1']], dt, f)
        result['per_bin'] = dict(frequency_hz=f, reference_s=sr, reference_gradients=gr)
        for method, channels in [('P+F', 5), ('P', 2)]:
            row = fit(y[:, :channels], [d[:, :channels] for d in dys], dt, round(len(y)*.5), f, target)
            s, g = row['s11'], row['gradient']
            sets = {'all': np.arange(len(f))}
            sets.update({label+'_strong': np.flatnonzero(abs(gr[j]) >= .1*np.max(abs(gr[j])))
                         for j, label in enumerate(PARAMETERS)})
            result['methods'][method].update(all_bin_pole=pole(row),
                pole_count_equal=row['n_poles']==checks[method]['n_poles'],
                selected_pole_equal=pole(row)['selected_pole_per_s']==pole(checks[method])['selected_pole_per_s'],
                s=s, gradients=g, reductions={name: dict(bin_indices=idx,
                    **reductions(s, sr, g, gr, f, idx)) for name, idx in sets.items()},
                TM110=dict(s=s[mode], reference_s=sr[mode], gradients=g[:,mode], reference_gradients=gr[:,mode],
                    magnitude_db=float(abs(20*np.log10(abs(s[mode]/sr[mode])))),
                    phase_deg=float(abs(np.degrees(np.angle(s[mode]/sr[mode])))),
                    gradient_relative=abs(g[:,mode]-gr[:,mode])/abs(gr[:,mode]),
                    gradient_band_relative=abs(g[:,mode]-gr[:,mode])/np.max(abs(gr),axis=1)))
        return save('completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path(_public_input('recompute-b1pf-input-2')))
    parser.add_argument('--producer-archive', type=Path, default=Path('producer.tar'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    return compute(args.inputs, args.output, args.producer_archive)


if __name__ == '__main__':
    raise SystemExit(main())
