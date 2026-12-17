"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv, hashlib, json, math, os, resource, time
from pathlib import Path
import numpy as np
import jax
from r23_dl1 import build, Solves, s21_record, power_objective
from r23_dl1_common import identify_mode, write

TAU = 1.3038788e-7
LABELS = (1., 1.5, 2., 3., 4.6, 6.6, 16.)
ROOT = Path(os.environ.get('R39_ROOT', 'runs/scan'))
OUT = ROOT / 'results'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save_csv(rows):
    p = OUT / 'scan.csv.tmp'
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    p.replace(OUT / 'scan.csv')

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Scan the single-pole design coordinate.")
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parents[1]/"single_pole/inputs")
    inputs = parser.parse_args().inputs
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    assert jax.__version__ == '0.10.2' and jax.default_backend() == 'gpu'
    jax.config.update('jax_enable_x64', False)
    frozen = json.loads((inputs/'frozen.json').read_text())
    theta_b = np.asarray(json.loads((inputs/'arms.json').read_text())['B']['theta'])
    assert theta_b.shape == (16,)
    scene = build(dx=.0005)
    dt = scene[1]['dt_s']; steps = math.ceil(16.5*TAU/dt)
    f = np.asarray(frozen['bins_hz'], np.float32)

    grid=scene[0]._build_nonuniform_grid()
    fixture=np.random.default_rng(39).normal(size=(37,scene[4][-1][1]+3)).astype(np.float32)
    expected=[]
    for freq in f:
        vi=[]
        for lo,hi,names in scene[4]:
            nc=len(names)-4
            v=[-sum(float(x) for x in row[lo:lo+nc])*float(grid.dz[0]) for row in fixture]
            current=[(float(row[lo+nc])-float(row[lo+nc+1]))*float(grid.dy_arr[0])-(float(row[lo+nc+2])-float(row[lo+nc+3]))*float(grid.dx_arr[0]) for row in fixture]
            vi.extend([sum(x*np.exp(-2j*np.pi*float(freq)*i*dt)*dt for i,x in enumerate(v)),
                       sum(x*np.exp(-2j*np.pi*float(freq)*i*dt)*dt for i,x in enumerate(current))])
        phase=np.exp(1j*np.pi*float(freq)*dt)
        expected.append((vi[2]-50*vi[3]*phase)/(vi[0]+50*vi[1]*phase))
    actual=s21_record(fixture,scene,f)
    np.testing.assert_allclose(actual,expected,rtol=2e-7,atol=2e-7)
    expected_j=sum(w*(z.real*z.real+z.imag*z.imag) for w,z in zip((.5,1.,.5),expected))
    np.testing.assert_allclose(power_objective(actual),expected_j,rtol=4e-7)
    write(OUT/'formula_test.json',dict(max_abs_S21_error=float(np.max(abs(actual-expected))),passed=True))
    solver = Solves(scene, f, OUT)
    meta = dict(rfx_sha=os.environ['RFX_SOURCE_SHA'], harness_sha256=digest(__file__), dt=dt,
        steps=steps, tau_start_s=TAU, bins_hz=f.tolist(), T_labels=list(LABELS),
        truncation_steps={str(t):round(t*TAU/dt) for t in LABELS},
        gpu_model=jax.devices()[0].device_kind, resource_choice=os.environ.get('RESOURCE_CHOICE', 'GPU'),
        job_name=os.environ.get('JOB_ID', 'local'), log_path=f"{ROOT}/{os.environ.get('JOB_ID', 'local')}.log",
        run_log=str(ROOT/'job.log'), per_design=[], conclusion='')
    write(OUT/'run_meta.json', meta)
    if not (OUT/'smoke.json').exists():
        t0 = time.monotonic()
        r = solver.run(theta_b, round(TAU/dt), gradient=False)
        s = s21_record(r['raw'], scene, f); j = power_objective(s)
        smoke = dict(steps=len(r['raw']), J_dev=r['J'], J_host_full=j,
            relative_difference=abs(r['J']-j)/abs(j), solve_s=r['solve_s'],
            wall_s=time.monotonic()-t0, raw_bytes=r['raw'].nbytes,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            conclusion='')
        assert np.isfinite([r['J'], j]).all()
        write(OUT/'smoke.json', smoke)
        np.savez(OUT/'smoke.npz', raw=r['raw'], S=r['S'], theta=theta_b, dt=dt)
        print('SMOKE', json.dumps(smoke), flush=True)
        del r
    rows=[]
    for k,c in enumerate(np.linspace(-4,4,25)):
        done=OUT/f'design_{k:02d}.json'
        if done.exists():
            saved=json.loads(done.read_text()); rows.append(saved['row']); meta['per_design'].append(saved['timing'])
            save_csv(rows); continue
        t0=time.monotonic(); d=-float(c)*.00385; theta=np.asarray(theta_b+d, np.float32)
        print('DESIGN_START', k, flush=True)
        r=solver.run(theta, steps, gradient=False)
        assert r['raw'].shape[0] == steps
        full=s21_record(r['raw'],scene,f)
        mode=identify_mode(r['raw'][:,-3:],dt, frozen['f_start_hz'])
        row=dict(k=k,c_k=float(c),d_k=d,f110_hz=mode['f_hz'],Q=mode['Q'],
            alpha_per_s=mode['alpha_per_s'],J_dev=r['J'],J_host_full=power_objective(full))
        arrays=dict(theta=theta,dt=dt,S_device=r['S'],S21_host_full=full,bins_hz=f)
        for t in LABELS:
            s=s21_record(r['raw'][:round(t*TAU/dt)],scene,f)
            row[f'J_T_{t:.1f}']=power_objective(s)
            arrays[f'S21_T_{t:.1f}']=s
            for b,z in enumerate(s):
                row[f'S21_T_{t:.1f}_bin{b}_re']=float(z.real)
                row[f'S21_T_{t:.1f}_bin{b}_im']=float(z.imag)
        assert np.isfinite(list(row.values())).all()

        np.save(OUT/f'raw_{k:02d}.npy',r['raw'])
        np.savez(OUT/f'derived_{k:02d}.npz',**arrays)
        timing=dict(k=k,solve_s=r['solve_s'],wall_s=time.monotonic()-t0,raw_bytes=r['raw'].nbytes,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            device_memory=jax.devices()[0].memory_stats())
        write(done,dict(row=row,timing=timing,mode=mode))
        rows.append(row); meta['per_design'].append(timing); save_csv(rows)
        meta['wall_s']=time.monotonic()-start; write(OUT/'run_meta.json',meta)
        print('DESIGN_DONE',json.dumps(timing),flush=True)
        if k==0: print('FIRST_DESIGN_PROJECTED_25_WALL_S',25*timing['wall_s'],flush=True)
        del r
    meta['wall_s']=time.monotonic()-start; meta['completed_designs']=len(rows)
    meta['scan_sha256']=digest(OUT/'scan.csv'); write(OUT/'run_meta.json',meta)
    print('SCAN_DONE',meta['scan_sha256'],flush=True)

if __name__=='__main__': main()
