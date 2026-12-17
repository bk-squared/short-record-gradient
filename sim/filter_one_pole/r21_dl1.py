"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import json
import os
import shutil
import math
from pathlib import Path
import resource
import time
from dataclasses import asdict
import numpy as np
from r21_segmented import segmented_exact_tail as exact_checkpoint_tail


def chunked_steps(duration,dt):
    return math.ceil(duration/dt)


def build(dx=.0005):
    import d_smoke as ds
    old=ds.es.PORT_EXTENT_M
    try:
        ds.es.PORT_EXTENT_M=.0005
        return ds.build(dx)
    finally:ds.es.PORT_EXTENT_M=old


def s21_record(raw,scene,f):
    """Host float64 rectangular DFT for the 12/16 tau witness, native wire map."""
    import e1_scene
    grid=scene[0]._build_nonuniform_grid();dt=scene[1]['dt_s'];vi=[]
    for start,stop,names in scene[4]:
        x=np.asarray(raw[:,start:stop],float);nc=len(names)-4
        v=-np.sum(x[:,:nc],axis=1)*float(grid.dz[0])
        i=(x[:,nc]-x[:,nc+1])*float(grid.dy_arr[0])-(x[:,nc+2]-x[:,nc+3])*float(grid.dx_arr[0])
        vi.extend([v,i])
    data=np.stack(vi,axis=1);acc=np.zeros((len(f),4),complex)
    for lo in range(0,len(data),16384):
        hi=min(len(data),lo+16384);acc+=np.exp(-2j*np.pi*np.asarray(f)[:,None]*np.arange(lo,hi)*dt)@data[lo:hi]*dt
    h=np.exp(1j*np.pi*np.asarray(f)*dt)
    return (acc[:,2]-50*acc[:,3]*h)/(acc[:,0]+50*acc[:,1]*h)


class Solves:
    def __init__(self,scene,f,out):self.scene=scene;self.f=np.asarray(f,np.float32);self.out=out;self.cache={};self.compiles=[]
    def run(self,theta,n,completed=False,gradient=True):
        from r21_common import write
        import jax
        import jax.numpy as jnp
        from rfx.ringdown import RingdownSpec
        key=(n,completed,gradient);theta=jnp.asarray(theta,jnp.float32)
        if key not in self.cache:
            sim,info,box,mapping,_,_=self.scene
            def fun(t):
                with exact_checkpoint_tail():
                    r=sim.forward(design_box=box,design_eps_override=t[jnp.asarray(mapping)],n_steps=n,
                                  port_s11_freqs=self.f,checkpoint=True,checkpoint_every=1024 if gradient else None,
                                  ringdown=RingdownSpec() if completed else None)
                s=r.ringdown.s_params if completed else r.s_params
                power=jnp.abs(s[1,0])**2
                value=power[1]+.5*(power[0]+power[2])
                return value,(s,r.time_series,r.ringdown)
            fn=jax.jit(jax.value_and_grad(fun,has_aux=True) if gradient else fun)
            before=time.monotonic();exe=fn.lower(theta).compile();compile_s=time.monotonic()-before
            if len(self.cache)>=4:self.cache.pop(next(iter(self.cache)))
            self.cache[key]=exe;self.compiles.append(dict(steps=n,completed=completed,gradient=gradient,compile_s=compile_s))
            write(self.out/'compiles.json',self.compiles)
        before=time.monotonic();result=jax.block_until_ready(self.cache[key](theta));wall=time.monotonic()-before
        if gradient:(value,(s,raw,rd)),g=result
        else:(value,(s,raw,rd)),g=result,None
        return dict(J=float(value),S=np.asarray(s),raw=np.asarray(raw),rd=rd,g=None if g is None else np.asarray(g,dtype=float),solve_s=wall)


def power_objective(s):return float(abs(s[1])**2+.5*(abs(s[0])**2+abs(s[2])**2))


def main():
    p = argparse.ArgumentParser(description="Run the original single-pole optimizer.")
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--qualification', type=Path)
    p.add_argument('--detuning', action='store_true', help='run arm A through design 40 for the five off-resonance samples')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from r21_common import write, csvwrite, identify_mode
    import jax
    import jax.numpy as jnp
    from comparator import reference_check
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    jax.config.update('jax_enable_x64',False)
    start=time.monotonic();scene=build();dt=scene[1]['dt_s'];theta0=np.full(16,2.2,np.float32)
    # Non-multiple length: compare padded checkpoint scan with native exact scan.
    with exact_checkpoint_tail():
        checked=jax.block_until_ready(scene[0].forward(design_box=scene[2],design_eps_override=jnp.asarray(theta0)[jnp.asarray(scene[3])],n_steps=257,checkpoint=True,checkpoint_every=64,port_s11_freqs=np.array([6e9,6.1e9,6.2e9],np.float32)))
    bare=jax.block_until_ready(scene[0].forward(design_box=scene[2],design_eps_override=jnp.asarray(theta0)[jnp.asarray(scene[3])],n_steps=257,checkpoint=False,port_s11_freqs=np.array([6e9,6.1e9,6.2e9],np.float32)))
    equal=np.array_equal(np.asarray(checked.s_params),np.asarray(bare.s_params)) and np.array_equal(np.asarray(checked.time_series),np.asarray(bare.time_series))
    write(a.out/'checkpoint_smoke.json',dict(steps=257,block=64,native_observables_bit_identical=equal))
    if not equal:raise RuntimeError('exact checkpoint-tail smoke failed')
    write(a.out/'choices.json',dict(scene=scene[1],iterations=80,initial_lr=.05,final_lr=.005,eps_bounds=[1,10],meshes_m=[.0005,.00025,.001/6],truth_schedule='A gradient every iteration; all arms initial/every10/final >=16tau; final designs three meshes'))
    # Qualification: plain long run before freezing target/objective or optimizing.
    provisional=np.array([6.08e9-1e6,6.08e9,6.08e9+1e6],np.float32)
    qual=Solves(scene,provisional,a.out);ntruth=chunked_steps(16.5*130e-9,dt)
    while True:
        if a.qualification:
            q=json.loads((a.qualification/'qualification.json').read_text());z=np.load(a.qualification/'qualification.npz')
            assert np.array_equal(z['theta'],theta0) and float(z['dt'])==dt
            ntruth=q['steps'];r=dict(raw=z['raw'],S=z['S'],solve_s=q['solve_s']);a.qualification=None
        else:r=qual.run(theta0,ntruth,gradient=False)
        mode=identify_mode(r['raw'][:,-3:],dt)
        gate=reference_check(np.array([-mode['alpha_per_s']+2j*np.pi*mode['f_hz']]),ntruth*dt)
        np.savez(a.out/'qualification.npz',raw=r['raw'],S=r['S'],theta=theta0,dt=dt)
        write(a.out/'qualification.json',dict(mode=mode,reference=gate,steps=ntruth,solve_s=r['solve_s']))
        if gate['reference_passed']:break
        ntruth=chunked_steps(16.5*mode['tau_s'],dt)
    # Approximate-Q target is reported numerically; a gross miss is not optimized as DL1.
    if not 2250<=mode['Q']<=2750:raise RuntimeError('DL1 qualification Q outside 2500 +/-10%; geometry must be reported, not silently optimized')
    fstart=mode['f_hz'];tau0=mode['tau_s'];hw=fstart/(2*mode['Q']);f0=fstart*1.02
    f=np.asarray([f0-hw,f0,f0+hw],np.float32)
    frozen=dict(f_start_hz=fstart,Q_start=mode['Q'],tau_start_s=tau0,target_hz=f0,HWHM_start_hz=hw,bins_hz=f,initial_theta=theta0,steps_A=chunked_steps(2*tau0,dt),steps_C=chunked_steps(.25*tau0,dt))
    write(a.out/'frozen.json',frozen);solver=Solves(scene,f,a.out)
    print('DL1_QUALIFIED',mode,'bins',f,flush=True)
    truths=[];arms={};a_comparisons=[];truth0norm=None
    resume=Path(os.environ['R21_RESUME']) if os.environ.get('R21_RESUME') else None
    if a.detuning and (resume or os.environ.get('R21_MESH_ONLY') == '1'):
        p.error('--detuning requires a fresh arm A')
    resume_rows=[];resume_designs=[];resume_grads=[]
    if resume:
        # Only atomically completed optimizer iterations are reused; reconstruct
        # float64 Adam moments in exactly the original recurrence/order.
        with (resume/'arm_A.csv').open() as stream: resume_rows=list(csv.DictReader(stream))
        for row in resume_rows:
            for key in row:
                if key not in ('arm','completion_completed'):row[key]=float(row[key])
            row['iteration']=int(row['iteration']);row['steps']=int(row['steps']);row['completion_completed']=None
        saved=np.load(resume/'arm_A.npz');resume_designs=list(saved['designs']);resume_grads=list(saved['gradients']);resume_theta=saved['final_theta']
        assert len(resume_rows)==len(resume_designs)==len(resume_grads)
        assert [r['iteration'] for r in resume_rows]==list(range(len(resume_rows)))
        with (resume/'A_gradient_comparisons.csv').open() as stream:
            for row in list(csv.DictReader(stream))[:len(resume_rows)]:
                a_comparisons.append({k:(v=='True' if k=='qualifies' else int(v) if k=='iteration' else float(v)) for k,v in row.items()})
        truth0norm=a_comparisons[0]['truth_gradient_norm']
        for i in range(len(resume_rows)):
            label=f'A_{i:03d}'
            item=json.loads((resume/(label+'_truth.json')).read_text())['summary'];truths.append(item);ntruth=max(ntruth,item['steps'])
            for ext in ('json','npz'):shutil.copy2(resume/(label+'_truth.'+ext),a.out/(label+'_truth.'+ext))
        shutil.copy2(resume/'A_initial_value_witness.json',a.out/'A_initial_value_witness.json')
        write(a.out/'resume.json',dict(source=str(resume),completed_A_iterations=len(resume_rows),wrapper='segmented_exact_tail',gradient_equivalence_max_relative=2.6463423966458325e-7))
        if (resume/'arms.json').exists():
            arms=json.loads((resume/'arms.json').read_text())
            assert set(arms)<=set('AB'), 'only fully completed A/B are resumable here'
            truths=[]
            for src in sorted(resume.glob('*_truth.json')):
                item=json.loads(src.read_text())['summary'];truths.append(item);ntruth=max(ntruth,item['steps'])
                shutil.copy2(src,a.out/src.name);shutil.copy2(src.with_suffix('.npz'),a.out/src.with_suffix('.npz').name)
            for arm in arms:
                for ext in ('csv','npz'):shutil.copy2(resume/f'arm_{arm}.{ext}',a.out/f'arm_{arm}.{ext}')
                with (resume/f'arm_{arm}.csv').open() as stream: assert len(list(csv.DictReader(stream)))==80
            write(a.out/'arms.json',arms)
            write(a.out/'resume.json',dict(source=str(resume),completed_arms=list(arms),completed_A_iterations=len(resume_rows),reason='report completed is a property, omitted by dataclasses.asdict'))
        csvwrite(a.out/'truth.csv',truths);csvwrite(a.out/'A_gradient_comparisons.csv',a_comparisons)
    def truth(theta,label,gradient=False,meshscene=None,meshsolver=None):
        nonlocal ntruth
        sc=scene if meshscene is None else meshscene;so=solver if meshsolver is None else meshsolver;d=sc[1]['dt_s']
        n=chunked_steps(ntruth*dt,d)
        while True:
            tr=so.run(theta,n,gradient=gradient);md=identify_mode(tr['raw'][:,-3:],d,fstart)
            gate=reference_check(np.array([-md['alpha_per_s']+2j*np.pi*md['f_hz']]),n*d)
            if gate['reference_passed']:break
            n=chunked_steps(16.5*md['tau_s'],d)
        if sc is scene:ntruth=max(ntruth,n)
        n12=math.ceil(12*md['tau_s']/d);s12=s21_record(tr['raw'][:n12],sc,f);s16=s21_record(tr['raw'],sc,f)
        mdict=dict(label=label,dx_m=sc[1]['dx_m'],steps=n,T_s=n*d,f_hz=md['f_hz'],Q=md['Q'],tau_s=md['tau_s'],J_true=tr['J'],J_host_dft=power_objective(s16),J_12tau=power_objective(s12),reference_over_tau=n*d/md['tau_s'],witness_max_absolute_S=float(np.max(abs(s12-s16))),native_host_max_absolute_S=float(np.max(abs(tr['S'][1,0]-s16))),solve_s=tr['solve_s'],f_minus_target_linewidths=(md['f_hz']-f0)/(2*hw))
        truths.append(mdict);csvwrite(a.out/'truth.csv',truths);write(a.out/(label+'_truth.json'),dict(summary=mdict,mode=md,reference=gate))
        np.savez(a.out/(label+'_truth.npz'),theta=theta,S=tr['S'],g=np.array([]) if tr['g'] is None else tr['g'])
        print('DL1_TRUTH',label,mdict,flush=True)
        return tr,md
    mesh_only=os.environ.get('R21_MESH_ONLY')=='1'
    if mesh_only:
        assert set(arms)==set('AB')
        shutil.copy2(resume/'C_000_completion.json',a.out/'C_000_completion.json')
    for arm in ['A','B','C']:
        if arm in arms or (mesh_only and arm=='C'):continue
        theta=theta0.copy();m=np.zeros(16);v=np.zeros(16);rows=[];designs=[];grads=[]
        n=frozen['steps_A'] if arm=='A' else frozen['steps_C'] if arm=='C' else chunked_steps(6.6*tau0,dt)
        if arm=='A' and resume:
            rows=resume_rows;designs=resume_designs;grads=resume_grads;theta=resume_theta.copy()
            for g in grads:m=.9*m+.1*g;v=.999*v+.001*g*g
        for i in range(len(rows),80):
            while True:
                print('DL1_SOLVE_START',arm,i,n,flush=True)
                r=solver.run(theta,n,completed=arm=='C');md=identify_mode(r['raw'][:,-3:],dt,fstart)
                if arm!='B' or n*dt*md['alpha_per_s']>=6.6:break
                n=max(n+1024,chunked_steps(6.61*md['tau_s'],dt))
            if not np.isfinite(r['J']) or not np.isfinite(r['g']).all():raise RuntimeError(f'{arm} {i} nonfinite objective/gradient')
            row=dict(arm=arm,iteration=i,J=r['J'],steps=n,T_s=n*dt,alphaT=n*dt*md['alpha_per_s'],f_hz=md['f_hz'],Q=md['Q'],solve_s=r['solve_s'],gradient_norm=float(np.linalg.norm(r['g'])),lr=.005+.045*.5*(1+np.cos(np.pi*i/79)),completion_report_s=0.,completion_completed=None)
            if arm=='C':
                before=time.monotonic();host_report=r['rd'].report;report=asdict(host_report);report['completed']=bool(host_report.completed);report['ok']=bool(host_report.ok);row['completion_report_s']=time.monotonic()-before;row['completion_completed']=bool(report['completed']);write(a.out/f'C_{i:03d}_completion.json',report)
                if not row['completion_completed']:raise RuntimeError(f'C {i}: product did not complete')
            if arm=='A' and not a.detuning:
                tr,tm=truth(theta,f'A_{i:03d}',gradient=True)
                norm=float(np.linalg.norm(tr['g']));truth0norm=norm if truth0norm is None else truth0norm
                error=float(np.linalg.norm(r['g']-tr['g'])/norm) if norm else None
                at=tm['alpha_per_s']*n*dt;law=(1+at)*np.exp(-at)
                a_comparisons.append(dict(iteration=i,truth_gradient_norm=norm,qualifies=norm>.1*truth0norm,relative_gradient_error=error,estimate=law,measured_over_estimate=error/law if error is not None else None))
                csvwrite(a.out/'A_gradient_comparisons.csv',a_comparisons)
                if i==0:write(a.out/'A_initial_value_witness.json',dict(target_magnitude_error_db=float(abs(20*np.log10(abs(r['S'][1,0,1])/abs(tr['S'][1,0,1])))),T_over_tau=n*dt/tau0))
            elif not a.detuning and i%10==0:truth(theta,f'{arm}_{i:03d}')
            rows.append(row);designs.append(theta.copy());grads.append(r['g'])
            g=r['g'];m=.9*m+.1*g;v=.999*v+.001*g*g
            theta=np.asarray(np.clip(theta+row['lr']*(m/(1-.9**(i+1)))/(np.sqrt(v/(1-.999**(i+1)))+1e-8),1,10),np.float32)
            csvwrite(a.out/f'arm_{arm}.csv',rows);np.savez(a.out/f'arm_{arm}.npz',designs=np.asarray(designs),gradients=np.asarray(grads),final_theta=theta)
            print('DL1_ITER',arm,i,row,flush=True)
            if a.detuning and i == 40:
                return
        tr,md=truth(theta,f'{arm}_final');arms[arm]=dict(theta=theta,truth=truths[-1],steps=n)
        write(a.out/'arms.json',arms)
    # Same-design cost measurement: B and C at C's final design, reported separately from optimization.
    timings={}
    if 'C' in arms:
        theta=arms['C']['theta'];md=identify_mode(solver.run(theta,ntruth,gradient=False)['raw'][:,-3:],dt,fstart)
        nb=max(arms['B']['steps'],chunked_steps(6.6*md['tau_s'],dt))
        timings={}
        for arm,n,complete in [('B',nb,False),('C',frozen['steps_C'],True)]:
            solver.run(theta,n,completed=complete)
            timings[arm]=[solver.run(theta,n,completed=complete)['solve_s'] for _ in range(3)]
        write(a.out/'same_design_cost.json',dict(design='C_final',B_s=timings['B'],C_s=timings['C'],median_C_over_B=float(np.median(timings['C'])/np.median(timings['B'])) if 'C' in timings else None))
    for dx in [.00025,.001/6]:
        ms=build(dx);out=a.out/f'mesh_{dx:.9f}';out.mkdir(exist_ok=True);so=Solves(ms,f,out)
        write(out/'scene.json',ms[1])
        for arm in arms:truth(arms[arm]['theta'],f'{arm}_final_dx{dx:.9f}',meshscene=ms,meshsolver=so)
        del so,ms;jax.clear_caches()
    qualified=[r for r in a_comparisons if r['qualifies']]
    write(a.out/'summary.json',dict(arms=arms,C_status='blocked by initial W0' if mesh_only else 'completed',P1_qualified_iterations=len(qualified),P1_fraction_gradient_error_at_least_estimate=float(np.mean([r['relative_gradient_error']>=r['estimate'] for r in qualified])) if qualified else None,P2_B_C_frequency_difference_linewidths=abs(arms['B']['truth']['f_hz']-arms['C']['truth']['f_hz'])/(2*hw) if 'C' in arms else None,P2_J_B_minus_C_db=10*np.log10(arms['B']['truth']['J_true']/arms['C']['truth']['J_true']) if 'C' in arms else None,P3_median_C_over_B=float(np.median(timings['C'])/np.median(timings['B'])) if 'C' in timings else None,wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device_memory=jax.devices()[0].memory_stats()))
    print('DL1_DONE',flush=True)


if __name__=='__main__':main()
