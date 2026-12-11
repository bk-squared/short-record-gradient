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
from r23_dl1_common import write,csvwrite,identify_mode
from r23_dl1_segmented import segmented_exact_tail as exact_checkpoint_tail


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

    def gradient_witness(self,theta,n,rd):
        import jax
        import jax.numpy as jnp
        from rfx.ringdown import RingdownSpec,gradient_witness
        begin=time.monotonic()
        if not hasattr(self,'witness_cache'):self.witness_cache={}
        if n not in self.witness_cache:
            sim,info,box,mapping,_,_=self.scene
            def both(t):
                with exact_checkpoint_tail():
                    r=sim.forward(design_box=box,design_eps_override=t[jnp.asarray(mapping)],n_steps=n,
                        port_s11_freqs=self.f,checkpoint=True,checkpoint_every=1024,ringdown=RingdownSpec())
                weights=jnp.asarray([.5,1.,.5],jnp.float32)
                return jnp.stack([weights*jnp.abs(r.ringdown.s_params[1,0])**2,
                                  weights*jnp.abs(r.ringdown.s_params_long[1,0])**2])
            self.witness_cache[n]=jax.jit(jax.jacrev(both)).lower(jnp.asarray(theta,jnp.float32)).compile()
        t=time.monotonic()
        jac=np.asarray(jax.block_until_ready(self.witness_cache[n](jnp.asarray(theta,jnp.float32))))
        solve=time.monotonic()-t
        # The optimizer parameter pytree is one array leaf: 16 direct epsilon blocks.
        g,g_early=jac
        aggregate=gradient_witness({'eps_blocks':g},{'eps_blocks':g_early},ringdown=rd,bin_axis=0)
        bins=[gradient_witness({'eps_blocks':g[k:k+1]},{'eps_blocks':g_early[k:k+1]},ringdown=rd,bin_axis=0) for k in range(3)]
        return dict(parameter_leaves=['eps_blocks'],bin_axis=0,bins_hz=self.f,aggregate=aggregate._asdict(),
                    per_leaf={'eps_blocks':[w._asdict() for w in bins]},gradient_per_bin=g,early_gradient_per_bin=g_early,
                    all_judged_and_passed=bool(aggregate.judged and aggregate.ok and all(w.judged and w.ok for w in bins)),
                    solve_s=solve,wall_s=time.monotonic()-begin)


def power_objective(s):return float(abs(s[1])**2+.5*(abs(s[0])**2+abs(s[2])**2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--qualification',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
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
    write(a.out/'choices.json',dict(scene=scene[1],iterations=80,initial_lr=.002,final_lr=.0002,eps_bounds=[1,10],meshes_m=[.0005,.00025,.001/6],truth_schedule='A gradient every iteration; all arms initial/every10/final >=16tau; final designs three meshes'))
    # Qualification: plain long run before freezing target/objective or optimizing.
    provisional=np.array([6.08e9-1e6,6.08e9,6.08e9+1e6],np.float32)
    qual=Solves(scene,provisional,a.out);ntruth=chunked_steps(16.5*130e-9,dt)
    while True:
        if a.qualification:
            import json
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
    fstart=mode['f_hz'];tau0=mode['tau_s'];hw=fstart/(2*mode['Q']);f0=fstart+3.0*(2*hw)
    f=np.asarray([f0-hw,f0,f0+hw],np.float32)
    frozen=dict(f_start_hz=fstart,Q_start=mode['Q'],tau_start_s=tau0,target_hz=f0,HWHM_start_hz=hw,bins_hz=f,initial_theta=theta0,steps_A=chunked_steps(2*tau0,dt),steps_C=chunked_steps(.25*tau0,dt))
    write(a.out/'frozen.json',frozen);solver=Solves(scene,f,a.out)
    print('DL1_QUALIFIED',mode,'bins',f,flush=True)
    truths=[];arms={};a_comparisons=[];truth0norm=None
    step_samples={arm:[] for arm in 'ABC'}
    c_status='not reached'
    def step_record(arm,iteration,freq,previous):
        delta=(freq-previous)/(2*hw) if previous is not None else None
        step_samples[arm].append(dict(iteration=iteration,f_hz=freq,delta_linewidths=delta))
        measured={k:max((abs(r['delta_linewidths']) for r in v if r['delta_linewidths'] is not None),default=None) for k,v in step_samples.items()}
        write(a.out/'step_bound.json',dict(bound=.30,max_abs_delta_linewidths=measured,exceeded_by_arm={k:(v>.30 if v is not None else None) for k,v in measured.items()},any_exceeded=any(v is not None and v>.30 for v in measured.values()),samples=step_samples))
        return delta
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
    for arm in ['A','B','C']:
        theta=theta0.copy();m=np.zeros(16);v=np.zeros(16);rows=[];designs=[];grads=[]
        n=frozen['steps_A'] if arm=='A' else frozen['steps_C'] if arm=='C' else chunked_steps(6.6*tau0,dt)
        previous_f=None;stopped=False
        for i in range(len(rows),80):
            while True:
                print('DL1_SOLVE_START',arm,i,n,flush=True)
                r=solver.run(theta,n,completed=arm=='C')
                if arm=='C':
                    before=time.monotonic();host_report=r['rd'].report;report=asdict(host_report)
                    report.update(completed=bool(host_report.completed),ok=bool(host_report.ok))
                    report_s=time.monotonic()-before
                    write(a.out/f'C_{i:03d}_completion.json',report)
                    if not host_report.completed:
                        (a.out/f'C_{i:03d}_refusal.txt').write_text(str(host_report.failure)+'\n')
                        c_status=f'completion refused at iteration {i}';stopped=True;break
                md=identify_mode(r['raw'][:,-3:],dt,fstart)
                if arm!='B' or n*dt*md['alpha_per_s']>=6.6:break
                n=max(n+1024,chunked_steps(6.61*md['tau_s'],dt))
            if stopped:break
            if not np.isfinite(r['J']) or not np.isfinite(r['g']).all():raise RuntimeError(f'{arm} {i} nonfinite objective/gradient')
            row=dict(arm=arm,iteration=i,J=r['J'],steps=n,T_s=n*dt,alphaT=n*dt*md['alpha_per_s'],f_hz=md['f_hz'],Q=md['Q'],solve_s=r['solve_s'],gradient_norm=float(np.linalg.norm(r['g'])),lr=.0002+.0018*.5*(1+np.cos(np.pi*i/79)),completion_report_s=0.,completion_completed=None)
            row['f_minus_target_linewidths']=(md['f_hz']-f0)/(2*hw)
            row['delta_f_linewidths']=step_record(arm,i,md['f_hz'],previous_f);previous_f=md['f_hz']
            row['gradient_witness_s']=0.
            if arm=='C':
                row['completion_report_s']=report_s;row['completion_completed']=bool(report['completed'])
                witness=solver.gradient_witness(theta,n,r['rd'])
                write(a.out/f'C_{i:03d}_gradient_witness.json',witness)
                row['gradient_witness_s']=witness['wall_s']
                if not witness['all_judged_and_passed']:
                    c_status=f'gradient witness not passed at iteration {i}'
                    write(a.out/'C_stop.json',dict(reason=c_status,witness=witness))
                    rows.append(row);designs.append(theta.copy());grads.append(r['g'])
                    csvwrite(a.out/'arm_C.csv',rows)
                    np.savez(a.out/'arm_C.npz',designs=np.asarray(designs),gradients=np.asarray(grads),stopped_theta=theta)
                    stopped=True;break
            if arm=='A':
                tr,tm=truth(theta,f'A_{i:03d}',gradient=True)
                norm=float(np.linalg.norm(tr['g']));truth0norm=norm if truth0norm is None else truth0norm
                error=float(np.linalg.norm(r['g']-tr['g'])/norm) if norm else None
                at=tm['alpha_per_s']*n*dt;law=(1+at)*np.exp(-at)
                a_comparisons.append(dict(iteration=i,truth_gradient_norm=norm,qualifies=norm>.1*truth0norm,relative_gradient_error=error,estimate=law,measured_over_estimate=error/law if error is not None else None))
                csvwrite(a.out/'A_gradient_comparisons.csv',a_comparisons)
                if i==0:write(a.out/'A_initial_value_witness.json',dict(target_magnitude_error_db=float(abs(20*np.log10(abs(r['S'][1,0,1])/abs(tr['S'][1,0,1])))),T_over_tau=n*dt/tau0))
            elif i%10==0:truth(theta,f'{arm}_{i:03d}')
            rows.append(row);designs.append(theta.copy());grads.append(r['g'])
            g=r['g'];m=.9*m+.1*g;v=.999*v+.001*g*g
            theta=np.asarray(np.clip(theta+row['lr']*(m/(1-.9**(i+1)))/(np.sqrt(v/(1-.999**(i+1)))+1e-8),1,10),np.float32)
            csvwrite(a.out/f'arm_{arm}.csv',rows);np.savez(a.out/f'arm_{arm}.npz',designs=np.asarray(designs),gradients=np.asarray(grads),final_theta=theta)
            print('DL1_ITER',arm,i,row,flush=True)
        if stopped:
            write(a.out/'C_status.json',dict(status=c_status,completed_updates=i))
            continue
        tr,md=truth(theta,f'{arm}_final')
        step_record(arm,80,md['f_hz'],previous_f)
        if arm=='C':c_status='completed 80 updates'
        arms[arm]=dict(theta=theta,truth=truths[-1],steps=n)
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
    btruth=arms['B']['truth'];ct=arms.get('C',{}).get('truth')
    def median_time(arm):
        with (a.out/f'arm_{arm}.csv').open() as stream:return float(np.median([float(r['solve_s']) for r in csv.DictReader(stream)]))
    write(a.out/'summary.json',dict(arms=arms,C_status=c_status,
        P1_prime=dict(raw_abs_A_B_linewidths=abs(arms['A']['truth']['f_hz']-btruth['f_hz'])/(2*hw),band_max=.5),
        P2=dict(B_offset_linewidths=btruth['f_minus_target_linewidths'],C_offset_linewidths=ct['f_minus_target_linewidths'] if ct else None,B_C_separation_linewidths=abs(btruth['f_hz']-ct['f_hz'])/(2*hw) if ct else None,J_B_minus_C_db=10*np.log10(btruth['J_true']/ct['J_true']) if ct else None,position_band_max=.5,J_difference_band_max_db=.1),
        P3=dict(median_iteration_s={arm:median_time(arm) for arm in arms},median_C_over_B=median_time('C')/median_time('B') if ct else None,band_max=1/3),
        P4=dict(qualifying_iterations=[r['iteration'] for r in qualified],qualifying_errors=[r['relative_gradient_error'] for r in qualified],median=float(np.median([r['relative_gradient_error'] for r in qualified])) if qualified else None,per_iteration_band=[.05,.5],median_band=[.10,.41],any_above_1=any(r['relative_gradient_error']>1 for r in qualified)),
        wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device_memory=jax.devices()[0].memory_stats()))
    print('DL1_DONE',flush=True)


if __name__=='__main__':main()
