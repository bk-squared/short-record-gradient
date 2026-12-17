"""Optimize one square-filter arm."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Environment variables include R28_OUT, R28_ROOT and R28_ARM.")
    parser.parse_args()

    import sys as _public_sys
    from pathlib import Path as _PublicPath
    _public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
    _public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
    import os,json,math,time
    from pathlib import Path
    import jax
    jax.config.update('jax_enable_x64',False)
    import numpy as np
    from r28_tp2_common import write,csvwrite
    from r28_tp2_scene import build
    from r28_tp2_solve import Solves
    from r28_tp2_measure import poles
    out=Path(os.environ['R28_OUT']);root=Path(os.environ['R28_ROOT']);arm=os.environ['R28_ARM']
    frozen=json.loads((Path(__file__).with_name('frozen_r27.json')).read_text());assert frozen['status']=='qualified'
    gate=json.loads((root/'start/start_gate.json').read_text());assert not gate['stop_required']
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    scene=build();dt=scene[1]['dt_s'];assert dt==frozen['dt_s'];write(out/'scene.json',scene[1])
    solver=Solves(scene,frozen['bins_float32_hz'],out)
    records={a:math.ceil(k*frozen['tau_q_s']/dt) for a,k in [('A1',1),('A1.5',1.5),('A2',2),('A3',3)]};records['B']=frozen['steps']['B'];n=records[arm]
    u_start=frozen['u0']+(frozen['alpha_q_per_s']-frozen['delta0_measured_per_s'])/frozen['ddelta_du_per_s']
    params=np.array([frozen['s0'],u_start],np.float32);m=np.zeros(2);v=np.zeros(2)
    rows=[];gradients=[];previous=None;previous_step=np.zeros(2);maxlr=.4*np.array([frozen['s_max'],frozen['u_max']]);linewidth=2*frozen['alpha_q_per_s']
    def relative(diff,ref):return float(abs(diff)/abs(ref)) if abs(ref)>0 else None
    for iteration in range(81):
        r=solver.run(params,n)
        invalid=bool(np.any(np.abs(r['S21'])**2<=0) or not np.isfinite(r['J']))
        p,ident,md=poles(r['raw'],dt)
        if previous is None:dc=dd=0.
        else:dc=abs(md['omega_c_per_s']-previous['omega_c_per_s'])/linewidth;dd=abs(md['delta_per_s']-previous['delta_per_s'])/linewidth
        lr=maxlr*(.1+.9*.5*(1+math.cos(math.pi*iteration/79))) if iteration<80 else np.zeros(2)
        step=np.zeros(2);unclipped=np.zeros(2)
        if iteration<80 and not invalid:
            m=.9*m+.1*r['g'];v=.999*v+.001*r['g']**2
            unclipped=-lr*(m/(1-.9**(iteration+1)))/(np.sqrt(v/(1-.999**(iteration+1)))+1e-8)
            trial=params.astype(float)+unclipped
            blocks=np.clip([trial[0]+trial[1],trial[0]-trial[1]],1.,10.)
            new=np.array([(blocks[0]+blocks[1])/2,(blocks[0]-blocks[1])/2],np.float32);step=new.astype(float)-params
        row=dict(arm=arm,iteration=iteration,s=float(params[0]),u=float(params[1]),**md,delta_over_frozen_alpha=md['delta_per_s']/frozen['alpha_q_per_s'],steps=n,T_s=n*dt,
                 centre_minus_fc_linewidths=(md['centre_hz']-frozen['fc_hz'])/(2*frozen['HWHM_q_hz']),
                 J=r['J'],J_term_c=float(r['terms'][0]),J_term_plus=float(r['terms'][1]),J_term_minus=float(r['terms'][2]),
                 power_c=float(abs(r['S21'][0])**2),power_plus=float(abs(r['S21'][1])**2),power_minus=float(abs(r['S21'][2])**2),
                 dJ_ds=float(r['g'][0]),dJ_du=float(r['g'][1]),lr_s=float(lr[0]),lr_u=float(lr[1]),step_s=float(step[0]),step_u=float(step[1]),
                 incoming_centre_step_linewidths=dc,incoming_delta_step_linewidths=dd,step_bound_exceeded=bool(dc>.15 or dd>.15),invalid_objective=invalid,solve_s=r['solve_s'])
        rows.append(row);csvwrite(out/('arm_'+arm+'.csv'),rows);write(out/'iterations.json',rows)
        write(out/('identification_'+str(iteration)+'.json'),ident)
        print('R28_ITER',arm,iteration,'s,u',params.tolist(),'delta_alpha',md['delta_over_alpha'],'J',r['J'],'step_bound_flag',row['step_bound_exceeded'],flush=True)
        if invalid or row['step_bound_exceeded']:
            print('R28_ARM_STOP',arm,'invalid_objective',invalid,'step_bound_exceeded',row['step_bound_exceeded'],flush=True)
            break
        if arm.startswith('A') and iteration in [0,20,40,60,80]:
            shortspec=solver.spectral(params,n);nl=math.ceil(16.5*max(md['max_tau_s'],frozen['tau_q_s'])/dt)
            for attempt in range(2):
                long=solver.run(params,nl);lp,li,lmd=poles(long['raw'],dt)
                if nl*dt>=16*lmd['max_tau_s']:break
                nl=math.ceil(16.5*lmd['max_tau_s']/dt)
            else:raise RuntimeError('same failure twice: checkpoint gradient reference below16tau')
            longspec=solver.spectral(params,nl)
            record=dict(arm=arm,iteration=iteration,s=float(params[0]),u=float(params[1]),short_steps=n,long_steps=nl,reference_over_max_tau=nl*dt/lmd['max_tau_s'],
                        short_g=r['g'],long_g=long['g'],dJ_ds_relative_error=relative(r['g'][0]-long['g'][0],long['g'][0]),
                        dJ_du_relative_error=relative(r['g'][1]-long['g'][1],long['g'][1]),short_dS=shortspec['dS'],long_dS=longspec['dS'],
                        per_bin_parameter_relative_error=[[relative(shortspec['dS'][i,j]-longspec['dS'][i,j],longspec['dS'][i,j]) for j in range(2)] for i in range(3)],
                        short_spectral_s=shortspec['solve_s'],long_reverse_s=long['solve_s'],long_spectral_s=longspec['solve_s'])
            gradients.append(record);write(out/'gradient_errors.json',gradients)
            np.savez(out/('gradient_checkpoint_'+str(iteration)+'.npz'),raw=long['raw'],params=params,dt=dt,short_dS=shortspec['dS'],long_dS=longspec['dS'],short_g=r['g'],long_g=long['g'])
            print('R28_GRADIENT_CHECKPOINT',arm,iteration,'errors',record['dJ_ds_relative_error'],record['dJ_du_relative_error'],flush=True)
        previous=md
        if iteration<80:params=new
    write(out/'final_design.json',dict(arm=arm,s=float(params[0]),u=float(params[1]),T_s=n*dt,steps=n,iterations=iteration,stop_flag=bool(rows[-1]['invalid_objective'] or rows[-1]['step_bound_exceeded']),
                                      step_bound_any_exceeded=any(x['step_bound_exceeded'] for x in rows)))
    print('R28_ARM_DONE',arm,flush=True)


if __name__ == "__main__":
    main()
