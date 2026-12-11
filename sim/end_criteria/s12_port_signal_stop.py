"""S-1: stored records only; ten-period block maxima and running peak.

Meep 1.34.0 simulation.py:5275-5335: accumulate |v|^2 every timestep;
check when t > t0+dt_check, update max_abs, reset block maximum and t0.
For the explicitly post-source S-1 criterion, initialize t0 at source end and
sample strictly post-source. No RMS, future/global peak, or extra holdoff.
All spectral maps, inputs and metrics are imported unchanged from Round 11.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['s12-port-signal-stop-record-1'])
import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import s11_analyse as base


def window_max(v,dt,f,se,out,name):
    interval=10/f
    # Array index j corresponds to the record end (j+1)*dt.
    first=int(np.floor(se/dt))
    end=int(np.floor((se+interval)/dt))+1
    width=int(np.floor(interval/dt))+1
    running=0.;lo=first;rows=[];chosen=None
    while end<=len(v):
        power=float(np.max(np.abs(v[lo:end])**2));running=max(running,power)
        ratio=power/running if running else 0.
        stop=bool(power<=1e-4*running)
        if stop and chosen is None:chosen=end
        rows.append(dict(check_index=len(rows)+1,t_s=end*dt,t_ns=end*dt*1e9,
            envelope_db=float(10*np.log10(max(ratio,1e-300))),
            window_first_sample_index=lo,window_last_sample_index=end-1,
            window_sample_count=end-lo,window_max_power=power,running_max_power=running,
            power_ratio=ratio,criterion_satisfied=stop,is_T40=end==chosen))
        lo=end;end+=width
    if chosen is None:raise RuntimeError(name+': no S-1 stop within reference')
    base.csvwrite(out/f'envelope_{name}.csv',rows)
    hit=next(r for r in rows if r['is_T40']);previous=rows[hit['check_index']-2] if hit['check_index']>1 else None
    meta=dict(rule='max |V|^2 in completed ten-feature-period check interval <=1e-4 running post-source maximum',
        source_end_s=se,dt_check_requested_s=interval,check_comparison='strict t > previous_check_time + dt_check, as native Meep',
        initial_check_origin_s=se,first_post_source_sample_index=first,
        regular_check_interval_steps=width,regular_check_interval_s=width*dt,
        first_check_record_end_s=rows[0]['t_s'],T40_steps=chosen,T40_s=chosen*dt,
        stopping_check=hit['check_index'],at_crossing_db=hit['envelope_db'],
        previous_check_db=None if previous is None else previous['envelope_db'],
        checks_through_full_reference=len(rows),saved_envelope_sampling='every check; diagnostics continue beyond first stop without changing T40')
    assert hit['power_ratio']<=1e-4 and (previous is None or previous['power_ratio']>1e-4)
    return chosen,meta


def main():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    base.envelope=window_max;base.main()
    out=Path(sys.argv[sys.argv.index('--out')+1]);name=sys.argv[sys.argv.index('--structure')+1]
    p=out/f'method_{name}.json';m=json.loads(p.read_text());m.update(analysis_commit_at_start=commit,
        stop_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        spectral_script_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),new_fdtd=False,new_pole_fit=False)
    base.write(p,m)
    if name=='C':
        planpath=base.ROOT/_public_input('s12-port-signal-stop-record-1');plan=json.loads(planpath.read_text());pole=plan['identification']['selected'];alpha=pole['decay_per_s'];duration=np.log(100)/alpha;se=m['envelope']['source_end_s']
        base.write(out/'c_tm110_alone.json',dict(pole_source=str(planpath),frequency_hz=pole['f_hz'],alpha_per_s=alpha,tau_s=1/alpha,
            amplitude_ratio=.01,power_ratio=1e-4,elapsed_decay_s=duration,elapsed_decay_ns=duration*1e9,elapsed_decay_over_tau=float(np.log(100)),
            reference_origin='post-source mode peak at source_end for a single monotonically decaying exponential',source_end_s=se,
            absolute_record_time_s=se+duration,absolute_record_time_ns=(se+duration)*1e9,
            note='Analytic isolated-mode decay, not a new stop measurement or refit; amplitude cancels.'))
if __name__=='__main__':main()
