"""N-1 case 2: the unchanged cavity with native openEMS EndCriteria."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import os
from pathlib import Path
import re
import resource
import time
import numpy as np
import xo_openems as base
from round5_common import dft
from n1_analyse import write,openems_energy

H=1.719438986730111e-5
ALPHA=1/3.044428485168806e-8
F=6080761327.915797


def spectra(d,T=None):
    """Use each port's native electric and magnetic sample times."""
    v=dft(d['u_time'],d['voltage'],[F],T)[0];i=dft(d['i_time'],d['current'],[F],T)[0]
    return (v-50*i)/(v+50*i)


def run(out,label,theta,n,end,threads):
    """Save native traces, solver energy log, stop sample and criterion value."""
    dest=out/label
    if (dest/'record.json').exists() and (dest/'port_record.npz').exists():
        rec=json.loads((dest/'record.json').read_text())
        if (rec['theta'],rec['requested_steps'],rec['end_criteria'])==(theta,n,end):
            rec['energy_trace']=openems_energy(Path(rec['log']).read_text())
            rec['print_step_intervals']=np.diff([sample['step'] for sample in rec['energy_trace']])
            write(dest/'record.json',rec)
            print('N1_OPENEMS_REUSED',label,flush=True)
            return dict(np.load(dest/'port_record.npz')),rec
    fd,p=base.build(1000,n,theta);fd.SetEndCriteria(end)
    started=time.monotonic();log=base.capture(fd,dest,threads=threads)
    p.CalcPort(str(dest),[F]);d=dict(u_time=np.asarray(p.u_time),i_time=np.asarray(p.i_time),voltage=np.asarray(p.ut_tot),current=np.asarray(p.it_tot))
    native=complex(p.uf_ref[0]/p.uf_inc[0]);own=spectra(d)
    if abs(native-own)>1e-8:raise RuntimeError('native CalcPort comparator differs')
    energy=openems_energy(log)
    final=re.findall(r'Time for\s+(\d+)\s+iterations',log)
    timing=re.findall(r'(?:time\s*step|timestep)(?:\s*\(s\))?\s*:\s*([\deE+.-]+)',log,re.I)
    dt=float(timing[0]) if timing else None
    rec=dict(label=label,theta=theta,origin='run start',mesh={axis:np.asarray(fd.GetCSX().GetGrid().GetLines(axis)).tolist() for axis in 'xyz'},excitation=[8e9,4e9],end_criteria=end,requested_steps=n,native_s=native,own_s=own,energy_trace=energy,print_step_intervals=np.diff([e['step'] for e in energy]),final_step=int(final[-1]) if final else None,solver_dt_s=dt,wall_s=time.monotonic()-started,record_end_s=float(min(d['u_time'][-1],d['i_time'][-1])),numpy_version=np.__version__,openems_version=__import__('openEMS').__version__,log=str(dest/'_openems_stdout.log'))
    np.savez(dest/'port_record.npz',**d);write(dest/'record.json',rec);print('N1_OPENEMS_RUN',label,rec['record_end_s'],flush=True)
    return d,rec


def main():
    """Form the fixed-step comparator and FD floor before the native stops."""
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=8);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();records={};metas={}
    smoke,sm=run(a.out,'dt_pilot',0.,200,0.,a.threads)
    if sm['solver_dt_s'] is None:raise RuntimeError('solver timestep not present in native log')
    n=int(np.ceil(16/ALPHA/sm['solver_dt_s']))
    for label,theta in [('nominal',0.),('plus',H),('minus',-H),('half_plus',H/2),('half_minus',-H/2)]:
        records[label],metas[label]=run(a.out,label,theta,n,0.,a.threads)
    from o2_openems import pole
    mode=pole(records['nominal'],'1000');g=(spectra(records['plus'])-spectra(records['minus']))/(2*H);gh=(spectra(records['half_plus'])-spectra(records['half_minus']))/H
    floor=float(abs(g-gh)/abs(gh));stored=complex(21.1214920649922,104.60244213099064)
    comparator=dict(Q=mode['Q'],stored_Q=582.,Q_relative=abs(mode['Q']/582-1),gradient=g,stored_gradient=stored,gradient_relative=abs(g-stored)/abs(stored),floor=floor,stored_floor=.0032916716840492586,floor_factor=floor/.0032916716840492586)
    comparator['passed']=comparator['Q_relative']<=.01 and comparator['gradient_relative']<=.002 and 1/1.5<=comparator['floor_factor']<=1.5
    meta=dict(case=2,comparator=comparator,frequency_hz=F,alpha0_per_s=mode['alpha_per_s'],source_end_s=1e-9,solver_dt_s=sm['solver_dt_s'],h=H,floor=floor,g_ref=[g.real,g.imag],stops=[],reference_native=metas,job=os.environ['JOB_ID'],openems_version=__import__('openEMS').__version__,numpy_version=np.__version__)
    write(a.out/'comparator.json',comparator);write(a.out/'meta.json',meta)
    if not comparator['passed']:
        write(a.out/'stopped.json',dict(reason='comparator check',comparator=comparator));return
    nominal=records['nominal'];t=nominal['u_time'];y=np.column_stack((nominal['voltage'],np.interp(t,nominal['i_time'],nominal['current'])))
    data=dict(t=t,y=y)
    for tag in ('plus','minus'):
        d=records[tag];data[tag+'_t']=d['u_time'];data[tag]=np.column_stack((d['voltage'],np.interp(d['u_time'],d['i_time'],d['current'])))
    np.savez(a.out/'reference.npz',**data)
    for end in (1e-3,1e-4,1e-5,1e-6):
        pair=[];rr=[]
        for label,theta in [('nominal',0.),('plus',H),('minus',-H)]:
            d,r=run(a.out,f'end_{end:g}_{label}',theta,2000000,end,a.threads);pair.append(d);rr.append(r)
        common=min(x['record_end_s'] for x in rr);gs=(spectra(pair[1])-spectra(pair[2]))/(2*H);gc=(spectra(pair[1],common)-spectra(pair[2],common))/(2*H)
        event=dict(time_s=common,index=int(np.searchsorted(t,common)),watched=None,reference=None,ratio=None)
        meta['stops'].append(dict(criterion=f'EndCriteria {end:g}',event=event,self_stopped_gradient=gs,common_native_gradient=gc,self_epsilon_g=float(abs(gs-g)/abs(g)),common_epsilon_g=float(abs(gc-g)/abs(g)),delta_T_s=abs(rr[1]['record_end_s']-rr[2]['record_end_s']),native_runs=rr,w='cannot judge: native log has no excitation-time energy normalization'))
        write(a.out/'meta.json',meta)
    meta.update(wall_s=time.monotonic()-started,peak_memory_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024);write(a.out/'meta.json',meta)


if __name__=='__main__':main()
