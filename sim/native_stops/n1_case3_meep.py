'N-1 native Meep rules with the round-4 registered DFT objects.\n\nKnown-good binary-grating tutorial: round 4 records FD -0.0028445196535505923\nand adjoint -0.002524704457028324, log execution-record/results/tutorial.log.\nThe unchanged cavity comparator is rerun here before native stop pairs.\n'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
import inspect
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import meep as mp
import meep.adjoint as mpa
from autograd import numpy as npa
import xm_meep as base
from xm_round4 import run as stored_run
from n1_analyse import write,integral

TIME=1e-3/299792458.
F=5734687795.482127
ALPHA=6373638.429469145
H=3e-5
VERSIONS=dict(meep_version=mp.__version__,numpy_version=np.__version__)


def run(out,label,theta,rule='fixed',setting=None,T=None,record=True):
    """Let OptimizationProblem register all its native forward DFT objects."""
    sim,region=base.build(3000,2,theta);samples=[];criterion_trace=[]
    field=mpa.FourierFields(sim,mp.Volume(center=base.MON,size=mp.Vector3()),mp.Ez)
    def sample(s):samples.append((s.meep_time(),s.get_field_point(mp.Ez,base.MON)))
    original=mp.stop_when_dft_decayed;registered=[]
    def replacement(*args,**kwargs):
        registered.extend([dict(type=type(x).__name__,description=repr(x)) for x in sim.dft_objects])
        native=mp.stop_when_fields_decayed(50,mp.Ez,base.MON,setting) if rule=='fields' else original(setting)
        def check(s):
            fired=native(s)
            if fired:criterion_trace.append(dict(time_meep=s.meep_time(),fired=True))
            return fired
        return check
    if rule!='fixed':mp.stop_when_dft_decayed=replacement
    opt=mpa.OptimizationProblem(simulation=sim,objective_functions=lambda e:npa.sum(npa.abs(e)**2),objective_arguments=[field],design_regions=[region],frequencies=[F*TIME],decay_by=1e-30 if rule=='fixed' else setting,minimum_run_time=T if T is not None else 0,maximum_run_time=T if T is not None else np.inf,step_funcs=[sample] if record else [])
    start=time.monotonic()
    try:
        opt([np.full(13*12,theta)],need_gradient=False)
        E=complex(np.asarray(opt.results_list[0]).squeeze())
        rec=dict(label=label,theta=theta,origin='run start',mesh=[list(sim.cell_size),sim.resolution],excitation=[list(sim.sources[0].center),float(sim.fields.last_source_time())],E=E,forward_end_meep=float(sim.meep_time()),source_end_meep=float(sim.fields.last_source_time()),registered_dft_objects=registered,criterion_events=criterion_trace,rule=rule,setting=setting,wall_s=time.monotonic()-start,**VERSIONS)
        if record:
            tr=np.asarray(samples,complex);np.savez(out/(label+'.npz'),time_meep=tr[:,0].real,Ez=tr[:,1],**VERSIONS)
        else:tr=None
        write(out/(label+'.json'),rec);print('N1_MEEP_RUN',label,rec['forward_end_meep'],flush=True)
        return rec,tr
    finally:
        mp.stop_when_dft_decayed=original;sim.reset_meep()


def E(rec):
    """Read either the native record or the frozen round-4 record layout."""
    return rec['E'] if 'E' in rec else complex(rec['E_re'],rec['E_im'])


def main():
    """Check Q, each stored ratio, the reference DFT and its native FD floor."""
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--stored',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert VERSIONS==dict(meep_version='1.34.0',numpy_version='1.26.4');print(VERSIONS,flush=True)
    write(a.out/'native_rule_sources.json',dict(fields=inspect.getsource(mp.stop_when_fields_decayed),dft=inspect.getsource(mp.stop_when_dft_decayed),forward=inspect.getsource(mpa.OptimizationProblem.forward_run),**VERSIONS))
    pole=base.identify(3000,2,.5);refs=[];traces=[]
    for label,theta in [('nominal',.5),('plus',.5+H),('minus',.5-H)]:
        r,tr=run(a.out,label,theta,T=22.3/(ALPHA*TIME));refs.append(r);traces.append(tr)
    g=(E(refs[1])-E(refs[2]))/(2*H)
    stored=json.loads((a.stored/'reference.json').read_text());storedE=complex(stored['prior_baseline']['reference']['E_re'],stored['prior_baseline']['reference']['E_im'])
    fp=[]
    for decay in (1e-11,1e-13):
        pair=[stored_run(3000,2,F*TIME,.5+sgn*H,decay=decay)[0] for sgn in (1,-1)]
        fp.append((E(pair[0])-E(pair[1]))/(2*H))
    floor=max(float(abs(fp[1]-fp[0])/abs(fp[0])),float(64*np.finfo(float).eps*(abs(E(refs[1]))+abs(E(refs[2])))/(2*H*abs(g))))
    rows=[]
    with (a.stored/'law.csv').open() as f:
        for old in csv.DictReader(f):
            T=float(old['T_s'])/TIME
            pair=[stored_run(3000,2,F*TIME,.5+sgn*H,T=T)[0] for sgn in (1,-1)]
            gt=(E(pair[0])-E(pair[1]))/(2*H);err=abs(gt-g)/abs(g);x=float(old['tau_multiple']);ratio=err/((1+x)*np.exp(-x))
            rows.append(dict(alpha_T=x,ratio=ratio,stored_ratio=float(old['ratio']),difference=ratio-float(old['ratio']),passed=abs(ratio-float(old['ratio']))<=.02))
    comparator=dict(Q=pole['harminv_Q'],stored_Q=2827.,Q_relative=abs(pole['harminv_Q']/2827-1),reference_DFT=E(refs[0]),stored_DFT=storedE,DFT_relative=abs(E(refs[0])-storedE)/abs(storedE),floor=floor,stored_floor=1.4047380541667498e-8,floor_factor=floor/1.4047380541667498e-8,ratios=rows)
    comparator['passed']=comparator['Q_relative']<=.01 and comparator['DFT_relative']<=1e-6 and 1/1.5<=comparator['floor_factor']<=1.5 and all(r['passed'] for r in rows)
    t=traces[0][:,0].real*TIME;y=traces[0][:,1].real[:,None];raw=integral(t,y,F,sign=1)[0];scale=E(refs[0])/raw
    meta=dict(case=3,comparator=comparator,frequency_hz=F,alpha0_per_s=ALPHA,source_end_s=refs[0]['source_end_meep']*TIME,solver_dt_s=float(np.median(np.diff(t))),h=H,floor=floor,g_ref=[g.real,g.imag],trace_scale=[scale.real,scale.imag],reference_native=refs,stops=[],job=os.environ['JOB_ID'],**VERSIONS)
    data=dict(t=t,y=y)
    for tag,tr in zip(('plus','minus'),traces[1:]):data[tag]=tr[:,1].real[:,None];data[tag+'_t']=tr[:,0].real*TIME
    np.savez(a.out/'reference.npz',**data,**VERSIONS);write(a.out/'comparator.json',comparator);write(a.out/'meta.json',meta)
    if not comparator['passed']:
        write(a.out/'stopped.json',dict(reason='comparator check',comparator=comparator,**VERSIONS));return
    for rule,settings in [('fields',(1e-3,1e-6,1e-9)),('dft',(1e-6,1e-8,1e-11))]:
        for setting in settings:
            rr=[]
            for tag,theta in [('plus',.5+H),('minus',.5-H)]:
                r,tr=run(a.out,f'{rule}_{setting:g}_{tag}',theta,rule,setting);rr.append(r)
            T=min(r['forward_end_meep'] for r in rr)*TIME;gs=(E(rr[0])-E(rr[1]))/(2*H)
            meta['stops'].append(dict(criterion=f'{rule} {setting:g}',event=dict(time_s=T,index=int(np.searchsorted(t,T)),watched=None,reference=None,ratio=None),self_stopped_gradient=gs,self_epsilon_g=float(abs(gs-g)/abs(g)),delta_T_s=abs(rr[0]['forward_end_meep']-rr[1]['forward_end_meep'])*TIME,native_runs=rr))
            write(a.out/'meta.json',meta)
    meta['peak_memory_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;write(a.out/'meta.json',meta)


if __name__=='__main__':main()
