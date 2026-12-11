"""X-M stage 1 only: cavity calibration, reference adjoints and reference FD h sweep.

Units: millimetres, time unit 1 mm/c. PEC walls are Meep's default metal
boundaries (no k_point and no PML); Ez is the 2-D TMz polarization.
Uniform eps=2.2 calibrations at r=2 and 2r=4 precede the design reference.
The r=2 reference is used only if that r-to-2r frequency shift is <0.5%.
The design block is 12x11 mm at the centre, endpoints eps=2.2 and 3.0,
all weights tied to theta=0.5. This interior baseline permits central FD.
The cavity outside the design block remains eps=2.2. Harminv determines the
actual design-reference resonance; the uniform closed form is not imposed on it.
Hand-ported checks: finite/nonzero fields, passive material, late point-monitor
energy <1e-8 peak in the default-decay reference, resolution shift <0.5%.
Not ported: rfx realized-wall probes, Yee-stagger and wire DFT identity, CFL,
mesh-quality, material-dispatch, reciprocity/power-budget and AD-memory checks.
No truncated-time OptimizationProblem runs, ladder comparisons or verdicts.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import inspect
import json
from pathlib import Path
import resource
import time
import numpy as np
from autograd import numpy as npa
import meep as mp
import meep.adjoint as mpa

C0=299792458.; UNIT=1e-3; EPS=2.2
SIZE=mp.Vector3(24,23)
SRC=mp.Vector3(-6,-4)
MON=mp.Vector3(5,3)
BLOCK=mp.Vector3(12,11)
H_VALUES=(1e-2,3e-3,1e-3,3e-4,1e-4)
VERSIONS={'meep_version':mp.__version__,'numpy_version':np.__version__}


def write(path, rec):
    path.write_text(json.dumps(dict(VERSIONS,**rec),indent=2,allow_nan=False)+'\n')


def analytic(): return C0/(2*np.sqrt(EPS))*np.sqrt((1/.024)**2+(1/.023)**2)


def build(q,res,theta=None):
    f=analytic()*UNIT/C0
    cond=2*np.pi*f/q
    med=mp.Medium(epsilon=EPS,D_conductivity=cond)
    grid=region=None; geometry=[]
    if theta is not None:
        grid=mp.MaterialGrid(mp.Vector3(13,12),med,
             mp.Medium(epsilon=3.0,D_conductivity=cond),grid_type='U_MEAN',do_averaging=False)
        region=mpa.DesignRegion(grid,volume=mp.Volume(center=mp.Vector3(),size=BLOCK))
        geometry=[mp.Block(center=region.center,size=region.size,material=grid)]
        grid.update_weights(np.full(13*12,theta))
    sim=mp.Simulation(cell_size=SIZE,resolution=res,default_material=med,geometry=geometry,
          sources=[mp.Source(mp.GaussianSource(f, fwidth=.3*f),component=mp.Ez,center=SRC)],
          eps_averaging=False,dimensions=2)
    return sim,region


def identify(q,res,theta=None):
    start=time.monotonic();sim,_=build(q,res,theta)
    f=analytic()*UNIT/C0
    har=mp.Harminv(mp.Ez,MON,f,.35*f)
    tau=q/(np.pi*f)
    sim.run(mp.after_sources(har),until_after_sources=4*tau)
    modes=[m for m in har.modes if m.freq>0 and m.decay<0]
    if not modes: raise RuntimeError('Harminv found no passive cavity pole')
    mode=min(modes,key=lambda m:abs(m.freq-f))
    rec={'q_d':q,'resolution_per_mm':res,'theta':theta,'closed_form_hz':analytic(),
         'harminv_hz':mode.freq*C0/UNIT,'harminv_Q':mode.Q,
         'decay_per_meep_time':mode.decay,'tau_meep_time':-1/(2*np.pi*mode.decay),
         'tau_s':-UNIT/(2*np.pi*mode.decay*C0),'wall_s':time.monotonic()-start}
    sim.reset_meep();return rec


def objective(q,res,freq,theta,gradient=False):
    start=time.monotonic();sim,region=build(q,res,theta)
    samples=[]
    def sample(s): samples.append((s.meep_time(),abs(s.get_field_point(mp.Ez,MON))**2))
    field=mpa.FourierFields(sim,mp.Volume(center=MON,size=mp.Vector3()),mp.Ez)
    opt=mpa.OptimizationProblem(simulation=sim,objective_functions=lambda e:npa.sum(npa.abs(e)**2),
          objective_arguments=[field],design_regions=[region],frequencies=[freq],
          decay_by=1e-11,step_funcs=[mp.at_every(1,sample)])
    val,_=opt([np.full(13*12,theta)],need_gradient=False)
    e=np.asarray(samples,float)
    if len(e)<2 or not np.all(np.isfinite(e)) or e[:,1].max()<=0:
        raise RuntimeError('nonfinite/empty/unexcited reference monitor')
    # A window spanning several TM110 cycles avoids mistaking an instantaneous zero for decay.
    late=e[e[:,0]>=e[-1,0]-max(5/freq,1),1]
    decay=float(late.max()/e[:,1].max())
    rec={'theta':theta,'J':float(np.asarray(val).squeeze()),'forward_end_meep_time':float(e[-1,0]),
         'late_monitor_energy_over_peak':decay}
    if gradient:
        if decay>=1e-8: raise RuntimeError(f'reference point-monitor decay gate: {decay}')
        _,g=opt(need_value=False,need_gradient=True)
        rec['gradient_sum']=float(np.asarray(g).sum())
    rec['wall_s']=time.monotonic()-start
    sim.reset_meep();return rec,e


def source_audit(out):
    source=inspect.getsourcefile(mpa.OptimizationProblem)
    lines=Path(source).read_text().splitlines()
    signature=str(inspect.signature(mpa.OptimizationProblem))
    for arg in ('decay_by','minimum_run_time','maximum_run_time'):
        if arg not in signature: raise RuntimeError(f'missing runtime argument {arg}')
    records=[]
    for name in ('forward_run','adjoint_run'):
        method=getattr(mpa.OptimizationProblem,name)
        body,line=inspect.getsourcelines(method)
        text=''.join(body)
        for arg in ('decay_by','minimum_run_time','maximum_run_time'):
            if arg not in text: raise RuntimeError(f'{name} does not use {arg}')
        records.append({'method':name,'file':source,'line':line,'source':text})
    write(out/'runtime_arguments.json',{'signature':signature,'methods':records})
    print(json.dumps({'runtime_arguments':records}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);print(VERSIONS,flush=True);source_audit(a.out)
    results={'calibration':[],'boards':[],'h_values':H_VALUES,'theta_definition':'shared MaterialGrid weight, baseline 0.5'}
    for q in (300,1000):
        pair=[identify(q,r) for r in (2,4)]
        shift=abs(pair[0]['harminv_hz']/pair[1]['harminv_hz']-1)
        results['calibration'].append({'q_d':q,'runs':pair,'r_vs_2r_shift':shift})
        write(a.out/'xm_reference.json',results)
        if shift>=.005: raise RuntimeError(f'resolution shift {shift} >= 0.5%')
        refpole=identify(q,2,.5)
        board={'q_d':q,'resolution_per_mm':2,'reference_pole':refpole,'objectives':{}}
        results['boards'].append(board)
        f=refpole['harminv_hz']*UNIT/C0
        alpha=1/refpole['tau_meep_time']
        for label,freq in (('res',f),('off',f+10*alpha/(2*np.pi))):
            ref,trace=objective(q,2,freq,.5,True)
            np.savez(a.out/f'q{q}_{label}_reference_trace.npz',**VERSIONS,time_meep=trace[:,0],monitor_energy=trace[:,1])
            rows=[];board['objectives'][label]={'frequency_hz':freq*C0/UNIT,'reference':ref,'h_sweep':rows}
            write(a.out/'xm_reference.json',results)
            for h in H_VALUES:
                plus,_=objective(q,2,freq,.5+h);minus,_=objective(q,2,freq,.5-h)
                fd=(plus['J']-minus['J'])/(2*h)
                rows.append({'h':h,'J_plus':plus['J'],'J_minus':minus['J'],'FD':fd,
                             'relative_to_reference_adjoint':abs(fd-ref['gradient_sum'])/abs(ref['gradient_sum'])})
                write(a.out/'xm_reference.json',results);print(q,label,rows[-1],flush=True)
    results['peak_memory_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    write(a.out/'xm_reference.json',results)


if __name__=='__main__': main()
