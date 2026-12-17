"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
import numpy as np
from scipy import signal

from _paths import source_checkout
REPO=source_checkout()
C0=299792458.; EPS0=8.8541878128e-12; EPS=2.2


def load_maker():
    path=Path(__file__).with_name('make_openems_reference.py')
    spec=importlib.util.spec_from_file_location('srg_patch_maker',path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod


def capture(fdtd, sim_path, *, threads):
    """Simulation input or post-processing routine."""
    path=Path(sim_path).resolve();path.mkdir(parents=True,exist_ok=True)
    log=path/'_openems_stdout.log'
    saved_out,saved_err=os.dup(1),os.dup(2)
    read_fd,write_fd=os.pipe()
    def reader():
        with log.open('wb') as f:
            while True:
                data=os.read(read_fd,65536)
                if not data: break
                f.write(data);f.flush();os.write(saved_out,data)
        os.close(read_fd)
    t=threading.Thread(target=reader);t.start()
    sys.stdout.flush();sys.stderr.flush();cwd=os.getcwd()
    try:
        os.dup2(write_fd,1);os.dup2(write_fd,2);os.close(write_fd)
        fdtd.Run(str(path),cleanup=True,verbose=1,numThreads=threads)
    finally:
        os.chdir(cwd)
        sys.stdout.flush();sys.stderr.flush()
        os.dup2(saved_out,1);os.dup2(saved_err,2)
        t.join();os.close(saved_out);os.close(saved_err)
    return log.read_text()


def write(path, rec):
    path.write_text(json.dumps(rec,indent=2,allow_nan=False,default=lambda a:np.asarray(a).tolist())+'\n')


def tutorial(maker,out,threads):
    image=maker._tutorial_source_in_image()
    refusal=maker._tutorial_source_refusal(image)
    if refusal: raise RuntimeError(refusal)
    if not maker._copy_proof_a()['matches']: raise RuntimeError('tutorial builder source differs')
    record,meta=maker._run_stage_a(sim_root=str(out/'tutorial'),threads=threads,sf=maker._gate.load_spectral_features())
    res=record['resonance']
    check=maker.stage_a_gate_verdict(res['refined_f_ghz']*1e9,res['depth_db'])
    result={'documented':maker.STAGE_A_DOCUMENTED,'reproduction':record,'meta':meta,'agreement':check}
    write(out/'tutorial.json',result);print(json.dumps(check),flush=True)
    if not check['passed']: raise RuntimeError('official openEMS tutorial resonance not reproduced')
    if np.max(np.asarray(record['s11_mag']))>1.001:
        raise RuntimeError('tutorial passivity exceeds |S11|=1.001')
    return meta['openems']


def build(q,nrts,theta=0.0,end=1e-10):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    fdtd=openEMS(NrTS=nrts,EndCriteria=end)
    fdtd.SetGaussExcite(8e9,4e9)
    fdtd.SetBoundaryCond(['PEC']*6)
    csx=ContinuousStructure();fdtd.SetCSX(csx)
    mesh=csx.GetGrid();mesh.SetDeltaUnit(1e-3)
    for axis,length in zip('xyz',(24,23,10)):
        lines=np.linspace(0,length,round(length/.5)+1)
        mesh.AddLine(axis,lines)
    # E4 loss is defined at 9.5 GHz, not at TM110.
    sigma=2*np.pi*9.5e9*EPS0*EPS/q
    fill=csx.AddMaterial('fill',epsilon=float(EPS*np.exp(theta)),kappa=sigma)
    fill.AddBox([0,0,0],[24,23,10],priority=0)
    port=fdtd.AddLumpedPort(1,50,[6,7.5,0],[6,7.5,1.5],'z',excite=1,priority=5)
    for axis,points in zip('xyz',([6],[7.5],[0,1.5])):
        lines=np.asarray(mesh.GetLines(axis))
        if any(not np.any(np.isclose(lines,p,rtol=0,atol=1e-12)) for p in points):
            raise RuntimeError('port endpoint off mesh')
    return fdtd,port


def cavity(q,out,maker,threads,version,excited_bin_guard=False):
    smoke,_=build(q,200)
    log=capture(smoke,str(out/f'q{q}_smoke'),threads=threads)
    maker._gate._scan_stdout_for_bad_patterns(log,f'q{q}_smoke')
    simdir=out/f'q{q}_long';fdtd,port=build(q,2000000)
    start=time.monotonic();log=capture(fdtd,str(simdir),threads=threads);wall=time.monotonic()-start
    maker._gate._scan_stdout_for_bad_patterns(log,f'q{q}',check_truncation=True)
    if maker._gate._log_indicates_truncation(log): raise RuntimeError('long record reached step cap')
    freqs=np.linspace(5.5e9,10.5e9,251)
    port.CalcPort(str(simdir),freqs)
    maker._gate._check_excitation_and_trace(port,str(simdir),f'q{q}')
    u=np.asarray(port.ut_tot);i=np.asarray(port.it_tot)
    tu=np.asarray(port.u_time);ti=np.asarray(port.i_time)
    s11=np.asarray(port.uf_ref/port.uf_inc)
    if not all(np.all(np.isfinite(v)) for v in (u,i,tu,ti,s11)):
        raise RuntimeError('nonfinite port record')
    energy=u*u/50+50*np.interp(tu,ti,i)**2
    if energy.max()<=0: raise RuntimeError('zero port energy')
    late=tu>=tu[-1]-2e-9
    end_ratio=float(energy[late].max()/energy.max())
    end_db=10*np.log10(max(end_ratio,np.finfo(float).tiny))
    cf=C0/(2*np.sqrt(EPS))*np.sqrt((1/.024)**2+(1/.023)**2)
    # Resonance from a late voltage ringdown; no rfx pole identification.
    keep=tu>=2e-9
    uv=u[keep];dt=float(np.median(np.diff(tu)))
    nfft=2**int(np.ceil(np.log2(max(8*uv.size,16))))
    spec=abs(np.fft.rfft(uv*signal.windows.hann(uv.size),n=nfft))
    f=np.fft.rfftfreq(nfft,dt)
    band=np.flatnonzero((f>.95*cf)&(f<1.05*cf))
    k=band[np.argmax(spec[band])]
    if k in (band[0],band[-1]): raise RuntimeError('TM110 peak at search boundary')
    y=np.log(np.maximum(spec[k-1:k+2],np.finfo(float).tiny))
    offset=.5*(y[0]-y[2])/(y[0]-2*y[1]+y[2])
    resonance=(k+offset)*(f[1]-f[0])
    rec={'q_d':q,'openems':version,'numpy_version':np.__version__,'wall_s':wall,
         'closed_form_TM110_hz':cf,'openems_TM110_hz':float(resonance),
         'resonance_method':'Hann-windowed post-2ns port voltage FFT, 8x padding, log-parabolic peak',
         'frequency_grid_hz':float(f[1]-f[0]),'end_port_energy_db':float(end_db),
         'end_port_energy_window_s':2e-9,'max_abs_s11':float(abs(s11).max()),
         'solver_run':maker._solver_run_summary(log,wall),'record_path':str(simdir/'port_record.npz'),
         'incident_power_threshold_db':-20 if excited_bin_guard else None,
         'excited_bin_count':int(np.sum(np.asarray(port.P_inc)>=.01*np.max(port.P_inc))),
         'max_abs_s11_excited':float(abs(s11[np.asarray(port.P_inc)>=.01*np.max(port.P_inc)]).max()),
         'raw_voltage_files':port.U_filenames,'raw_current_files':port.I_filenames,
         'peak_memory_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    np.savez(simdir/'port_record.npz',u_time=tu,i_time=ti,voltage=u,current=i,freqs_hz=freqs,s11=s11,incident_power=np.asarray(port.P_inc),
             openems_version=version['version'],numpy_version=np.__version__,q_d=q)
    write(out/f'q{q}.json',rec);print(json.dumps(rec),flush=True)
    if rec['max_abs_s11_excited' if excited_bin_guard else 'max_abs_s11']>1.001: raise RuntimeError('cavity passivity exceeds |S11|=1.001')
    if end_db>-80: raise RuntimeError('port energy has not reached -80 dB')
    return rec


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=8);p.add_argument('--openems-checkout',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if not os.environ.get('RFX_OPENEMS_COMMIT'): raise RuntimeError('source-built image has no openEMS commit stamp')
    maker=load_maker();maker._gate._run_openems_capturing_stdout=capture
    print('openEMS build',os.environ['RFX_OPENEMS_COMMIT'],'numpy',np.__version__,flush=True)
    version=tutorial(maker,a.out,a.threads)
    results={'openems':version,'build_commit':os.environ['RFX_OPENEMS_COMMIT'],'boards':[]}
    for q in (300,1000):
        results['boards'].append(cavity(q,a.out,maker,a.threads,version))
        write(a.out/'xo_reference.json',results)


if __name__=='__main__': main()
