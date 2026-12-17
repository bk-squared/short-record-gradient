"""Round 13: direct stored-trace DFT on the TM110 fine grid; no fitting/FDTD."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

if __name__ == "__main__":
    import argparse
    from _paths import DEFAULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s11-analyse-input-1", help="default %(default)s", default=DEFAULTS["s11-analyse-input-1"])
    parser.add_argument("--s11-analyse-record-1", help="default %(default)s", default=DEFAULTS["s11-analyse-record-1"])
    parser.add_argument("--s11-analyse-record-2", help="default %(default)s", default=DEFAULTS["s11-analyse-record-2"])
    parser.parse_args()

import hashlib,json,platform,resource,subprocess,time
from pathlib import Path
import numpy as np

def main():
    import s11_analyse as base
    start=time.monotonic();commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    out=base.ROOT/'fine';out.mkdir(exist_ok=True)
    y,dy,dt,oldf,f0,tau,se,mapper,_,__,src,v=base.inputs('C',None)
    polepath=Path(src).with_name('plan.json');pole=json.loads(polepath.read_text())['identification']['selected']
    halfwidth=pole['decay_per_s']/(2*np.pi)
    f=f0+np.linspace(-10,10,801)*halfwidth
    prior=json.loads((base.ROOT/'port/method_C.json').read_text())
    cuts={'ref':len(y),'T40':prior['envelope']['T40_steps'],'short':int(np.floor(26.3e-9/dt))}
    spectra=base.dft(y,dy,dt,f,set(cuts.values()))
    mapped={label:mapper(*spectra[n],f,dt) for label,n in cuts.items()}
    rows=[]
    for j,freq in enumerate(f):
        row=dict(f_hz=float(freq))
        for label,(s,g) in mapped.items():
            for key,a in [('S_'+label,s),('dS_'+label,g)]:
                row[key+'_re']=float(a[j].real);row[key+'_im']=float(a[j].imag)
        rows.append(row)
    base.csvwrite(out/'spectra_C_fine.csv',rows)
    sr,gr=mapped['ref'];st,gt=mapped['T40']
    db=abs(20*np.log10(abs(st)/abs(sr)));ge=abs(gt-gr)/max(abs(gr))
    result=dict(max_magnitude_error_db=float(max(db)),max_magnitude_error_frequency_hz=float(f[np.argmax(db)]),
        max_gradient_error_band_normalized=float(max(ge)),max_gradient_error_frequency_hz=float(f[np.argmax(ge)]),
        feature_magnitude_error_db=float(db[400]),feature_gradient_relative_error=float(abs((gt[400]-gr[400])/gr[400])))
    base.write(out/'summary.json',result)
    base.write(out/'method.json',dict(source=src,pole_source=str(polepath),f0_hz=f0,alpha_per_s=pole['decay_per_s'],Q=pole['Q'],
        halfwidth_hz=halfwidth,halfwidth_definition='HWHM = alpha/(2*pi) = f0/(2*Q)',grid_points=len(f),grid_start_hz=float(f[0]),grid_end_hz=float(f[-1]),grid_spacing_hz=float(f[1]-f[0]),
        dt_s=dt,source_end_s=se,record_steps=cuts,record_end_ns={k:n*dt*1e9 for k,n in cuts.items()},short_requested_ns=26.3,
        truncation='T40 exact Round 12 sample; short floor(26.3 ns/dt); DFT time index and half-step correction unchanged',
        input_audit_reference='round11_results/input_audit.json',analysis_commit=commit,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),spectral_script_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        python_version=platform.python_version(),numpy_version=np.__version__,wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        new_fdtd=False,new_fit=False,extrapolation=False))
    print(result,flush=True)

if __name__=='__main__':main()
