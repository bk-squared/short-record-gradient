"""Measurement S: one fixed causal one-period RMS stop rule, no fitted modes.

Envelope = sqrt(trailing mean(V_observed**2, ceil(1/(f_feature*dt)))).
Only windows entirely after source end enter the post-source peak/crossing.
T40 is first record end after that peak at envelope/peak <= .01.
Exact per-step search; envelope CSV sampled every period plus peak and crossing
neighbors. DFT is rectangular, negative frequency sign, E/H half-step correction,
with the reference's wire quotient or two-drive power-wave matrix normalization.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['s11-analyse-input-1', 's11-analyse-record-1', 's11-analyse-record-2'])
import argparse,csv,json,time,resource,hashlib,subprocess
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
HERE=Path(__file__).resolve().parent
ROOT=Path.home()/_public_input('s11-analyse-input-1')


def write(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def dft(y,dy,dt,f,stops):
 z=np.concatenate((y,dy),axis=1);ncol=y.shape[1];answers={n:np.zeros((len(f),z.shape[1]),complex) for n in stops}
 # Block both dimensions: bounded RAM even for the 4.4M-step cavity reference.
 for fi in range(0,len(f),32):
  ff=f[fi:fi+32];acc=np.zeros((len(ff),z.shape[1]),complex);prev=0
  for stop in sorted(stops):
   for lo in range(prev,stop,16384):
    hi=min(stop,lo+16384);ph=np.exp(-2j*np.pi*ff[:,None]*(np.arange(lo,hi)*dt))
    acc+=ph@z[lo:hi]*dt
   answers[stop][fi:fi+len(ff)]=acc;prev=stop
  print('DFT bins',fi+len(ff),'/',len(f),flush=True)
 return {n:(a[:,:ncol],a[:,ncol:]) for n,a in answers.items()}

def wire(c,g,f,dt):
 v=c[:,0];i=c[:,1]*50*np.exp(1j*np.pi*f*dt);dv=g[:,0];di=g[:,1]*50*np.exp(1j*np.pi*f*dt)
 a=v+i;b=v-i;return b/a,((dv-di)*a-b*(dv+di))/a**2

def msl(c,g,f,dt,z0,scales):
 # Trace columns per drive are V0,V1,I0,I1, flattened drive-major.
 c=c.reshape(-1,2,4);g=g.reshape(-1,2,4);z=np.asarray(z0)[None,None,:];sc=np.asarray(scales)[None,None,:]
 v,i=c[:,:,:2],c[:,:,2:]*np.exp(1j*np.pi*f*dt)[:,None,None]
 dv,di=g[:,:,:2],g[:,:,2:]*np.exp(1j*np.pi*f*dt)[:,None,None]
 A=(.5*(v+z*i)*sc).transpose(0,2,1);B=(.5*(v-z*i)*sc).transpose(0,2,1)
 dA=(.5*(dv+z*di)*sc).transpose(0,2,1);dB=(.5*(dv-z*di)*sc).transpose(0,2,1)
 inv=np.linalg.inv(A);S=B@inv;dS=(dB-S@dA)@inv
 return S[:,1,0],dS[:,1,0]

def envelope(v,dt,f,se,out,name):
 w=int(np.ceil(1/(f*dt)));amp=np.sqrt(np.maximum(lfilter(np.ones(w)/w,[1.],v*v),0))
 first=int(np.ceil(se/dt))+w-1;peak=first+int(np.argmax(amp[first:]));threshold=amp[peak]*.01
 hits=np.flatnonzero(amp[peak:]<=threshold)
 if not len(hits):raise RuntimeError(name+': no T40 crossing in stored reference')
 k=peak+int(hits[0]);n=k+1
 db=20*np.log10(np.maximum(amp/amp[peak],1e-150))
 ii=np.unique(np.r_[np.arange(first,len(v),w),first,peak,k-1,k,k+1,len(v)-1]);ii=ii[ii<len(v)]
 csvwrite(out/f'envelope_{name}.csv',[dict(t_s=(int(j)+1)*dt,t_ns=(int(j)+1)*dt*1e9,envelope_db=float(db[j]),sample_index=int(j),is_T40=bool(j==k)) for j in ii])
 meta=dict(window_samples=w,window_s=w*dt,source_end_s=se,first_eligible_record_end_s=(first+1)*dt,peak_record_end_s=(peak+1)*dt,peak_amplitude=float(amp[peak]),T40_steps=n,T40_s=n*dt,at_crossing_db=float(db[k]),previous_db=float(db[k-1]),saved_envelope_sampling='every window_samples, plus peak, crossing neighbors and last sample; T40 search on every sample')
 assert db[k]<=-40 and db[k-1]>-40
 return n,meta

def inputs(name,capture):
 if name=='C':
  folder=ROOT/_public_input('s11-analyse-record-1');plan=json.loads((folder/'plan.json').read_text());z=np.load(folder/'reference.npz')
  y=z['y'][:,:2];dy=z['dy0'][:,:2];f=np.loadtxt(folder/'bins_hz.txt');dt=plan['dt'];feature=plan['identification']['selected']['f_hz'];tau=plan['tau_s'];pulse=plan['pulse'];se=pulse['t0_s']+pulse['cutoff']*pulse['tau_s']
  return y,dy,dt,f,feature,tau,se,wire,z['accumulator_s0'],z['accumulator_g0'],str(folder/'reference.npz'),y[:,0]
 if name=='P':
  folder=ROOT/_public_input('s11-analyse-record-2');z=np.load(folder/'reference_broad.npz');meta=json.loads((folder/'reference_broad.json').read_text());geo=meta['geometry'];chs=geo['channels'];col={c['name']:i for i,c in enumerate(chs)}
  # Recover the same float32 grid widths from saved realized Yee coordinates.
  widths={}
  for c in chs:
   if c['name'].startswith('port_'):
    widths[c['name']]=np.float32(2*sum(a-b for a,b in zip(c['realized_location_m'],c['declared_position_m'])))
  dp=[widths['port_ez_cell'+str(i)] for i in range(4)]
  # Hy also carries half a dz offset; subtract that to recover its dx.
  dz=widths['port_ez_cell2']
  def axiswidth(n,axis):
   c=chs[col[n]];return np.float32(2*(c['realized_location_m'][axis]-c['declared_position_m'][axis]))
  dx=np.float32((axiswidth('port_hy_m',0)+axiswidth('port_hy_m_minus_x',0))/2)
  dycell=np.float32((axiswidth('port_hx_m',1)+axiswidth('port_hx_m_minus_y',1))/2)
  def channels(v):
   vv=-sum(v[:,col['port_ez_cell'+str(i)]].astype(float)*float(dp[i]) for i in range(4))
   ii=(v[:,col['port_hy_m']].astype(float)-v[:,col['port_hy_m_minus_x']])*float(dycell)-(v[:,col['port_hx_m']].astype(float)-v[:,col['port_hx_m_minus_y']])*float(dx)
   return np.stack([vv,ii],axis=1)
  y=channels(z['y']);dy=channels(z['dy']);f=z['freqs_hz'];dt=float(z['dt']);bins=json.loads((HERE/'round8_results/g2/frozen_bins.json').read_text())
  return y,dy,dt,f,bins['frequency_hz'],bins['tau_s'],meta['source_end_s'],wire,z['S'],z['g'],str(folder/'reference_broad.npz'),y[:,0]
 folder=capture;z=np.load(folder/'reference_broad.npz');meta=json.loads((folder/'reference_broad.json').read_text());sm=meta['save_metadata'][0];bins=json.loads((HERE/'round8_results/g3/frozen_bins.json').read_text());dt=float(z['dt']);v=z['y'];dv=z['dy'];y=v.transpose(1,0,2).reshape(len(v[0]),8).astype(float);dy=dv.transpose(1,0,2).reshape(len(dv[0]),8).astype(float)
 mapper=lambda c,g,f,dt:msl(c,g,f,dt,sm['z0'],sm['power_scales'])
 return y,dy,dt,z['freqs_hz'],bins['frequency_hz'],bins['tau_s'],meta['source_end_s'],mapper,z['S'],z['g'],str(folder/'reference_broad.npz'),v[0,:,1].astype(float)

def main():
 p=argparse.ArgumentParser();p.add_argument('--structure',choices=['C','P','N'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--capture',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 y,dy,dt,f,feature,tau,se,mapper,storedS,storedg,src,v=inputs(a.structure,a.capture);n,em=envelope(v,dt,feature,se,a.out,a.structure);print(a.structure,'T40',n*dt,'tau',n*dt/tau,flush=True)
 witness=min(int(np.ceil(12*tau/dt)),len(y));cuts={n,len(y),witness};spec=dft(y,dy,dt,f,cuts)
 Sr,gr=mapper(*spec[len(y)],f,dt);St,gt=mapper(*spec[n],f,dt);Sw,gw=mapper(*spec[witness],f,dt)
 k=int(np.argmin(abs(f-feature)));assert abs(f[k]-feature)<1
 db=abs(20*np.log10(abs(St)/abs(Sr)));phase=abs(np.degrees(np.angle(St/Sr)));ge=abs(gt-gr);bandmask=abs(Sr)>10**(-30/20)
 row=dict(structure=a.structure,feature_hz=float(feature),tau_ns=tau*1e9,T40_ns=n*dt*1e9,T40_over_tau=n*dt/tau,feature_magnitude_error_db=float(db[k]),feature_phase_error_deg=float(phase[k]),feature_gradient_relative_error=float(ge[k]/abs(gr[k])),band_max_magnitude_error_db_above_minus30=float(db[bandmask].max()),band_max_gradient_error_normalized=float(ge.max()/abs(gr).max()),band_bins=len(f),band_magnitude_counting_bins=int(bandmask.sum()),feature_reference_magnitude_db=float(20*np.log10(abs(Sr[k]))))
 csvwrite(a.out/f'summary_{a.structure}.csv',[row]);write(a.out/f'method_{a.structure}.json',dict(envelope=em,source=src,dt_s=dt,reference_steps=len(y),reference_ns=len(y)*dt*1e9,feature_bin_index=k,
  reference_reconstruction_max_absolute_S=float(abs(Sr-storedS).max()),reference_reconstruction_gradient_error_band_normalized=float(abs(gr-storedg).max()/abs(storedg).max()),
  feature_reference_reconstruction_relative_gradient=float(abs(gr[k]-storedg[k])/abs(storedg[k])),witness_steps=witness,witness_max_absolute_S=float(abs(Sw-Sr).max()),witness_gradient_error_band_normalized=float(abs(gw-gr).max()/abs(gr).max()),witness_feature_relative_gradient=float(abs(gw[k]-gr[k])/abs(gr[k])),
  analysis_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),numpy_version=np.__version__,wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 rows=[]
 for j in range(len(f)):
  r=dict(f_hz=float(f[j]))
  for label,x in [('S_ref',Sr),('S_T40',St),('dS_ref',gr),('dS_T40',gt)]:r[label+'_re']=float(x[j].real);r[label+'_im']=float(x[j].imag)
  rows.append(r)
 csvwrite(a.out/f'spectra_{a.structure}.csv',rows);print(row,flush=True)
if __name__=='__main__':main()
