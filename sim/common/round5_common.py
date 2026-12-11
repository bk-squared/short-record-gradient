"""Round 5 fixed analysis rules, shared by independent solver routes.

Time is always measured from record start. No fitted residues enter L(T).
Saved-record numerical floor: full-reference FD versus its 90%-duration
prefix, bounded below by floating-point summation/cancellation conditioning.
The native Meep floor instead compares decay_by 1e-11 versus 1e-13.
These rules are fixed before generating Round 5 ladder numbers.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import csv,json
from pathlib import Path
import numpy as np
RUNGS=(1,1.5,2,3,4,5,6,7,8)


def write(path,record):
 Path(path).write_text(json.dumps(record,indent=2,allow_nan=False,default=lambda x:np.asarray(x).tolist())+'\n')

def csvwrite(path,rows):
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def dft(t,y,freqs,T=None,sign=-1):
 t=np.asarray(t,float);y=np.asarray(y);freqs=np.atleast_1d(freqs)
 keep=np.ones(len(t),bool) if T is None else t<=T
 tt=t[keep];yy=y[keep];dt=float(np.median(np.diff(t)))
 result=np.zeros(len(freqs),complex)
 for start in range(0,len(tt),4096):
  result+=np.exp(sign*2j*np.pi*freqs[:,None]*tt[None,start:start+4096])@yy[start:start+4096]
 return dt*result

def law_row(q,T,tau,derivative,reference,floor,**extra):
 measured=float(abs(derivative-reference)/abs(reference));L=float((1+T/tau)*np.exp(-T/tau))
 return dict(q_d=q,T_s=T,tau_s=tau,tau_multiple=T/tau,measured=measured,L=L,ratio=measured/L,floor=float(floor),counts=bool(measured>=10*floor),within_bar=bool(.9<=measured/L<=1.1),d_re=float(np.real(derivative)),d_im=float(np.imag(derivative)),**extra)

def roundoff_floor(plus,minus,h,derivative):
 return float(64*np.finfo(float).eps*(abs(plus)+abs(minus))/(2*h*abs(derivative)))
