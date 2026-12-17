'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import os

import json,csv,math,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
p=argparse.ArgumentParser()
p.add_argument('--inputs',type=Path,required=True)
a=p.parse_args()
OUT=a.inputs
PARAMS=['ln_eps_r','ln_sigma']
NAMES=['V_port','I','ez_far_antinode','ez_mid_centre','hy_corner']

def unpack(x):
    if isinstance(x,dict):
        if set(x)=={'real','imag'}:return complex(x['real'],x['imag'])
        return {k:unpack(v) for k,v in x.items()}
    if isinstance(x,list):return [unpack(v) for v in x]
    return x
def read(path):return unpack(json.loads(path.read_text()))
def array(x):return np.asarray(x)
def rel(x,y):return float(abs(x-y)/abs(y)) if abs(y)>0 else math.nan
def csvwrite(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fmt(x):return f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x)
def table(rows,cols):
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']+
                    ['| '+' | '.join(fmt(r[c]) for c in cols)+' |' for r in rows])

def main():
    poles=[];residues=[];grad=[];amplitudes=[];compact=[];refs={};ratios=[]
    for b in (1,2):
        ref=read(OUT/f'board_{b}_reference.json');refs[b]=ref
        for k,param in enumerate(PARAMS):
            poles.append(dict(board=b,steps=ref['window_stop'],T_ns='',method='reference_P+F',parameter=param,
                f_hz=ref['f_hz'],alpha_per_s=ref['alpha_per_s'],df_dtheta=ref['df_dtheta'][k],
                dalpha_dtheta=ref['dalpha_dtheta'][k],f_relative_error=0,alpha_relative_error=0,
                df_relative_error=0,dalpha_relative_error=0,value_error_db='',n_poles=ref['n_poles']))
        for path in sorted(OUT.glob(f'board_{b}_rung_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[1])):
            row=read(path);n=row['steps'];T=row['T_ns']
            gr=array(ref['plain_gradient'])[:,0];sr=ref['plain_s11'][0]
            for method,m in row['methods'].items():
                g=array(m['gradient'])[:,0];ge=array(m['early_gradient'])[:,0]
                value_error=float(abs(20*np.log10(abs(m['s11'][0])/abs(sr))))
                for k,param in enumerate(PARAMS):
                    poles.append(dict(board=b,steps=n,T_ns=T,method=method,parameter=param,
                       f_hz=m['f_hz'],alpha_per_s=m['alpha_per_s'],df_dtheta=m['df_dtheta'][k],
                       dalpha_dtheta=m['dalpha_dtheta'][k],f_relative_error=rel(m['f_hz'],ref['f_hz']),
                       alpha_relative_error=rel(m['alpha_per_s'],ref['alpha_per_s']),
                       df_relative_error=rel(m['df_dtheta'][k],ref['df_dtheta'][k]),
                       dalpha_relative_error=rel(m['dalpha_dtheta'][k],ref['dalpha_dtheta'][k]),
                       value_error_db=value_error,n_poles=m['n_poles']))
                    error=rel(g[k],gr[k]);wv=m['witness'][k]['value']
                    grad.append(dict(board=b,steps=n,T_ns=T,method=method,parameter=param,
                       gradient_real=g[k].real,gradient_imag=g[k].imag,
                       reference_real=gr[k].real,reference_imag=gr[k].imag,
                       relative_error=error,witness=wv,witness_over_relative_error=wv/error,
                       absolute_difference_ratio=float(abs(g[k]-ge[k])/abs(g[k]-gr[k])),
                       witness_judged=m['witness'][k]['judged'],bin_index=row['bin_index'],bin_hz=row['bin_hz']))
                    for c,name in enumerate(NAMES[:len(m['amplitude'])]):
                        dr=m['dresidue_at_sample0'][k][c];dref=ref['dresidue_at_sample0'][k][c]
                        residues.append(dict(board=b,steps=n,T_ns=T,method=method,parameter=param,channel=name,
                           derivative_real=dr.real,derivative_imag=dr.imag,
                           reference_real=dref.real,reference_imag=dref.imag,relative_error=rel(dr,dref),
                           window_start=m['window_start']))
                amp=array(m['amplitude']);ampr=array(ref['amplitude'])
                if len(amp)==5:
                    for pc in range(2):
                        for fc in range(2,5):
                            ratios.append(dict(board=str(b),steps=n,T_ns=T,port=NAMES[pc],field=NAMES[fc],
                                               ratio=amp[pc]/amp[fc]))
                for c,name in enumerate(NAMES[:len(amp)]):
                    amplitudes.append(dict(board=str(b),steps=n,T_ns=T,method=method,channel=name,
                       amplitude_over_rms=amp[c],reference_amplitude_over_rms=ampr[c],
                       max_port_over_max_field=amp[:2].max()/amp[2:].max() if len(amp)>2 else '',
                       window_start=m['window_start'],window_stop=m['window_stop']))
            p=row['stored_product'];g=array(p['gradient']);ge=array(p['early_gradient'])
            for k,param in enumerate(PARAMS):
                err=rel(g[k],gr[k]);wv=abs(g[k]-ge[k])/abs(g[k])
                grad.append(dict(board=b,steps=n,T_ns=T,method='stored_product_float32',parameter=param,
                     gradient_real=g[k].real,gradient_imag=g[k].imag,reference_real=gr[k].real,
                     reference_imag=gr[k].imag,relative_error=err,witness=wv,
                     witness_over_relative_error=wv/err,absolute_difference_ratio=abs(g[k]-ge[k])/abs(g[k]-gr[k]),
                     witness_judged='',bin_index=row['bin_index'],bin_hz=row['bin_hz']))
    for r in (read(OUT/'d_observability.json')['rows'] if (OUT/'d_observability.json').exists() else []):
        amp=r['methods']['P+F']['amplitude']
        for pc in range(4):
            for fc in range(4,7):
                ratios.append(dict(board='D_'+r['checkpoint'],steps=456490,T_ns='',
                    port=r['channel_names'][pc],field=r['channel_names'][fc],ratio=amp[pc]/amp[fc]))
        for method,m in r['methods'].items():
            for c,name in enumerate(r['channel_names'][:len(m['amplitude'])]):
                amplitudes.append(dict(board='D_'+r['checkpoint'],steps=456490,T_ns='',method=method,channel=name,
                    amplitude_over_rms=m['amplitude'][c],reference_amplitude_over_rms='',
                    max_port_over_max_field=r['max_port_over_max_field'] if method=='P+F' else '',
                    window_start=r['window_steps'][0],window_stop=r['window_steps'][1]))
    csvwrite('poles_and_derivatives.csv',poles);csvwrite('residue_derivatives.csv',residues)
    csvwrite('gradients_and_witness.csv',grad);csvwrite('channel_observability.csv',amplitudes)
    csvwrite('port_field_ratios.csv',ratios)

if __name__=='__main__':main()
