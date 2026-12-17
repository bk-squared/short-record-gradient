"""Formula-only Round 28 predictions; fixed fitted residues/background, no verdict."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
out=Path(__file__).resolve().parent
def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    root = parser.parse_args().results_root
    frozen=json.loads((out/'frozen_r27.json').read_text())
    def zc(x):return complex(x['re'],x['im'])
    (root/'predictions').mkdir(exist_ok=True)
    rows=[]
    for arm in ['A1','A1.5','A2','A3','B']:
     folder=root/('arm_'+arm);design=json.loads((folder/'final_design.json').read_text());truth=json.loads((folder/'mesh_500/final_truth.json').read_text())
     alpha=truth['alpha_mean_per_s'];r=np.array([zc(x) for x in truth['residues']]);b0=zc(truth['background_b0']);b1=zc(truth['background_b1']);T=design['T_s'];wfc=2*np.pi*frozen['fc_hz'];bins=2*np.pi*np.array(frozen['bins_float32_hz'])
     def response(x,w,short=True):
      wc=wfc+x[0]*2*alpha;delta=x[1]*alpha;offset=np.asarray(w)-wc
      denom=alpha+1j*(offset[...,None]-delta*np.array([-1,1]))
      return np.sum(r*(1-np.exp(-denom*T) if short else 1)/denom,axis=-1)+b0+b1*offset
     def objective(x):return float(-np.sum(np.log(np.abs(response(x,bins))**2)))
     opt=minimize(objective,[0.,1.4],method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-12))
     cs=np.linspace(-4,4,161);ds=np.linspace(.02,5,250)
     grid=np.array([[objective([c,d]) for d in ds] for c in cs]);local=[]
     for i in range(len(cs)):
      for j in range(len(ds)):
       if grid[i,j]<=np.min(grid[max(0,i-1):min(len(cs),i+2),max(0,j-1):min(len(ds),j+2)]):
        local.append(dict(centre_linewidths=float(cs[i]),delta_over_alpha=float(ds[j]),J=float(grid[i,j]),boundary=bool(i in [0,len(cs)-1] or j in [0,len(ds)-1])))
     sweep=wfc+np.linspace(-6*alpha,6*alpha,24001);pw=np.abs(response(opt.x,sweep,False))**2
     dip=float(10*np.log10(abs(response(opt.x,wfc,False))**2/max(pw)))
     row=dict(arm=arm,T_s=T,steps=design['steps'],alpha_arm_per_s=alpha,poles=truth['poles'],residues=truth['residues'],background_b0=truth['background_b0'],background_b1=truth['background_b1'],
      background_formula='b0+b1*(omega-omega_c); fitted coefficients fixed, pole terms alone windowed',
      frozen_bins_float32_hz=frozen['bins_float32_hz'],minimizer_start=[0.,1.4],minimizer_centre_linewidths=float(opt.x[0]),minimizer_delta_over_alpha=float(opt.x[1]),minimizer_J=float(opt.fun),minimizer_success=bool(opt.success),minimizer_message=str(opt.message),xatol=1e-7,
      centre_coordinate_definition='(omega_c-2*pi*f_c)/(2*alpha_arm)',all_grid_local_minima=local,grid_shape=list(grid.shape),grid_step=[.05,.02],grid_centre_bounds=[-4,4],grid_delta_bounds=[.02,5],
      predicted_true_centre_dip_db=dip,measured_delta_over_alpha=truth['delta_over_alpha'],measured_delta_over_frozen_alpha=truth['delta_per_s']/frozen['alpha_q_per_s'],
      measured_centre_minus_fc_linewidths=(truth['centre_hz']-frozen['fc_hz'])/(2*frozen['HWHM_q_hz']),declared_centre_prediction_linewidths=.05,declared_centre_falsifier_linewidths=.1,
      declared_delta_over_alpha=dict(A1=2.571,**{'A1.5':1.834},A2=1.506,A3=1.359,B=1.334)[arm])
     rows.append(row);np.savez(root/'predictions'/('prediction_grid_'+arm+'.npz'),centre_linewidths=cs,delta_over_alpha=ds,J=grid)
    b=rows[-1]
    for row in rows:
     pred=row['minimizer_delta_over_alpha']-b['minimizer_delta_over_alpha'];meas=row['measured_delta_over_alpha']-b['measured_delta_over_alpha']
     row.update(predicted_A_minus_B=pred,measured_A_minus_B=meas,declared_band=max(.03,.3*abs(pred)),declared_A3_null_limit=.055 if row['arm']=='A3' else None)
    (root/'predictions.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('')


if __name__ == "__main__":
    main()
