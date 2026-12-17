"""Evaluate the final square-filter design on three meshes."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Environment variables include R28_OUT, R28_ROOT and R28_ARM.")
    parser.parse_args()

    import sys as _public_sys
    from pathlib import Path as _PublicPath
    _public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
    _public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
    import os,json,gc
    from pathlib import Path
    import jax
    jax.config.update('jax_enable_x64',False)
    import numpy as np
    from r28_tp2_common import write
    from r28_tp2_scene import build
    from r28_tp2_measure import Measures
    from r28_tp2_solve import s21_record
    root=Path(os.environ['R28_ROOT']);out=Path(os.environ['R28_OUT']);arm=os.environ['R28_ARM']
    frozen=json.loads((Path(__file__).with_name('frozen_r27.json')).read_text());design=json.loads((out/'final_design.json').read_text())
    params=[design['s'],design['u']];rows=[]
    for dx in [.0005,.00025,.000167]:
     folder=out/('mesh_'+str(round(dx*1e6)));folder.mkdir(exist_ok=True);scene=build(dx);write(folder/'scene.json',scene[1])
     measure=Measures(scene,folder,frozen['bins_float32_hz']);r=measure.truth(params,'final',frozen['tau_q_s'],frozen['fc_hz'],frozen['HWHM_q_hz'])
     with np.load(folder/'final_truth.npz') as a:raw=a['raw']
     freq=frozen['fc_hz']+np.linspace(-6,6,2401)*frozen['HWHM_q_hz'];z=s21_record(raw,scene,freq);power=abs(z)**2;peak=float(np.max(power));half=.5*peak
     crossings=[]
     for i in np.where(np.diff(np.sign(power-half))!=0)[0]:crossings.append(float(freq[i]+(half-power[i])*(freq[i+1]-freq[i])/(power[i+1]-power[i])))
     centre_power=float(abs(s21_record(raw,scene,[frozen['fc_hz']])[0])**2)
     row=dict(arm=arm,dx_m=dx,s=params[0],u=params[1],poles=r['poles'],residues=r['residues'],delta_over_alpha=r['delta_over_alpha'],delta_over_frozen_alpha=r['delta_per_s']/frozen['alpha_q_per_s'],centre_hz=r['centre_hz'],
              centre_minus_fc_linewidths=(r['centre_hz']-frozen['fc_hz'])/(2*frozen['HWHM_q_hz']),centre_dip_db=10*np.log10(centre_power/peak),
              passband_peak_power=peak,centre_power=centre_power,three_db_crossings_hz=crossings,three_db_outer_bandwidth_hz=(crossings[-1]-crossings[0]) if len(crossings)>=2 else None,
              three_db_bandwidth_definition='outermost crossings; all crossings reported for disjoint bands',spectrum_window_hz=[freq[0],freq[-1]],spectrum_bins=len(freq),
              reconstruction_max_relative_error=r['conditions']['reconstruction_max_relative_error'],steps=r['steps'],T_s=r['T_s'],solve_s=r['solve_s'])
     rows.append(row);write(out/'final_mesh.json',rows);np.savez(folder/'spectrum.npz',frequency_hz=freq,S21=z,power_db_re_peak=10*np.log10(np.maximum(power/peak,np.finfo(float).tiny)))
     print('R28_MESH',arm,dx,'delta_alpha',row['delta_over_alpha'],'centre_dip_db',row['centre_dip_db'],flush=True)
     del measure,raw,scene;jax.clear_caches();gc.collect()


if __name__ == "__main__":
    main()
