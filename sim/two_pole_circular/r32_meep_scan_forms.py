"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'round29_results'))
import r32_common as cm
import r32_meep_scene as sc
import r29_openems as ro

PORT_FORM = 'C: two-sample mean of V including V(0)=0,'
OUTPUTS = ('prediction_table.csv','scan_points.csv','prediction_details.json',
           'jt_vs_delta.png','s21_mid_long.png')


def zc(x):
    return complex(x['re'], x['im']) if isinstance(x, dict) else complex(x)


def form_record(rec, form, dt):
    if form == 'A': return rec
    if form != 'C': raise ValueError(form)
    return sc.port_voltage_form_c(rec, dt)


def s21(rec, f, T=None):
    I = ro.dft(rec['i_src_t'],rec['i_src'],f,T)
    V2 = ro.dft(rec['v2_t'],rec['v2'],f,T)
    return 2*V2/(50.*I)


def power_sum(rec):
    # Same FFT length, source excitation selection and arithmetic as passivity().
    n = len(rec['v1']); nfft = 1 << math.ceil(math.log2(2*n))
    f,V1 = ro.fft_spectra(rec['v1_t'],rec['v1'],nfft)
    _,V2 = ro.fft_spectra(rec['v2_t'],rec['v2'],nfft)
    _,I = ro.fft_spectra(rec['i_src_t'],rec['i_src'],nfft)
    band = (f > 1e9) & (f < 15e9)
    power = abs(I)**2
    excited = band & (power >= .01*power[band].max())
    with np.errstate(divide='ignore',invalid='ignore'):
        total = abs(2*V1/(50.*I)-1)**2+abs(2*V2/(50.*I))**2
    k = np.flatnonzero(excited); j = k[np.argmax(total[k])]
    return dict(definition='|S11|^2+|S21|^2, full-rate Norton port records, 2x zero-padded FFT',
                excited_rule='source-current power >= 1% of peak within 1–15 GHz (openEMS rule)',
                max_sum=float(total[j]),at_hz=float(f[j]),bar=1.001,
                bin_spacing_hz=float(f[1]-f[0]),excited_bins=len(k),
                excited_band_hz=[float(f[k[0]]),float(f[k[-1]])],
                bins_above_bar=int(np.count_nonzero(total[k] > 1.001)))


def analyse_form(rec, stored):
    row = copy.deepcopy(stored); q = row['q']
    poles = np.array([zc(p) for p in row['poles']])
    fit,_ = cm.fit(lambda f:s21(rec,f),poles,q['fc_hz'],q['HWHM_q_hz'])
    for item,r in zip(row['identification']['poles_within_band'],fit['residues']):
        item['S21_residue'] = r
    row.update(fit)
    bins = np.asarray(row['bins_hz']); jt = []
    for k,old in zip(cm.KS,stored['J_T'],strict=True):
        if old['k'] != k: raise RuntimeError('stored k differs from cm.KS')
        z = s21(rec,bins,old['T_absolute_s']); J,P = cm.objective(z)
        jt.append(dict(old,J=J,S21=z,power_c=P[0],power_plus=P[1],power_minus=P[2]))
    row['J_T'] = jt
    row['long_record_S21_bins'] = s21(rec,bins)
    row['long_record_J'] = cm.objective(row['long_record_S21_bins'])[0]
    row['G3'] = power_sum(rec)
    return row


def relative(a, b):
    a,b = np.asarray(a),np.asarray(b)
    return float(np.max(abs(a-b)/np.maximum(abs(b),np.finfo(float).tiny)))


def faithfulness(row, stored):
    diffs = dict(J_T=relative([r['J'] for r in row['J_T']],[r['J'] for r in stored['J_T']]),
                 long_record_J=relative(row['long_record_J'],stored['long_record_J']),
                 residues=relative(row['residues'],[zc(r) for r in stored['residues']]),
                 G3_max_sum=relative(row['G3']['max_sum'],stored['G3']['max_sum']))
    return dict(relative_differences=diffs,max_relative_difference=max(diffs.values()))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def copy_verified(src, dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['cp',str(src),str(dst)],check=True)
    a,b = sha(src),sha(dst)
    if a != b: raise RuntimeError('SHA-256 mismatch: '+str(dst))
    return a


def tables(source, local_run, scratch):
    # Execute an unchanged copy so existing tracked figures/tables are never overwritten.
    runner = scratch/'table_runner'; runner.mkdir()
    shutil.copy2(HERE/'r32_tables.py',runner/'r32_tables.py')
    cm.write(runner/'submission.json',dict(record_root=str(local_run)))
    for phase in ('scan_openems','scan_rfx','scan_meep'):
        (local_run/'phases'/phase).symlink_to(source/'phases'/phase,target_is_directory=True)
    env = dict(os.environ,PYTHONPATH=str(HERE),PYTHONDONTWRITEBYTECODE='1',
               MPLCONFIGDIR=str(scratch/'mpl'),TMPDIR=str(scratch))
    for form in ('A','C'):
        phase = 'scan_meep' if form == 'A' else 'scan_meep_formC'
        command = ['python3.11','r32_tables.py','scan_openems','scan_rfx',phase]
        with (HERE/f'r32_tables_form{form}.log').open('w') as log:
            subprocess.run(command,cwd=runner,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        for name in OUTPUTS:
            p = Path(name)
            shutil.move(runner/name,HERE/(p.stem+'_form'+form+p.suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-seconds',type=float,default=0)
    parser.add_argument('--tables',action='store_true')
    a = parser.parse_args()
    if not 0 <= a.wait_seconds <= 2400: parser.error('wait must be between 0 and 2400 seconds')
    source = Path(json.loads((HERE/'submission.json').read_text())['record_root'])
    phase = source/'phases'/'scan_meep'
    # The scan job was stopped by the 4 h cap; scan_rest_meep analysed the points it left. Its exit code 3 is expected
    # (its gate list uses the superseded form), so completion = its marker plus 18 point.json without a failure key.
    rest = source/'phases'/'scan_rest_meep'; marker = rest/'exit_code.txt'
    deadline = time.monotonic()+a.wait_seconds
    while not marker.exists():
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            print('Scan completion marker absent; no scan analysis performed.',flush=True)
            return 3
        print('Waiting for scan exit_code.txt; next poll in 60 s.',flush=True)
        time.sleep(min(60,remaining))
    if marker.read_text().strip() not in ('0','3'): raise RuntimeError('scan_rest exit code '+marker.read_text().strip())
    paths = sorted((phase/'results').glob('u*/point.json'))
    if len(paths) != 18: raise RuntimeError(f'expected 18 stored points; found {len(paths)}')
    failed = [x.parent.name for x in paths if 'failure' in json.loads(x.read_text())]
    if failed: raise RuntimeError('points with a failure row: '+', '.join(failed))
    scratch = HERE/'meep_p2_scratch'; scratch.mkdir(exist_ok=True)
    stage = scratch/'formC_build'/'results'; stage.mkdir(parents=True,exist_ok=True)
    local_run = scratch/'run'; dest = local_run/'phases'/'scan_meep_formC'/'results'
    report = dict(solver='meep',source=str(phase),scan_rest_exit_code=marker.read_text().strip(),
                  points=[],
                  local_phase=str(dest.parent),sha256={})
    summary_path = HERE/'r32_meep_scan_forms.json'
    for path in paths:
        stored = json.loads(path.read_text()); meta = json.loads((path.parent/'meta.json').read_text())
        with np.load(path.parent/'long'/'raw_record.npz') as raw:
            rec = {key:raw[key] for key in ('v1','v2','i_src','v1_t','v2_t','i_src_t')}
        rows = {}; info = dict(u=stored['u'],delta_over_alpha=stored['delta_over_alpha'],forms={})
        print('Reading '+path.parent.name,flush=True)
        for form in ('A','C'):
            formed = form_record(rec,form,meta['solver_dt_s'])
            row = analyse_form(formed,stored); rows[form] = row
            if form == 'A':
                info['faithfulness'] = faithfulness(row,stored)
                print(json.dumps(info['faithfulness']),flush=True)
                if info['faithfulness']['max_relative_difference'] > 1e-9:
                    report['points'].append(info); report['failure'] = 'form A faithfulness exceeds 1e-9'
                    cm.write(summary_path,report)
                    return 3
            q = row['q']; fl = q['fc_hz']+np.linspace(-10,10,2001)*q['HWHM_q_hz']
            curve = s21(formed,fl)
            info['forms'][form] = dict(J_T=[dict(k=x['k'],J=x['J']) for x in row['J_T']],
                                      long_record_J=row['long_record_J'],power_sum=row['G3'],
                                      peak_abs_S21=float(np.max(abs(curve))))
            if form == 'C':
                row['port_form'] = PORT_FORM
                target = stage/path.parent.name; target.mkdir(exist_ok=True)
                cm.write(target/'point.json',row)
                np.savez(target/'long_curve.npz',frequency_hz=fl,S21=curve)
        info['J_C_over_J_A'] = [dict(k=c['k'],ratio=c['J']/b['J'])
                                 for b,c in zip(rows['A']['J_T'],rows['C']['J_T'])]
        report['points'].append(info); cm.write(summary_path,report)
    for name in ('scan.json','mid.json'):
        copy_verified(phase/'results'/name,stage/name)
    copy_verified(rest/'results'/'scan.json',stage/'scan_rest.json')
    for src in sorted(stage.rglob('*')):
        if src.is_file(): report['sha256'][str(src.relative_to(stage))] = copy_verified(src,dest/src.relative_to(stage))
    cm.write(summary_path,report)
    if a.tables: tables(source,local_run,scratch)
    return 0


if __name__ == '__main__': sys.exit(main())
