"""Simulation input or post-processing routine."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n11-study-input-1', 'n11-study-input-2', 'n11-study-input-3'])

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np

import n11_routes as nr
import n11_rn as rn
from n11_comparator import compare, compare_error_image, compare_flag, csv_rows

BASE = Path(__file__).resolve().parent.parent
STEPS = (5246,7868,10491,13113,15736,20981,26226,27578,55156)
RECORDS = ('board1','d0.5','d1.0','d1.5','d2.0','d2.5')
PE_ARMS = ('sv_rel_0.0001','sv_rel_1e-05','default','sv_rel_1e-07','sv_rel_1e-08',
           'noise_inf_seed0','noise_inf_seed1','noise_inf_seed2','noise_inf_seed3','noise_inf_seed4','noise_80_seed0')
WRONG = {('P',55156)} | {('P+F',n) for n in (5246,20981,26226,27578,55156)}
def clean(value):
    """Encode nonfinite values and complex components in strict JSON."""
    if isinstance(value,dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,np.ndarray):
        return clean(value.tolist())
    if isinstance(value,(list,tuple)):
        return [clean(v) for v in value]
    if isinstance(value,np.generic):
        return clean(value.item())
    if isinstance(value,complex):
        return dict(real=clean(value.real),imag=clean(value.imag))
    if isinstance(value,float) and not np.isfinite(value):
        return 'NaN' if np.isnan(value) else ('Infinity' if value>0 else '-Infinity')
    return value


def decode(value):
    """Restore complex values loaded from cell or historical receipts."""
    if isinstance(value,dict):
        if set(value)=={'real','imag'}:
            return complex(float(value['real']),float(value['imag']))
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):
        return [decode(v) for v in value]
    return value


def write(path, value):
    """Replace one complete strict JSON file atomically."""
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(clean(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(temporary,path)


def mark(name, t):
    """Publish the persisted cell's timestamp to the requested lane mark."""
    destination = os.environ.get(name)
    if destination:
        Path(destination+'.tmp').write_text(str(t))
        os.replace(destination+'.tmp',destination)


def rss():
    """Report the process peak in bytes on Darwin and Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)


def select_pencil(jvp, steps):
    """Apply item 2 in order; h0/4 is used only for the two ratios."""
    ratios = []
    for a,b in ((1,4),(4,16)):
        sa,sb = steps[a].get('s'),steps[b].get('s')
        valid = all(steps[d]['status']=='formed' for d in (a,b))
        ratios.append(float(sa/sb) if valid and sb is not None and sb>0
                      and sa is not None and np.isfinite(sa/sb) else None)
    result = dict(outcome='pencil not formed',reason=None,p=jvp.get('p') if jvp['status']=='formed' else 'undefined ('+jvp.get('reason','JVP')+')',ratios=ratios,
                  pencil_gradient=None,pencil_status='not formed',A_R_relative='undefined')
    if jvp['status']=='formed' and jvp['p']<=1e-10:
        result.update(outcome='A',pencil_status='formed',pencil_gradient=jvp['A'])
        if steps[1]['status']=='formed':
            result['A_R_relative'] = float(abs(jvp['A']-steps[1]['R'])/abs(steps[1]['R']))
        return result
    if steps[1]['status']!='formed':
        result['reason'] = steps[1]['reason']
    elif steps[1]['s']<=1e-4:
        result.update(outcome='R at h0',pencil_status='formed',pencil_gradient=steps[1]['R'])
    else:
        for d in (4,16):
            if steps[d]['status']!='formed':
                result['reason'] = steps[d]['reason']
                return result
        if not all(r is not None and 8<=r<=32 for r in ratios):
            result['reason'] = f's ratios outside [8, 32] or not formable: {ratios}'
        elif steps[16]['s']>1e-4:
            result['reason'] = f"s(h0/16) > 1e-4: {steps[16]['s']}"
        else:
            result.update(outcome='R at h0/16',pencil_status='formed',pencil_gradient=steps[16]['R'])
    return result


def diagnostic_fields(row, diagnostic):
    """Simulation input or post-processing routine."""
    row['diagnostics'] = diagnostic
    row['n_poles'] = diagnostic.get('n_poles',row.get('n_poles'))
    for key in ('q','cond_A','d_rel'):
        row[key] = 'not formed'
    if diagnostic.get('status')!='diagnostic':
        return
    for key in ('q','cond_A'):
        value = diagnostic[key]
        row[key] = value if np.isfinite(value) and value>0 else 'not formed'
    k = diagnostic['tm110_index']
    dropped,full = diagnostic['dropped_term_tm110'],diagnostic['pole_sensitivity_full'][k]
    row.update(dropped_term_tm110=dropped,pole_sensitivity_full_tm110=full,
               tm110_index=k,dropped_term_abs=float(abs(dropped)))
    if np.isfinite(abs(full)) and abs(full)>0 and np.isfinite(abs(dropped)):
        relative = float(abs(dropped)/abs(full))
        row['d_rel'] = relative if np.isfinite(relative) and relative>0 else 'not formed'


def pe_check(stored, reproduced, tm, noise_ok=True):
    """Require noise identity before comparing the stored frozen gradient."""
    if not noise_ok:
        return dict(status='not formed',reason='noise record differs')
    value = complex(stored['gradient'][tm])
    actual = complex(reproduced['gradient'][tm])
    relative = float(abs(actual-value)/abs(value))
    return dict(status='formed' if np.isfinite(relative) and relative<=1e-6 else 'not formed',
                reason=None if np.isfinite(relative) and relative<=1e-6 else 'fit not reproduced',
                reproduction_error=relative,reproduced_gradient=actual,stored_gradient=value)


def measure_cell(y, dy, dt, frequencies, reference, target, alpha, plan, n3, x36,
                 *, arm=None, stored=None, gate=None, pe=None, noise_ok=True):
    """Form a record, comparator or P-e cell, keeping failures local to that cell."""
    began = time.perf_counter()
    n = len(y)
    tm = int(np.argmin(abs(frequencies-target)))
    arm = dict(n3.DEFAULT,name='default' if y.shape[1]==5 else 'channels_2') if arm is None else arm.copy()
    arm['channels'] = y.shape[1]
    ref = complex(reference[tm])
    row = dict(steps=n,T_ns=n*dt*1e9,dt_s=dt,start=round(n*.5),bin_index=tm,
               bin_hz=float(frequencies[tm]),reference=ref,outcome='identification failed',
               rung_rounding='stored board-2 completed_steps; ns labels rounded; start = Python round(n*0.5)',
               reason=None,pencil_status='not formed',pencil_gradient=None,pencil_error=None,
               frozen_gradient=None,frozen_error=None,perturbed={})
    def finish():
        """Attach per-cell time and process peak even to an early failure."""
        row.update(wall_s=time.perf_counter()-began,peak_host_bytes=rss())
        return row
    if pe is not None and not noise_ok:
        row.update(outcome='not formed (noise record differs)',reason='noise record differs')
        return finish()
    frozen = nr.frozen_step(y,dy,dt,frequencies,reference,tm,arm,plan,n3,study=True)
    row['frozen'] = frozen
    row['n_poles'] = frozen['row'].get('n_poles')
    if 'gradient' in frozen['row']:
        gf = complex(frozen['row']['gradient'][tm])
        row.update(frozen_gradient=gf,frozen_error=float(abs(gf-ref)/abs(ref)),
                   two_window={k:v for k,v in frozen['row'].items() if k.startswith('check')
                               or k in ('witness','early_n_poles','source_ratio_early')})
        if row['two_window'].get('check')=='W2':
            row['two_window']['status'] = ('not formed (W2 not implemented; source_ratio_early = '
                                          +str(row['two_window']['source_ratio_early'])+')')
    if frozen['status']!='formed':
        if pe is not None:
            row['outcome'] = 'not formed (fit not reproduced)'
        row['reason'] = frozen['reason']
        return finish()
    if pe is not None:
        check = pe_check(pe,frozen['row'],tm,noise_ok)
        row.update(pe_check=check,stored_epsilon_tm110=pe['epsilon_tm110'],
                   frozen_gradient=complex(pe['gradient'][tm]),
                   frozen_error=float(abs(complex(pe['gradient'][tm])-complex(pe['reference_gradient'][tm]))
                                      /abs(complex(pe['reference_gradient'][tm]))))
        if check['status']!='formed':
            row.update(outcome='not formed ('+check['reason']+')',reason=check['reason'])
            return finish()
        fr = frozen['row']
        factors = fr['decimation']
        model = SimpleNamespace(s=np.asarray(fr['poles']),factors=factors,D=int(np.prod(factors)))
        diagnostic = nr.diagnostics_step(y,dy,dt,row['start'],model,target,alpha,x36)
        diagnostic_fields(row,diagnostic)
        reason = diagnostic.get('reason')
        row.update(outcome='formed' if diagnostic.get('status')=='diagnostic' else f'not formed (diagnostics: {reason})',
                   reason=reason)
        return finish()
    f = frequencies[[tm]]
    setup,context = nr.pencil_setup(y,dy,dt,f,target,alpha,arm,n3,x36,stored,gate)
    row['pencil_setup'] = setup
    if context is None:
        row.update(reason=setup['reason'],n_poles=setup.get('n_poles',row['n_poles']))
        return finish()
    model = context['model']
    row['n_poles'] = len(model.s)
    for eta,label in ((1e-6,'1e_6'),(1e-5,'1e_5')):
        row['perturbed'][label] = nr.perturbed_step(y,dy,dt,f,row['start'],model,
                                                  row['frozen_gradient'],ref,eta,x36)
    diagnostic_fields(row,nr.diagnostics_step(y,dy,dt,row['start'],model,target,alpha,x36))
    pert = row['perturbed']['1e_6']
    row['e_lin'] = pert.get('e_lin')
    if pert.get('defined'):
        row['decomposition'] = dict(total=(row['frozen_gradient']-ref)/abs(ref),
            linearization=(row['frozen_gradient']-pert['raw_gradient'])/abs(ref),
            estimator=(pert['raw_gradient']-ref)/abs(ref))
    if setup['status']!='formed':
        row.update(outcome='pencil not formed',reason=setup['reason'])
        return finish()
    row.update({k:setup[k] for k in ('direct_error','direct_value','pole_reproduction_error')})
    jvp = nr.jvp_step(context,dy)
    row['jvp'] = jvp
    row['primal_error'] = jvp.get('primal_error')
    nominal = dict(checks=[],calls=[],forms={},selected_form='amended')
    try:
        context['radii'] = rn.disks(context['lam'],context['kept'],nominal['checks'])
        rn.finite(np.linalg.norm(y),'y norm',nominal['checks'],nonzero=True)
        rn.finite(np.linalg.norm(dy),'dy norm',nominal['checks'],nonzero=True)
        context['h0'] = 1e-5*np.linalg.norm(y)/np.linalg.norm(dy)
        rn.finite(context['h0'],'h0',nominal['checks'],nonzero=True)
    except Exception as exc:
        context['setup_error'] = exc
    steps = {d:rn.measure_step(nominal,context,dict(steps=n,channels='P' if y.shape[1]==2 else 'P+F'),
                               dt,f,x36,'amended',(),d,study=True) for d in (1,4,16)}
    row.update(steps_by_divisor=steps,h0=context.get('h0'),**select_pencil(jvp,steps))
    if row['pencil_status']=='formed':
        row['pencil_error'] = float(abs(row['pencil_gradient']-ref)/abs(ref))
    return finish()


def summaries(out, rows):
    """Replace a complete per-cell JSON table and CSV after every cell."""
    write(out/'summary.json',dict(rows=rows))
    fields = ('record','arm','channels','steps','T_ns','outcome','reason','p','ratios','h0',
              'frozen_gradient','frozen_error','pencil_gradient','pencil_error','e_lin',
              'q','cond_A','n_poles','d_rel','dropped_term_tm110','pole_sensitivity_full_tm110',
              'two_window','steps_by_divisor','perturbed','decomposition','A_R_relative','primal_error',
              'direct_error','dropped_term_abs','stored_epsilon_tm110','pe_check','jvp','pencil_setup',
              'noise','n8_reference','n8_identification','wall_s','peak_host_bytes','t')
    temporary = out/'summary.csv.tmp'
    with temporary.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(clean(row.get(k)),ensure_ascii=False) if isinstance(row.get(k),
                             (dict,list,tuple,complex,np.ndarray)) else row.get(k) for k in fields})
    os.replace(temporary,out/'summary.csv')


def run_cells(out, cells, compute, after=None):
    """Resume parseable cells, publish stored timestamps and rebuild summaries."""
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for cell in cells:
        path = out/(cell['id']+'.json')
        try:
            row = decode(json.loads(path.read_text()))
        except (OSError,ValueError):
            row = compute(cell)
            row.update({k:v for k,v in cell.items() if k!='id'})
            row['t'] = int(time.time())
            write(path,row)
            mark('CHECKPOINT_MARK',row['t'])
        else:
            mark('RESUME_MARK',row['t'])
        rows.append(row)
        summaries(out,rows)
        if after is not None:
            after(rows,row)
        gc.collect()
    return rows


def pencil_reference(channels, steps, table_path, rn_path):
    """Simulation input or post-processing routine."""
    if (channels,steps) in WRONG:
        rows = json.loads(rn_path.read_text())
        row = next(r for r in rows if r['cell']==f'{channels} {steps}')
        return 'R at h0',decode(row['R'])
    row = next(r for r in csv_rows(table_path) if r['channels']==channels and int(r['steps'])==steps)
    return 'A',complex(float(row['g_a_real']),float(row['g_a_imag']))


def read_record(name, args, n3, board2):
    """Simulation input or post-processing routine."""
    plan2,_,_,f,_ = board2
    if name=='board2':
        plan,y,dy,f,tm = board2
    elif name=='board1':
        plan,y,dy,f,tm = n3.read_input(args.root/'n11-frozen-failure/stored-board1')
    else:
        data = args.root/'n8-port-coupling'/name
        meta = json.loads((data/'reference.json').read_text())
        ident = json.loads((data/'ident.json').read_text())
        if meta['dt_s']!=plan2['dt'] or ident['method_channels']!=[
                'V_port','I','ez_far_antinode','ez_mid_centre','hy_corner']:
            raise ValueError('N8 sample clock or channel layout differs')
        plan = dict(plan2,dt=meta['dt_s'],identification=ident['identification'],
                    pulse=json.loads((data/'build.json').read_text())['pulse'],
                    n8_reference=meta,n8_identification=ident)
        with np.load(data/'reference.npz') as z:
            y,dy = z['y'],z['dy0']
    if plan['dt']!=plan2['dt']:
        raise ValueError('record sample clock differs from stored board 2')
    if y.shape[1]!=5 or dy.shape!=y.shape:
        raise ValueError('record lacks the five declared channels or tangent')
    reference = None
    if args.command!='pe':
        _,reference = n3.plain(y,dy,plan['dt'],f)
    return plan,y,dy,f,reference


def cells_for(record, channels=('P','P+F')):
    """Use board 2's nine recorded counts, with Python round for each fit start."""
    return [dict(id=f'{record}_{c}_{n}',record=record,channels=c,steps=n) for c in channels for n in STEPS]


def noise_input(y, args):
    """Use N-3's generator and stored noise settings, then check noise bytes."""
    from n3_rung import noise_record
    meta = json.loads((args.n3_results/'noise_80_seed0_noise.json').read_text())
    expected = json.loads((args.root/'n3-pencil/per-rung/noise-hashes/80_seed0.json').read_text())
    arm = dict(snr=meta['snr'],seed=meta['seed'])
    noisy,noise,receipt = noise_record(y,arm)
    del noise
    return noisy, bool(receipt['noise_sha256']==expected['noise_sha256']),receipt


def run(args):
    """Simulation input or post-processing routine."""
    import jax
    jax.config.update('jax_enable_x64',True)
    n3,x36 = nr.historical()
    board2 = n3.read_input(args.stored)
    plan2,y2,dy2,f2,tm2 = board2
    rungs = tuple(n for n in plan2['completed_steps'] if n*plan2['dt']*1e9<=52.59)
    if rungs!=STEPS:
        raise ValueError(f'stored board 2 rung counts differ: {rungs}')
    records = {}
    table = csv_rows(args.round36) if args.command=='comparator' else []
    gates = json.loads((BASE/'round36_pencilad/gates.json').read_text())['rows'] if table else []
    raw = csv_rows(BASE/'round35_extrapfd/arm_x.csv') if table else []
    noise = None
    if args.command=='pe':
        noise = noise_input(y2,args)
        cells = [dict(id=f'pe_{a}_{n}',record='board2',channels='P+F',arm=a,steps=n) for a in PE_ARMS for n in STEPS]
    elif args.command=='comparator':
        cells = cells_for('board2')+cells_for('d0.5',('P',))
    else:
        cells = cells_for(args.record)
    def compute(cell):
        """Simulation input or post-processing routine."""
        name,n,c = cell['record'],cell['steps'],cell['channels']
        if name not in records:
            records[name] = read_record(name,args,n3,board2)
        plan,y,dy,f,reference = records[name]
        selected = plan['identification']['selected']
        options = {}
        if args.command=='pe':
            arm = next(a for a in n3.arms() if a['name']==cell['arm'])
            pe = decode(json.loads((args.n3_results/f"{cell['arm']}_rung_{n}.json").read_text()))
            f = np.asarray(pe['frequencies_hz'])
            reference = np.asarray(pe['reference_gradient'])
            options.update(arm=arm,pe=pe)
            if cell['arm']=='noise_80_seed0':
                y = noise[0]
                options['noise_ok'] = noise[1]
        if name=='board2' and table:
            options['stored'] = next(r for r in table if r['channels']==c and int(r['steps'])==n)
            options['gate'] = next(r for r in gates if r['channels']==c and int(r['steps'])==n)
        count = 2 if c=='P' else 5
        row = measure_cell(np.asarray(y[:n,:count],dtype=np.float64),np.asarray(dy[:n,:count],dtype=np.float64),
            plan['dt'],f,reference,selected['f_hz'],selected['decay_per_s'],plan,n3,x36,**options)
        row['record_identification'] = plan['identification']
        if 'n8_reference' in plan:
            row['n8_reference'] = plan['n8_reference']
            row['n8_identification'] = plan['n8_identification']
        if args.command=='pe' and cell['arm']=='noise_80_seed0':
            row['noise'] = noise[2]
        jax.clear_caches()
        return row
    checks = []
    def after(rows,row):
        """Write the comparator receipt before refusing any failed check."""
        n,c = row['steps'],row['channels']
        common = dict(record=row['record'],steps=n,channels=c)
        local = []
        if row['record']=='board2':
            old36 = next(r for r in table if int(r['steps'])==n and r['channels']==c)
            old = json.loads((args.n3_results/f"{'channels_2' if c=='P' else 'default'}_rung_{n}.json").read_text())
            form,value = pencil_reference(c,n,args.round36,args.rn_reference)
            local.append(dict(route='preconditions',passed=row.get('pencil_setup',{}).get('status')=='formed',**common))
            for step in row.get('steps_by_divisor',{}).values():
                local.append(dict(route='RN checks',passed=step['status']=='formed',**common))
            if row['pencil_status']=='formed':
                local.append(compare(row['pencil_gradient'],value,1e-6,route='pencil_value',
                                     reference_form=form,outcome=row['outcome'],form_differs=form!=row['outcome'],**common))
            else:
                local.append(dict(route='pencil_value',passed=False,reason=row['reason'],**common))
            if row['frozen_error'] is not None:
                local.append(compare(row['frozen_error'],old['epsilon_tm110'],1e-6,route='frozen_error',**common))
            else:
                local.append(dict(route='frozen_error',passed=False,reason=row['reason'],**common))
            for label,eta in (('1e_6',1e-6),('1e_5',1e-5)):
                p = row['perturbed'].get(label,{})
                old35 = next(r for r in raw if int(r['steps'])==n and r['channels']==c and float(r['h'])==eta)
                if 'raw_gradient' not in p:
                    local.append(dict(route='perturbed_'+label,passed=False,reason=p.get('reason'),**common))
                    continue
                gx = complex(float(old35['g_x_real']),float(old35['g_x_imag']))
                ref = complex(float(old35['reference_real']),float(old35['reference_imag']))
                local.extend([compare(p['raw_gradient'],gx,1e-6,route='perturbed_gradient_'+label,**common),
                    compare_error_image(p['raw_error'],float(old36['relative_error_x_'+label]),gx,ref,
                                        route='perturbed_error_'+label,**common),
                    compare_flag(p['same_count'],old36['same_count_x_'+label]=='True',route='same_count_'+label,**common)])
        else:
            partner = next(r for r in rows if r['record']=='board2' and r['channels']=='P' and r['steps']==n)
            for field in ('frozen_error','pencil_error'):
                if field=='pencil_error' and row['pencil_status']!='formed':
                    local.append(dict(route=field,passed=None,status='cannot judge',reason=row['reason'],**common))
                elif row[field] is None or partner[field] is None:
                    local.append(dict(route=field,passed=False,reason=row['reason'],**common))
                else:
                    local.append(compare(row[field],partner[field],1e-3,route=field,**common))
            for label in ('1e_6','1e_5'):
                p,old = row['perturbed'].get(label,{}),partner['perturbed'].get(label,{})
                for field in ('raw_error','raw_gradient','same_count'):
                    if field not in p or field not in old:
                        local.append(dict(route=label+'_'+field,passed=False,reason=p.get('reason'),**common))
                    else:
                        function = compare_flag if field=='same_count' else compare
                        local.append(function(p[field],old[field],**common,route=label+'_'+field)
                                     if field=='same_count' else function(p[field],old[field],1e-3,**common,route=label+'_'+field))
        checks.extend(local)
        passed = all(c['passed'] is not False for c in checks)
        write(args.out/'comparator.json',dict(rows=rows,checks=checks,passed=passed,
              complete=len(rows)==27,outcome='passed on formed checks' if passed else 'missed'))
        if not passed:
            raise RuntimeError('study comparator miss; receipt written')
    try:
        run_cells(args.out,cells,compute,after if args.command=='comparator' else None)
    except Exception as exc:
        if args.command=='comparator':
            summary = args.out/'summary.json'
            saved = json.loads(summary.read_text())['rows'] if summary.is_file() else []
            write(args.out/'comparator.json',dict(rows=saved,checks=checks,passed=False,complete=False,
                  outcome='missed' if any(c['passed'] is False for c in checks) else 'failed',
                  failure=f'{type(exc).__name__}: {exc}'))
        raise


def main():
    """Accept one comparator job, one record job or the enumerated P-e job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('comparator','record','pe'))
    parser.add_argument('--record',choices=RECORDS)
    parser.add_argument('--root',type=Path,default=Path('/work'))
    parser.add_argument('--stored',type=Path,default=Path(_public_input('n11-study-input-1')))
    parser.add_argument('--n3-results',type=Path,default=Path(_public_input('n11-study-input-2')))
    parser.add_argument('--round36',type=Path,default=BASE/'round36_pencilad/arm_a.csv')
    parser.add_argument('--rn-reference',type=Path,default=Path(_public_input('n11-study-input-3')))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.command=='record' and args.record is None:
        parser.error('record requires --record')
    run(args)


if __name__=='__main__':
    main()
