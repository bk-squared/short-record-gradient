"""Print Table I using the counted, feature-frequency data rows."""
import math
import sys
from _checks import Checks, load, rows


def main():
    check = Checks()
    floor = load('table1/cavity_tm110_floor.json')['B2']
    tm_floor = max(v['ln_eps_r']['relative'] for v in floor.values())
    other = [r for r in rows('cavity_other_modes.csv') if r['board'] in ('H1','H2') and r['parameter']=='ln_eps_r']
    patch = [r for r in rows('patch_law.csv') if float(r['offset_halfwidths']) == 0]
    notch = [r for r in rows('notch_law.csv') if float(r['offset_halfwidths']) == 0]
    meep = rows('meep_law_round5.csv')
    m300 = [r for r in meep if r['q_d']=='300']
    m1000 = [r for r in meep if r['q_d']=='1000']
    m3000 = rows('meep_law_round6_q3000.csv')
    openems = rows('openems_law.csv')
    cavity = [r for r in openems if r['structure']=='cavity_q1000']
    opatch = [r for r in openems if r['structure']!='cavity_q1000' and float(r['T_s'])>=2.86489511e-9]
    definitions = [
        ('rfx cavity TM110', None, tm_floor, '7.8e-05', '1--8', '16/alpha'),
        ('rfx TM210/TM120', other, max(float(r['floor']) for r in other), '1.9e-05', '1--8','16/alpha'),
        ('rfx patch',patch,max(float(r['floor']) for r in patch),'8.7e-05','1--8','16/alpha'),
        ('rfx notch',notch,max(float(r['floor']) for r in notch),'2.0e-04','1--8','16/alpha'),
        ('Meep Q283/942',m300+m1000,max(float(r['floor']) for r in m300+m1000),'1.7e-07','1--8','decay 1e-11'),
        ('Meep Q2827',m3000,max(float(r['floor']) for r in m3000),'1.4e-08','1--8','decay 1e-11'),
        ('openEMS cavity',cavity,max(float(r['floor']) for r in cavity),'3.3e-03','1--5','9.47/alpha'),
        ('openEMS patch',opatch,max(float(r['floor']) for r in opatch),'1.5e-04','1.5--8','16/alpha'),
    ]
    print('Solver, structure | step h (y) | floor | counted alpha T | reference')
    for label, group, value, printed, counted, reference in definitions:
        h = 'AD'
        y = ''
        if group and 'h' in group[0]:
            step = float(group[0]['h'])
            expected = '3.0e-04' if '283/942' in label else '3.0e-05' if '2827' in label else '1.7e-05' if 'cavity' in label else '5.0e-04'
            h = check.cell(label+' h',step,expected,'sci')
            if label.startswith('Meep'):
                # Q942 pole displacement is the text-only starting measurement.
                y942 = .064
                tau942 = float(m1000[0]['tau_s'])
                if '283/942' in label:
                    y283 = y942 * float(m300[0]['tau_s'])/tau942
                    y = check.cell('Meep y283',y283,'0.019')+', 0.064 [typed pole measurement]'
                else:
                    scaled = y942*(step/float(m1000[0]['h']))*(float(m3000[0]['tau_s'])/tau942)
                    y = check.cell('Meep y2827',scaled,'0.019')
            else:
                r=group[0]
                q=math.pi*float(r['frequency_hz'])*float(r['T_s'])/float(r['T_over_tau'])
                y=check.cell(label+' hQ',step*q,'≤0.010')
        if group:
            counted_rows=[r for r in group if r.get('counts','True')=='True']
            key=next(k for k in ['actual_tau_multiple','tau_multiple','T_over_tau','requested_tau_multiple'] if k in group[0])
            times=[float(r[key]) for r in counted_rows]
            got=f'{min(times):g}--{max(times):g}' if key!='actual_tau_multiple' else f'{min(round(x,3) for x in times):g}--{max(round(x,3) for x in times):g}'
            check.equal(label+' counted',got,counted)
        print(f'{label} | {h} ({y}) | '+check.cell(label+' floor',value,printed,'sci')+f' | {counted} | {reference} [reference rule transcription]')
    return check.finish()

if __name__ == '__main__':
    sys.exit(main())
