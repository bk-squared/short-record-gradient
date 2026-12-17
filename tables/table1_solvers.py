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
        ('rfx cavity TM110', None, tm_floor, '≤7.9e-05', '1--8', '16/alpha'),
        ('rfx TM210/TM120', other, max(float(r['floor']) for r in other), '≤2.0e-05', '1--8','16/alpha'),
        ('rfx patch',patch,max(float(r['floor']) for r in patch),'8.7e-05','1--8','16/alpha'),
        ('rfx notch',notch,max(float(r['floor']) for r in notch),'2.0e-04','1--8','16/alpha'),
        ('Meep Q283/942',m300+m1000,max(float(r['floor']) for r in m300+m1000),'≤1.7e-07','1--8','decay 1e-11'),
        ('Meep Q2827',m3000,max(float(r['floor']) for r in m3000),'1.4e-08','1--8','decay 1e-11'),
        ('openEMS cavity',cavity,max(float(r['floor']) for r in cavity),'2.9e-03','1--5','9.50/alpha'),
        ('openEMS patch',opatch,max(float(r['floor']) for r in opatch),'1.6e-04','1.5--8','16/alpha'),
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
    tm110 = load('table1/cavity_tm110_floor.json')['B2']
    q_of = lambda f, tau: math.pi*f*tau
    tau_of = lambda r: float(r['T_s'])/float(r.get('T_over_tau') or r['requested_tau_multiple'])
    feature = []
    for board, printed_f, printed_q in (('board_2','6.08','5025'), ('board_1','6.08','2607')):
        b = tm110[board]
        feature.append(('rfx cavity TM110 '+board, b['frequency_hz'], printed_f, q_of(b['frequency_hz'], b['tau_s']), printed_q))
    for mode, printed_f in (('TM210','9.49'), ('TM120','9.74')):
        for r in [r for r in other if r['mode']==mode and r['observable']=='s11' and r['requested_tau_multiple']=='1']:
            f = float(r['frequency_hz'])
            feature.append((f"rfx {mode} {r['board']}", f, printed_f, math.pi*f/float(r['alpha_per_s']), None))
    q_other = [x[3] for x in feature if x[4] is None]
    check.equal('rfx TM210/TM120 Q range', f'{min(q_other):.0f}--{max(q_other):.0f}', '2471--7133')
    f = float(cavity[0]['frequency_hz'])
    feature.append(('openEMS cavity', f, '6.08', q_of(f, tau_of(cavity[0])), '582'))
    for label, group, printed_q in (('Meep Q2827', m3000, '2827'), ('Meep Q942', m1000, '942'), ('Meep Q283', m300, '283')):
        f = float(group[0]['frequency_hz'])
        feature.append((label, f, '5.73', q_of(f, float(group[0]['tau_s'])), printed_q))
    for label, group, printed_f, printed_q in (('rfx patch', patch, '2.46', '20'), ('openEMS patch', opatch, '2.42', '20'), ('rfx notch', notch, '3.69', '4')):
        f = float(group[0]['frequency_hz'])
        feature.append((label, f, printed_f, q_of(f, tau_of(group[0])), printed_q))
    print('Solver, structure | f (GHz) | Q')
    for label, f, printed_f, q, printed_q in feature:
        print(f'{label} | '+check.cell(label+' f', f/1e9, printed_f)+' | '+(check.cell(label+' Q', q, printed_q) if printed_q else f'{q:.0f}'))
    return check.finish()

if __name__ == '__main__':
    sys.exit(main())
