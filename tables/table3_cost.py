"""Print Table III, locating the first tested time that remains within one percent."""
import sys
from _checks import Checks, load, rows


def earliest(group, time, error):
    group = sorted(group,key=lambda r: float(r[time]))
    for i, row in enumerate(group):
        if all(float(r[error]) <= .01 for r in group[i:]):
            return float(row[time])
    raise ValueError('no one-percent completion time')


def main():
    c=Checks()
    tau2=load('table1/cavity_tm110_floor.json')['B2']['board_2']['tau_s']*1e9
    tau1=load('table1/cavity_tm110_floor.json')['B2']['board_1']['tau_s']*1e9
    d1=[r for r in rows('d1_tm110_gradients.csv') if r['board']=='2' and r['parameter']=='ln_eps_r' and r['method']=='P+F']
    t2=earliest(d1,'T_ns','relative_error')
    n11=[r for r in rows('coupling/n11_cells.csv') if r['record']=='board1' and r['channels']=='P+F' and r['route']=='frozen']
    board1=[r for r in rows('d1_tm110_gradients.csv') if r['board']=='1' and r['parameter']=='ln_eps_r' and r['method']=='P+F']
    t1=earliest(n11+board1,'T_ns','relative_error')
    records=[('rfx cavity Q5025',tau2,t2,('262.9','26.3','66.4')),
             ('rfx cavity Q2607',tau1,t1,('136.4','52.6','17.2'))]
    for q,printed in [('3000',('156.9','15.7','66.4')),('1000',('52.3','8.5','41.0')),('300',('15.7','8.5','12.3'))]:
        name='table3/meep_completion_round6_new.csv' if q=='3000' else 'table3/meep_completion_round6.csv'
        g=[r for r in rows(name) if r['q_d']==q]
        tau=float(g[0]['tau_s'])*1e9
        t=earliest(g,'T_s','completed_gradient_error')*1e9
        records.append(('Meep Qd'+q,tau,t,printed))
    g=[r for r in rows('table3/patch_completion.csv') if r['status']=='ok' and float(r['offset_halfwidths'])==0]
    if not g:
        g=[r for r in rows('table3/patch_completion.csv') if r['gradient_error'] and float(r['offset_halfwidths'])==0]
    g=[r for r in g if abs(float(r['value_db_error'])) <= .05]
    t=earliest(g,'T_s','gradient_error')*1e9
    tau=float(g[0]['T_s'])/float(g[0]['requested_tau_multiple'])*1e9
    records.append(('rfx patch',tau,t,('2.6','5.3','3.3')))
    print('Solver, structure | 1/alpha (ns) | T (ns) | shortening')
    for label,tau,t,printed in records:
        values=(tau,t,6.64*tau/t)
        rendered=[c.cell(label+' '+field,value,target) for field,value,target in zip(('tau','T','shortening'),values,printed)]
        if label=='rfx cavity Q2607' or label.startswith('Meep'):
            rendered[1]='≤'+rendered[1]
            rendered[2]='≥'+rendered[2]
        print(label+' | '+' | '.join(rendered))
    last_failure=max((r for r in n11+board1 if float(r['relative_error'])>.01),key=lambda r:float(r['T_ns']))
    print('Q2607 footnote: '+c.cell('footnote time',float(last_failure['T_ns']),'27.3')+' ns, '+c.cell('footnote error',100*float(last_failure['relative_error']),'1.2')+'%')
    return c.finish()

if __name__=='__main__':
    sys.exit(main())
