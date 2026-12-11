"""Print the port-coupling table whose ranges Section VI quotes; it is not printed in the paper."""
import sys
from _checks import Checks, rows

PRINTED = [
 ('0.5','5025',('9.7','41.6'),'--',('0.27','1.59'),('0.21','2.58')),
 ('1.0','4144',('2.4','19.5'),'--',('0.25','2.12'),('0.28','2.24')),
 ('1.5','2921',('0.40','9.70'),'52.6',('0.03','0.87'),('0.02','1.68')),
 ('2.0','1827',('0.26','10.4'),'26.3',('0.01','0.51'),('0.03','0.82')),
 ('2.5','1077',('0.13','7.15'),'20.0',('0.03','1.48'),('0.02','0.41')),
]


def main():
    c=Checks();cells=rows('coupling/n11_cells.csv');combined=rows('table2/combined.csv')
    print('Wire mm | Q_L | frozen port % | e_lin <=1% from ns | pencil port % | frozen with probes %')
    for depth,q,fr,linear,pe,probes in PRINTED:
        record='d'+depth
        groups=[]
        for route,channels in [('frozen','P'),('pencil','P'),('frozen','P+F')]:
            g=[r for r in cells if r['record']==record and r['route']==route and r['channels']==channels and r['table_judged']=='True']
            if channels=='P':g=[r for r in g if float(r['T_ns'])>=12.5]
            else:g=[r for r in g if float(r['T_ns'])>=10]
            groups.append(g)
        qs={float(r['Q']) for r in combined if r['record']==record}
        qtext=c.cell(record+' Q',next(iter(qs)),q) if qs else q+' [typed]'
        frozen=sorted(groups[0],key=lambda r:float(r['T_ns']))
        crossing=next((float(row['T_ns']) for i,row in enumerate(frozen) if all(r['e_lin'] and float(r['e_lin'])<=.01 for r in frozen[i:])),None)
        if linear=='--':
            lin=c.equal(record+' e_lin crossing','--' if crossing is None else f'{crossing:.1f}','--')
        elif crossing is None:
            lin='not found';c.failures.append(record+' e_lin crossing not found; printed '+linear)
        else:lin=c.cell(record+' e_lin crossing',crossing,linear)
        rendered=[]
        for label,g,targets in zip(('frozen','pencil','probes'),groups,(fr,pe,probes)):
            values=[100*float(r['relative_error']) for r in g]
            rendered.append('--'.join(c.cell(record+' '+label+' '+side,v,p) for side,v,p in zip(('min','max'),(min(values),max(values)),targets)))
        print(depth+' | '+qtext+' | '+rendered[0]+' | '+lin+' | '+rendered[1]+' | '+rendered[2])
    return c.finish()

if __name__=='__main__':
    sys.exit(main())
