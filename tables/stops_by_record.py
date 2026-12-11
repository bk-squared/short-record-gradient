"""Extra table: stops by record; not printed."""
import sys
from _checks import Checks, load, rows

OTHER = [
 ('case1',('1.04','11.36'),('<0.01','3.81'),('0.0144','72.3'),('0.992','1.002')),
 ('case4',('1.19','4.70'),('0.03','0.87'),('5.21','66.9'),('1.005','1.010')),
 ('d1.0',('1.02','6.59'),('0.01','1.97'),('1.06','73.5'),('1.009','1.014')),
 ('d1.5',('0.98','6.27'),('0.16','13.69'),('1.37','74.0'),('0.991','0.995')),
 ('d2.0',('1.07','7.83'),('0.02','7.60'),('0.354','71.7'),('1.007','1.013')),
 ('d2.5',('1.22','9.94'),('<0.01','15.07'),('0.0492','64.5'),('0.930','1.013')),
 ('case2',('2.24','5.09'),('0.01','0.21'),('3.79','34.9'),('1.007','1.012')),
 ('case5',('3.82','7.35'),('<0.01','0.37'),('0.905','16.8'),('1.587','1.691')),
 ('case3',('3.28','14.95'),('<0.01','0.34'),('0.000511','16.3'),('1.000','1.012')),
]


def main():
    c=Checks()
    combined=rows('table2/combined.csv');cavity=load('table2/case2_samecount.json')['rows_a'];patch=load('table2/samecount.json')['windows']
    print('Other records | stop range | magnitude error dB range | sensitivity error % range | error/estimate range')
    for record,tt,mm,ee,rr in OTHER:
        group=[r for r in combined if r['record']==record and r['in_range']=='True']
        values=[[float(r[k])*scale for r in group] for k,scale in [('alpha_T',1),('magnitude_error_db',1),('epsilon_g',100),('ratio',1)]]
        if record=='case2':
            values[2]=[100*r['same_count']['epsilon_g'] for r in cavity]
            values[3]=[r['same_count']['epsilon_g_over_estimate'] for r in cavity]
        if record=='case5':
            values[2]=[100*w['stop']['same_count']['epsilon_g'] for w in patch]
            values[3]=[w['stop']['same_count']['epsilon_over_estimate'] for w in patch]
        rendered=[]
        for field,array,printed in zip(('time','magnitude','error','ratio'),values,(tt,mm,ee,rr)):
            rendered.append('--'.join(c.cell(record+' '+field+' '+side,v,p) for side,v,p in zip(('min','max'),(min(array),max(array)),printed)))
        print(record+' | '+' | '.join(rendered))
    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
