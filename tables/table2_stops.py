"""Print Table II: cavity criteria, patch and notch port-signal stops."""
import sys
from _checks import Checks, load, rows


def main():
    c=Checks();print('Criterion | stop alpha T | magnitude error dB | sensitivity error % | estimate %')
    extra=rows('energy_stop_cavity_extra.csv');first=rows('energy_stop_cavity_stops.csv')
    for threshold,targets in [('-30',('1.035','0.50','72.3','72.3')),('-40',('1.918','0.21','42.9','42.9')),('-50',('2.860','0.08','22.1','22.1')),('-60',('3.849','0.03','10.3','10.3'))]:
        r=next(r for r in (first if threshold in ('-30','-40') else extra) if r['threshold_db']==threshold)
        values=[float(r['T_over_tau']),float(r['S11_magnitude_error_db']),100*float(r['gradient_relative_error']),100*float(r['estimate'])]
        print('rfx cavity energy '+threshold+' | '+' | '.join(c.cell(threshold+' '+str(i),v,p) for i,(v,p) in enumerate(zip(values,targets))))
    for r,targets in zip(rows('stop_summary.csv'),[('2.722','0.09','24.5','24.5'),('6.46','0.55','1.4','1.2'),('19','<0.001','<0.02','n/a')]):
        import math
        t=float(r['T40_over_tau']);values=[t,float(r['feature_magnitude_error_db']),100*float(r['feature_gradient_relative_error']),100*(1+t)*math.exp(-t)]
        print(r['structure']+' port signal | '+' | '.join('n/a' if p=='n/a' else c.cell(r['structure']+' '+str(i),v,p) for i,(v,p) in enumerate(zip(values,targets))))
    dft=load('dft_stop_cavity.json')
    for name,targets in [('band_a',('4.401','0.02','6.6','6.6')),('band_b',('3.465','0.05','14.0','14.0'))]:
        r=dft[name];values=[r['T_over_tau'],r['S11_err_db'],100*r['grad_rel_err'],100*r['estimate']]
        print('DFT '+name+' | '+' | '.join(c.cell(name+' '+str(i),v,p) for i,(v,p) in enumerate(zip(values,targets))))
    return c.finish()

if __name__=='__main__':
    sys.exit(main())
