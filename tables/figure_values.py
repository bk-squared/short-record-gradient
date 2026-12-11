"""Check the numerical statements accompanying Figs. 6 and 9."""
import math
import sys
from _checks import Checks, load, rows


def main():
    c = Checks()
    combined = [r for r in rows('table2/combined.csv') if r['in_range'] == 'True']
    cavity = {r['criterion']: r['same_count'] for r in load('table2/case2_samecount.json')['rows_a']}
    patch = {r['criterion']: r['stop']['same_count'] for r in load('table2/samecount.json')['windows']}
    high = []
    resolved = []
    low = []
    delayed = []
    for r in combined:
        error = float(r['epsilon_g'])
        if r['record'] == 'case2':
            error = cavity[r['criterion']]['epsilon_g']
        if r['record'] == 'case5':
            error = patch[r['criterion']]['epsilon_g']
            low.append(error / float(r['estimate']))
            delayed.append(patch[r['criterion']]['epsilon_over_estimate_F_D'])
        if float(r['Q']) >= 580:
            high.append(error / float(r['estimate']))
            if error > 0.01:
                resolved.append(error / float(r['estimate']))
    for label, value, target in [('stops', len(combined), 63), ('Q >= 580', len(high), 58),
                                 ('error > 1 percent', len(resolved), 48), ('patch stops', len(low), 5)]:
        c.equal('Fig. 6 ' + label, value, target)
    for label, values, targets in [
        ('Q >= 580 ratio', high, ('0.930', '1.014')),
        ('resolved ratio', resolved, ('0.981', '1.014')),
        ('stop time', [float(r['alpha_T']) for r in combined], ('0.98', '14.95')),
        ('patch ratio Eq. (3)', low, ('1.587', '1.691')),
        ('patch ratio Eq. (6)', delayed, ('1.040', '1.052')),
    ]:
        for side, value, target in zip(('min', 'max'), (min(values), max(values)), targets):
            print('Fig. 6 ' + label + ' ' + side + ': ' + c.cell(label + side, value, target))
    designs = {r['alpha_T']: r for r in rows('twopole_model/synthesis_designs.csv')}
    scan = {'inf', '6.6'} | {repr(round(1.0 + 0.25 * i, 2)) for i in range(29)}
    c.equal('synthesis durations', set(designs), scan)
    for time, expected in [
        ('1.0', {'kQe_change': '0.1555', 'Qe_change': '-0.5196', 'delta_k_QL': '1.5538',
                 'return_loss_db': '12.39', 'reflection_zero': '2.4823'}),
        ('2.0', {'kQe_change': '0.1216', 'Qe_change': '-0.1143', 'return_loss_db': '13.48',
                 'reflection_zero': '1.2418'}),
        ('inf', {'reflection_zero': '0.7071'}),
    ]:
        for field, target in expected.items():
            label = 'Fig. 9 ' + time + ' ' + field
            print(label + ': ' + c.cell(label, float(designs[time][field]), target))
    ordered = sorted((float(k), r) for k, r in designs.items() if k != 'inf')
    settled = lambda r: abs(float(r['kQe_change'])) < 0.01 and abs(float(r['return_loss_db']) - 20) < 0.1
    c.equal('Fig. 9 design within 1 % and 0.1 dB from', min(t for t, _ in ordered if all(settled(r) for u, r in ordered if u >= t)), 6.0)
    for field, expected in [('m', math.sqrt(11)/2), ('g', 1.5)]:
        c.equal('untruncated ' + field, abs(float(designs['inf'][field]) - expected) < 1e-6, True)
    return c.finish()


if __name__ == '__main__':
    sys.exit(main())
