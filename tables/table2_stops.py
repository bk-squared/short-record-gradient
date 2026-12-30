"""Print Table II and compare the stopping times quoted in Section V-A."""
import math
import sys

from _checks import Checks, load, rows


def comparisons():
    extra = rows('energy_stop_cavity_extra.csv')
    first = rows('energy_stop_cavity_stops.csv')
    for threshold, targets in [('-30', ('1.035', '0.50', '72.3', '72.3')),
                               ('-40', ('1.918', '0.21', '42.9', '42.9')),
                               ('-50', ('2.860', '0.08', '22.1', '22.1')),
                               ('-60', ('3.849', '0.03', '10.3', '10.3'))]:
        source = first if threshold in ('-30', '-40') else extra
        r = next(r for r in source if r['threshold_db'] == threshold)
        values = (float(r['T_over_tau']), float(r['S11_magnitude_error_db']),
                  100*float(r['gradient_relative_error']), 100*float(r['estimate']))
        yield 'Cavity energy ' + threshold, values, targets

    port = {r['structure']: r for r in rows('stop_summary.csv')}

    def signal(name):
        r = port[name]
        t = float(r['T40_over_tau'])
        return (t, float(r['feature_magnitude_error_db']), 100*float(r['feature_gradient_relative_error']),
                100*(1+t)*math.exp(-t))

    yield 'Cavity port signal', signal('C'), ('2.722', '0.09', '24.5', '24.5')
    dft = load('dft_stop_cavity.json')
    for label, name, targets in [('DFT near TM110', 'band_a', ('4.401', '0.02', '6.6', '6.6')),
                                 ('DFT band', 'band_b', ('3.465', '0.05', '14.0', '14.0'))]:
        r = dft[name]
        values = (r['T_over_tau'], r['S11_err_db'], 100*r['grad_rel_err'], 100*r['estimate'])
        yield label, values, targets
    yield 'Patch port signal', signal('P'), ('6.46', '0.55', '1.4', '1.2')
    yield 'Notch filter port signal', signal('N'), ('19', '<0.001', '<0.02', '--')


def times():
    ports = {r['structure']: float(r['T40_over_tau']) for r in rows('stop_summary.csv')}
    energy = next(r for r in rows('energy_stop_cavity_extra.csv') if r['threshold_db'] == '-50')
    dft = load('dft_stop_cavity.json')
    yield 'Cavity port', ports['C'], '2.7'
    yield '40 dB decay', 40*math.log(10)/20, '4.6'
    yield 'Patch port', ports['P'], '6.5'
    yield 'Energy at -50 dB', float(energy['T_over_tau']), '2.9'
    yield 'All energy in one mode', -float(energy['threshold_db'])*math.log(10)/20, '5.8'
    yield 'DFT band', dft['band_b']['T_over_tau'], '3.47'
    yield 'DFT near TM110', dft['band_a']['T_over_tau'], '4.40'


def main():
    c = Checks()
    print('Criterion | stop alpha T | magnitude error dB | sensitivity error % | estimate %')
    for label, values, targets in comparisons():
        cells = ['--' if target == '--' else c.cell(f'{label} {i}', value, target)
                 for i, (value, target) in enumerate(zip(values, targets))]
        print(label + ' | ' + ' | '.join(cells))
    print('Section V-A | time in decay times')
    for label, value, target in times():
        print(label + ' | ' + c.cell(label, value, target))
    return c.finish()


if __name__ == '__main__':
    sys.exit(main())
