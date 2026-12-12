"""Check the six corrected pencil-derivative cells against their stated values, in percent."""
import sys
from _checks import rows
from text_values import matches

PRINTED = [('P', 52.6, '0.355'), ('P+F', 5., '6.00'), ('P+F', 20., '1.23'),
           ('P+F', 25., '0.326'), ('P+F', 26.3, '0.350'), ('P+F', 52.6, '0.350')]


def main():
    cells = [r for r in rows('coupling/n11_cells.csv') if r['record'] == 'd0.5' and r['route'] == 'pencil']
    failures = []
    for channels, time, printed in PRINTED:
        cell = min((r for r in cells if r['channels'] == channels), key=lambda r: abs(float(r['T_ns']) - time))
        if abs(float(cell['T_ns']) - time) > .05:
            failures.append(f'{channels} {time} ns: no matching cell')
            continue
        value = 100 * float(cell['relative_error'])
        if matches(value, printed):
            print(f'OK corrected pencil {channels}, {time} ns: {value:.12g} %, printed {printed} %')
        else:
            failures.append(f'{channels} {time} ns: computed {value:.12g} %, printed {printed} %')
    for failure in failures:
        print('MISMATCH ' + failure)
    print(f'Corrected pencil: 6 comparisons; {len(failures)} mismatches')
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
