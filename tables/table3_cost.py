"""Check Table III against the dense simulation times, including both patch conditions."""
import sys
from _checks import Checks
from _dense import table3

PRINTED = {
    'rfx cavity Q5025': ('262.9', '46.3', '37.7'),
    'rfx cavity Q2607': ('136.4', '≤52.6', '≥17.2'),
    'Meep Qd3000': ('156.9', '≤15.7', '≥66.4'),
    'Meep Qd1000': ('52.3', '≤8.48', '≥40.9'),
    'Meep Qd300': ('15.7', '≤8.48', '≥12.2'),
    'rfx patch': ('2.6', '5.3', '3.3'),
}


def main():
    c = Checks()
    print('Solver, structure | 1/alpha (ns) | T (ns) | 6.64/(alpha T)')
    for label, tau, t, factor in table3():
        cells = [c.cell(label + ' ' + field, value, target)
                 for field, value, target in zip(('tau', 'T', 'shortening'), (tau, t, factor), PRINTED[label])]
        print(label + ' | ' + ' | '.join(cells))
    print('T is the time from which the extrapolated sensitivity stays within 1%.')
    print('≤ denotes an upper bound set by the times tested. On the patch, T also requires |S11| within 0.05 dB.')
    return c.finish()


if __name__ == '__main__':
    sys.exit(main())
