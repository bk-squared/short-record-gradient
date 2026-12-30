"""Band error of each sensitivity at 6.64 decay times of the slowest pole, and the time for 1 %, for 36 filters."""
import argparse
import csv
from pathlib import Path

import numpy as np

from coupled_resonator import Filter, prototype

ORDERS = range(2, 11)
RETURN_LOSSES_DB = (None, 15, 20, 26)
RULE = 6.64
TOLERANCE = 0.01
FREQUENCIES = np.linspace(-1, 1, 401)
DECAY_TIMES = np.r_[np.arange(1, 6.6, .2), RULE, np.arange(6.8, 16.01, .1)]
FIELDS = ('filter', 'return_loss_db', 'order', 'response', 'parameter', 'kind', 'alpha_min',
          'error_at_rule', 'decay_times_for_1_percent')


def crossing(error):
    """Last time above the tolerance, interpolated in the logarithm of the error."""
    above = np.flatnonzero(error > TOLERANCE)
    if not len(above):
        return DECAY_TIMES[0]
    i = above[-1]
    if i == len(error) - 1:
        return np.inf
    share = np.log(error[i] / TOLERANCE) / np.log(error[i] / error[i + 1])
    return DECAY_TIMES[i] + (DECAY_TIMES[i + 1] - DECAY_TIMES[i]) * share


def study():
    rows, identity = [], 0.0
    rule = int(np.argmin(abs(DECAY_TIMES - RULE)))
    for loss in RETURN_LOSSES_DB:
        for order in ORDERS:
            model = Filter(prototype(order, loss))
            alpha = model.slowest_decay()
            for name, kind, derivative in model.parameters():
                responses = model.responses(derivative, FREQUENCIES, DECAY_TIMES / alpha)
                for response, (value, sensitivity, _, late) in responses.items():
                    error = abs(late).max(1) / abs(sensitivity).max()
                    rows.append(dict(zip(FIELDS, (
                        'Butterworth' if loss is None else 'Chebyshev', '' if loss is None else loss, order,
                        response, name, kind, repr(float(alpha)), repr(float(error[rule])),
                        repr(float(crossing(error)))))))
                if kind == 'external':
                    through, sensitivity = responses['S21'][:2]
                    product = responses['S11'][0] * through / (2 * model.r1)
                    identity = max(identity, abs(sensitivity - product).max() / abs(sensitivity).max())
    return rows, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, identity = study()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} sensitivities')
    for family in ('Chebyshev', 'Butterworth'):
        for kind in ('frequency', 'coupling', 'external'):
            chosen = [r for r in rows if r['filter'] == family and r['kind'] == kind]
            print(f"{family} {kind}: at most {100 * max(float(r['error_at_rule']) for r in chosen):.2f} % at "
                  f"{RULE}/alpha_min, 1 % by {max(float(r['decay_times_for_1_percent']) for r in chosen):.2f}/alpha_min")
    print(f'dS21/dR1 against S11 S21/(2 R1): largest relative difference {identity:.1e}')


if __name__ == '__main__':
    main()
