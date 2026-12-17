"""Evaluate the stopping-rule and fixed-duration square designs and compare their poles."""
import argparse
import csv
import json
from pathlib import Path
import sys


def differences(rule, fixed):
    """Signed and absolute differences of the independently evaluated pole coordinates."""
    signed = {key: rule[key] - fixed[key] for key in ('split_frozen_alpha', 'centre_halfwidths')}
    return dict(rule_minus_fixed=signed, absolute={k: abs(v) for k, v in signed.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rule', required=True, type=Path)
    parser.add_argument('--fixed', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'twopole_square'))
    from n5_eval import evaluate, mean_end

    rule = json.loads(args.rule.read_text())
    with args.fixed.open() as stream:
        fixed = list(csv.DictReader(stream))
    if rule['stopped'] or rule['evaluations'] != 81 or [int(r['iteration']) for r in fixed] != list(range(81)):
        raise ValueError('Both optimizations must finish evaluations 0 through 80')
    a = evaluate(np.asarray(rule['mean_last_ten'], np.float32), args.out / 'rule')
    b = evaluate(np.asarray(mean_end(fixed), np.float32), args.out / 'fixed')
    (args.out / 'differences.json').write_text(json.dumps(differences(a, b), indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
