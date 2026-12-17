"""Data readers for Tables I–III and extra tables; comparisons at printed precision."""
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data'


def rows(name):
    with (DATA/name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def load(name):
    return json.loads((DATA/name).read_text())


class Checks:
    def __init__(self):
        self.failures = []
        self.count = 0

    def cell(self, label, value, printed, style='fixed'):
        self.count += 1
        target = printed.lstrip('<>=≤≥')
        if style == 'sci':
            rendered = f'{value:.1e}'
        elif style == 'sig':
            from decimal import Decimal
            number = Decimal(str(value))
            digits = len(target.replace('.', '').lstrip('0'))
            places = digits - 1 - number.adjusted() if number else digits - 1
            rendered = format(number.quantize(Decimal(1).scaleb(-places)), 'f')
        else:
            places = len(target.split('.')[1]) if '.' in target else 0
            rendered = f'{value:.{places}f}'
        if printed.startswith(('<', '≤')):
            same = value < float(target) if printed[0] == '<' else value <= float(target) or abs(value-float(target)) <= 1e-15
        elif printed.startswith(('>', '≥')):
            same = value > float(target) if printed[0] == '>' else value >= float(target) or abs(value-float(target)) <= 1e-12*abs(float(target))
        else:
            same = rendered == target
        if not same:
            self.failures.append(f'{label}: computed {value:.16g}; printed {printed}')
        return printed if same else f'{rendered} [printed {printed}: MISMATCH]'

    def equal(self, label, actual, printed):
        self.count += 1
        if actual != printed:
            self.failures.append(f'{label}: computed {actual}; printed {printed}')
        return str(actual)

    def finish(self):
        for failure in self.failures:
            print('MISMATCH ' + failure)
        print(f'{self.count} checks; {len(self.failures)} mismatches')
        return bool(self.failures)
