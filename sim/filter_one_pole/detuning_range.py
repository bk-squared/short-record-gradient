"""Measure the five off-resonance designs in units of the initial half-width."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads((args.source / 'frozen.json').read_text())
    with (args.source / 'arm_A.csv').open() as stream:
        frequencies = {int(r['iteration']): float(r['f_hz']) for r in csv.DictReader(stream)}
    offsets = {i: (frequencies[i] - frozen['target_hz']) / frozen['HWHM_start_hz']
               for i in (0, 7, 11, 13, 40)}
    result = dict(offset_halfwidths=offsets, min_halfwidths=min(offsets.values()),
                  max_halfwidths=max(offsets.values()))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
