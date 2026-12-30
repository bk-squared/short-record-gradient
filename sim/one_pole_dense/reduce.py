"""Keep a uniform sample, the largest shifts and the last crossings."""
import argparse
import csv
from pathlib import Path


def reduce_curve(source, destination, sampled_tail=False):
    with source.open(newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = list(reader)
    times = [float(row[0]) for row in rows]
    keep = {0}
    keep.update(i for i, t in enumerate(times) if (i + 2) % 20 == 0 or (sampled_tail and t > 2))
    for column in (1, 2, 3):
        shifts = [abs(float(row[column])) for row in rows]
        for start in (1, 1.5, 2):
            indices = (i for i, t in enumerate(times) if t >= start - 1e-9)
            keep.add(max(indices, key=shifts.__getitem__))
    for bound in (0.01, 0.016):
        above = [i for i, row in enumerate(rows) if max(abs(float(row[1])), abs(float(row[2]))) > bound]
        if above:
            keep.add(above[-1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows[i] for i in sorted(keep))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--sampled-tail', action='store_true',
                        help='input already keeps only every twentieth line after two decay times')
    args = parser.parse_args()
    reduce_curve(args.source, args.destination, args.sampled_tail)
