"""Re-judge each law row against the declared one-percent reference bar.

Reads law.csv and reference_witness.json from a g8_run.py output folder and writes
declared_law.csv: the harness flags move to harness_counts and harness_reference_ok,
and counts and reference_ok are recomputed with the reference accepted when every
value and gradient relative difference of the witness is below 0.01 and a row
counted when its measured error is at least ten times the reference floor.
"""

import argparse
import csv
import json
from pathlib import Path


def declare(run):
    rows = list(csv.DictReader((run / "law.csv").open(newline="")))
    witness = json.loads((run / "reference_witness.json").read_text())
    ok = all(v < .01 for k in ("value_relative", "gradient_relative") for v in witness[k])
    out = [dict(r, harness_counts=r["counts"], harness_reference_ok=r["reference_ok"],
                counts=str(ok and float(r["measured"]) >= 10 * float(r["floor"])),
                reference_ok=str(ok)) for r in rows]
    with (run / "declared_law.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    return ok, len(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="g8_run.py output folder")
    args = parser.parse_args()
    ok, n = declare(args.run)
    print(f"{args.run}: {n} rows, declared reference ok {ok}")


if __name__ == "__main__":
    main()
