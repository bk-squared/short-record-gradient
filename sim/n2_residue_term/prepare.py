"""Stage the four published comparisons and the acquisition solver's ringdown implementation."""
import argparse
from pathlib import Path
from shutil import copyfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path("software/rfx-patch"))
    parser.add_argument("--out", type=Path, default=Path("runs/residue"))
    args = parser.parse_args()
    dest = args.out / "comparators"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("patch_law", "openems_law", "meep_law_round5", "meep_law_round6_q3000"):
        copyfile(Path("data") / (name + ".csv"), dest / (name + ".csv"))
    copyfile(args.checkout / "rfx/_ringdown_jax.py", args.out / "frozen_ringdown_jax.py")


if __name__ == "__main__":
    main()
