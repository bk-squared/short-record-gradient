"""Copy the original tutorial receipt beside the stage-1 reference."""
import argparse
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).resolve().parent / 'inputs/tutorial.json', a.out / 'tutorial.json')


if __name__ == '__main__':
    main()
