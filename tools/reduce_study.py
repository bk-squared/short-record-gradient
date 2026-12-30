"""Project fresh results onto the file names and columns used by the public readers."""
import argparse
import csv
import json
import runpy
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def endpoints(paths):
    """Compare last-ten design means with the paired long-duration arm."""
    with Path(paths[0]).open(newline="") as stream:
        values = {row["arm"]: row for row in csv.DictReader(stream)}
    with Path(paths[1]).open(newline="") as stream:
        continued = {row["arm"]: row for row in csv.DictReader(stream)}
    if set(continued) != {"a1_half", "b_over", "b_under", "b_half"}:
        raise ValueError("Missing or unexpected iteration-120 endpoint")
    values.update(continued)
    for arm, value in read(paths[2])["arms"].items():
        values["base_" + arm] = value
    for name, row in values.items():
        left, right = name.split("_", 1)
        pair = left if left == "base" else right
        shift = None
        if left == "a1" or name == "base_A1":
            other = values["base_B" if left == "base" else "b_" + pair]
            shift = float(row["delta_over_alpha"]) - float(other["delta_over_alpha"]) - 1.238
        yield dict(arm=name, pair=pair, end_centre_halfwidths=row["centre_halfwidths"],
                   end_delta_over_alpha=row["delta_over_alpha"], shift_minus_1p238=shift)


def tabulate(paths):
    for path in paths:
        if Path(path).suffix == ".json":
            yield from read(path)["rows"]
            continue
        with Path(path).open(newline="") as stream:
            yield from csv.DictReader(stream)


def project(target, paths, out):
    """Use distributed CSV headers for schema only. All values come from the new run."""
    dest = out / target
    dest.parent.mkdir(parents=True, exist_ok=True)
    if target == "coupling/n11_cells.csv":
        from regenerate import n11_numeric, n11_cells
        dest.write_bytes(n11_cells(n11_numeric(Path(paths[0]).parent)))
    elif target.startswith("one_pole_dense/curve_"):
        reduce_curve = runpy.run_path("sim/one_pole_dense/reduce.py")["reduce_curve"]
        reduce_curve(Path(paths[0]), dest)
    elif target.startswith("one_pole_dense/"):
        dest.write_bytes(Path(paths[0]).read_bytes())
    elif dest.suffix == ".csv":
        with (Path("data") / target).open(newline="") as stream:
            columns = next(csv.reader(stream))
        rows = endpoints(paths) if target == "supplementary/optimizer_starts/ends.csv" else tabulate(paths)
        with dest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            count = 0
            for row in rows:
                writer.writerow({key: row[key] for key in columns})
                count += 1
            if not count:
                raise ValueError(f"No rows for {target}")
    else:
        value = read(paths[0])
        if target.startswith("supplementary/single_pole_meshes/"):
            value = {k: value[k] for k in ("half_width_hz", "map", "results")}
        dest.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--out", type=Path, default=Path("runs/reduced/data"))
    args = parser.parse_args()
    recipe = read("tools/chains.json")["projections"][args.study]
    for target, paths in recipe.items():
        project(target, paths, args.out)


if __name__ == "__main__":
    main()
