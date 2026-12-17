"""Project the box readings to the two public tables and report the time ratios."""

import argparse
import csv
import json
from math import exp, pi
from pathlib import Path


def reduce_pair(row):
    """Return half widths in MHz and spacing in mean half widths."""
    f1, f2 = (1000 * float(row[f"f{k}_GHz"]) for k in (120, 210))
    w1 = f1 / (2 * float(row["Q120"]))
    w2 = f2 / (2 * float(row["Q210"]))
    return dict(
        width120_MHz=w1,
        width210_MHz=w2,
        spacing_MHz=f2 - f1,
        spacing_half_widths=2 * (f2 - f1) / (w1 + w2),
    )


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def project(root, destination):
    def load(name):
        return json.loads((root / name).read_text())

    summaries = Path("summaries")
    rows, modes, ratios = [], [], {}

    def add(case, group, dx, delta, rho, reading, solver="rfx"):
        metrics = reading["metrics"]
        if metrics["L"]["bound"] != "exact" or reading.get("complete") is False or reading.get("smoke"):
            raise ValueError(f"Incomplete or censored time ratio for {case} {solver} {dx}")
        value = metrics["L"]["value"]
        ratios[case, solver, dx] = exp(value)
        rows.append(
            dict(
                case=case,
                group=group,
                solver=solver,
                mesh_mm=dx,
                delta=format(delta, ".2f" if case == "control" else ".3f"),
                rho=format(rho, ".1f" if rho >= 10 else ".2f" if rho >= 2 else ".3f"),
                L=f"{value:.3f}",
            )
        )

    control = load("control/table.json")
    add("control", "control", "0.5", control["delta"], control["rho"], load(summaries / "C0.json"))
    for i, case in enumerate(load("spacing/summary.json")["cases"], 1):
        group = "same-cavity" if i == 2 else "spacing"
        add(
            f"B-ii-{i}",
            group,
            "0.5",
            case["pair_delta"],
            case["ds_ratio"],
            load(summaries / f"bii-{i}.json"),
        )
    c2 = load(summaries / "C2-reference.json")
    add("C2", "same-cavity", "0.5", c2["delta"], c2["rho"], load(summaries / "C2.json"))

    comparison = load("comparison/comparison.json")
    c1 = load(summaries / "C1-reference.json")
    for dx in ("0.5", "0.25", "0.125"):
        if dx == "0.5":
            analysis = c1
            reading = load(summaries / "C1.json")
            frequencies, quality = (comparison["rfx"][k] for k in ("f_hz", "Q"))
        else:
            analysis = load(summaries / f"analyse-{dx}.json")
            reading = load(summaries / f"read-{dx}.json")
            if analysis["dx_mm"] != float(dx) or reading["dx_mm"] != float(dx):
                raise ValueError(f"Mesh mismatch at {dx} mm")
            frequencies, quality = ([p[k] for p in analysis["pair"]] for k in ("f_hz", "loaded_Q"))
        if not analysis["reference_ok"] or analysis["dt"] != reading["dt"]:
            raise ValueError(f"Invalid C1 reference at {dx} mm")
        add("C1", "same-cavity", dx, analysis["delta"], analysis["rho"], reading)
        t1 = reading["ladder"]["T_1"]
        tp = reading["metrics"]["T_c"]["P"]["n"]
        ns = reading["dt"] * 1e9
        modes.append(
            dict(
                mesh_mm=dx,
                f120_GHz=f"{frequencies[0] / 1e9:.5f}",
                f210_GHz=f"{frequencies[1] / 1e9:.5f}",
                Q120=f"{quality[0]:.1f}",
                Q210=f"{quality[1]:.1f}",
                T1_ns=f"{t1 * ns:.2f}",
                Tp_ns=f"{tp * ns:.2f}",
            )
        )

    native = comparison["openems"]
    s1, s2 = (complex(*pole) for pole in native["s"])
    delta = abs(s1 - s2) * (4 * c1["t_off_steps"] * c1["dt"]) / (4 * pi)
    add("C1", "same-cavity", "0.5", delta, native["rho"], load("openems/read.json"), "openEMS")
    write_csv(destination / "near_degenerate_modes.csv", modes)
    write_csv(destination / "near_degenerate_stage1.csv", rows)
    return ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--runs", type=Path, default=Path("runs/boxes"), help="study 29 run directory")
    source.add_argument("--data", type=Path, help="read existing CSVs without running the projection")
    parser.add_argument("--destination", type=Path, default=Path("runs/reduced/data"))
    parser.add_argument("--out", type=Path, default=Path("runs/near_degenerate.csv"))
    args = parser.parse_args()
    ratios = {} if args.data else project(args.runs, args.destination)
    folder = args.data or args.destination
    with (folder / "near_degenerate_modes.csv").open() as stream:
        modes = {r["mesh_mm"]: r for r in csv.DictReader(stream)}
    with (folder / "near_degenerate_stage1.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        key = row["case"], row["solver"], row["mesh_mm"]
        row["time_ratio"] = ratios[key] if ratios else exp(float(row["L"]))
        if row["case"] == "C1" and row["solver"] == "rfx":
            pair = modes[row["mesh_mm"]]
            row.update(pair, **reduce_pair(pair))
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
