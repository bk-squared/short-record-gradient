"""Acquire one shift or analyse and read a refined C1 mesh."""

import argparse

SHIFTS = {"0": 0.0, "+h": 1e-4, "-h": -1e-4, "+2h": 2e-4, "-2h": -2e-4}
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", required=True, choices=("smoke", "record", "analyse", "read"))
    p.add_argument("--dx", required=True, type=float, choices=(0.25, 0.125))
    p.add_argument("--shift", choices=tuple(SHIFTS))
    p.add_argument("--rows", type=int)
    args = p.parse_args()

    if (args.step == "record") != (args.shift is not None):
        p.error("--shift is required only for record")
    if args.rows is not None and (args.step != "read" or args.rows < 1):
        p.error("--rows must be positive and used only with read")
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import scene_mesh as mesh
import acquire_pair as pair_run

from acquire_pair import core, modes, reader, rules

OUT = Path("runs/boxes/summaries")


def setup(dx):
    plan = json.loads(pair_run.PLAN.read_text())
    p = dict(plan["requested"][1]["params"])
    p.update(port_x_mm=6.0, port_y_mm=6.0, block=(5.0, 7.0, 18.0, 20.0), n_bins=21)
    d = mesh.build(mesh.Params(**p), dx)
    dt = d.sim._build_realized_grid().dt
    off, details = modes.scene.source_end(d, int(np.ceil(20e-9 / dt)))
    n, placement = core.choose_long(np.asarray(d.freqs), dt, minimum_s=40 * off * dt)
    return d, dt, off, details, n, placement


def folder(dx):
    return pair_run.REF / ("mesh-" + str(dx))


def record_one(d, n, dest, shift):
    dest.mkdir(parents=True, exist_ok=True)
    names = [core.stem(shift) + ext for ext in (".npz", ".json")]
    if any((dest / name).exists() for name in names):
        raise FileExistsError("record or metadata already exists")

    with tempfile.TemporaryDirectory(prefix=".records-", dir=dest) as tmp:
        prior = core.SHIFTS
        try:
            core.SHIFTS = (shift,)
            core.record(d, n, Path(tmp) / "record")
        finally:
            core.SHIFTS = prior
        for name in names:
            shutil.move(str(Path(tmp) / "record" / name), str(dest / name))
    for name in names:
        path = dest / name
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        print("SHA256", digest.hexdigest(), path, flush=True)


def load_records(d, n, dest):
    records, metas = [], []
    for shift in core.SHIFTS:
        path = dest / core.stem(shift)
        meta = json.loads(Path(str(path) + ".json").read_text())
        core.require_float64(meta["field_dtypes"], meta["series_dtypes"])
        if meta["n"] != n or meta["s"] != shift or meta["design"] != core.poles.safe(d.selection):
            raise ValueError("record metadata does not match design")
        with np.load(Path(str(path) + ".npz"), allow_pickle=False) as f:
            records.append({k: f[k] for k in f.files})
        metas.append(meta)
    return records, metas


def analyse(dx, setup_result):
    d, dt, off, details, n, placement = setup_result
    root = folder(dx)
    records, metas = load_records(d, n, root / "records")
    result = modes.analyse(d, records, metas, off, placement, pair_run.MULTIPLIERS)
    row = result["rows"][2]
    pair = [modes.expected(row, asdict(d.params), m)[0] for m in ((1, 2), (2, 1))]
    delta = abs(pair[0]["s"] - pair[1]["s"]) * row["T_s"] / (4 * np.pi) if all(pair) else None
    rho = abs(pair[0]["ds"]) / abs(pair[1]["ds"]) if all(pair) else None
    bands = [
        [q for q in r["poles"] if d.params.band_hz[0] <= q["f_hz"] <= d.params.band_hz[1]]
        for r in (row, result["rows"][-1])
    ]
    inc = np.abs(result["reference"]["a_inc"])
    floor = float(inc.min() / inc.max())
    checks = dict(
        h=result["reference"]["derivative_2h_relative"] <= 0.01,
        rule_a=result["reference"]["acceptance_a"]["passed"],
        delta=delta is not None and 0.545 * 0.8 <= delta <= 0.545 * 1.2,
        rho=rho is not None and 0.7 <= rho <= 1.4,
        q=bool(bands[0] and bands[1]) and all(q["loaded_Q"] <= 300 for band in bands for q in band),
        floor=floor >= 0.01,
    )
    summary = dict(
        case="C1",
        dx_mm=dx,
        n=n,
        dt=dt,
        T_L_s=n * dt,
        t_off_steps=off,
        source_end=details,
        placement=placement,
        pair=pair,
        delta=delta,
        rho=rho,
        band_Q=[[q["loaded_Q"] for q in band] for band in bands],
        incident_floor=floor,
        reference=result["reference"],
        checks=checks,
        reference_ok=checks["h"] and checks["rule_a"],
        counts=all(checks[k] for k in ("delta", "rho", "q", "floor")),
    )
    core.write(root / "summary.json", summary)
    OUT.mkdir(parents=True, exist_ok=True)
    core.write(OUT / ("analyse-" + str(dx) + ".json"), summary)
    print("ANALYSE", json.dumps(core.poles.safe(summary)), flush=True)


def reading(dx, setup_result, count):
    root = folder(dx)
    case = pair_run.load_new(root.name, setup_result)
    case["name"] = "C1"
    ladder = reader.ladder(case)
    selected = ladder["rows"] if count is None else ladder["rows"][:count]
    if not selected:
        raise ValueError("--rows must be positive")
    complete = len(selected) == len(ladder["rows"])
    start = time.monotonic()
    cap = ladder["T_max"] if complete else selected[-1]
    result = reader.read_case(case, selected, cap=cap)
    metrics = rules.metrics(result["rows"], ladder["T_1"], cap)
    elapsed = time.monotonic() - start
    summary = dict(
        case="C1",
        dx_mm=dx,
        dt=case["dt"],
        ladder=ladder,
        rows_read=selected,
        complete=complete,
        cap_used=cap,
        T_c=result["T_c"],
        metrics=metrics,
        partial_results_not_decision_ready=not complete,
        rows_to_16000=[
            {
                k: r.get(k)
                for k in (
                    "n",
                    "e_S64",
                    "e_J",
                    "e_F",
                    "e_P",
                    "e_Pprime",
                    "P_counts",
                    "P_cannot_judge",
                    "P_counts_match",
                    "failures",
                )
            }
            for r in result["rows"]
            if r["n"] <= 16000
        ],
        elapsed_s=elapsed,
        seconds_per_row=elapsed / len(selected),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("read-" + str(dx) + ".json")
    core.write(path, summary)
    if path.stat().st_size >= 1000000:
        raise ValueError("summary exceeds 1 MB")
    print("SECONDS_PER_ROW", elapsed / len(selected), flush=True)
    print("SUMMARY", json.dumps(core.poles.safe(summary)), flush=True)


def main(args):
    start = time.monotonic()
    core.scene.check_revision()
    data = setup(args.dx)
    d, dt, off, details, n, placement = data
    if args.step == "smoke":
        print(
            "SMOKE",
            json.dumps(
                core.poles.safe(
                    dict(
                        dx_mm=args.dx,
                        block_ranges=d.block_ranges,
                        port_cells=d.port_cells,
                        dt_s=dt,
                        n=n,
                        t_off_steps=off,
                        t_off_s=off * dt,
                        placement=placement,
                    )
                )
            ),
            flush=True,
        )
    elif args.step == "record":
        record_one(d, n, folder(args.dx) / "records", SHIFTS[args.shift])
    elif args.step == "analyse":
        analyse(args.dx, data)
    else:
        reading(args.dx, data, args.rows)
    print("WALL_S", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(args)
