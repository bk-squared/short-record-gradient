"""Acquire the three 0.5 mm spacing cases in the supplied design order."""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()

import numpy as np
import records as core
from records import scene
from analyse_modes import analyse, expected

MULTIPLIERS = (2, 3, 4, 6, 8, 12, 16, 20)
OUT = Path("runs/boxes/spacing")
PLAN = Path(__file__).with_name("designs.json")


def run_case(item, out):
    name, p = item
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    d = scene.build(p)
    dt = d.sim._build_realized_grid().dt
    off, details = scene.source_end(d, int(np.ceil(20e-9 / dt)))
    n, placement = core.choose_long(np.asarray(d.freqs), dt, minimum_s=40 * off * dt)
    assert n > 20 * off
    x = (np.arange(*p.block[0]) + 0.5) * scene.DX
    y = (np.arange(*p.block[1]) + 0.5) * scene.DX
    modes = [(1, 2), (2, 1)]
    weights = [
        float(
            np.mean(np.sin(np.pi * m * x / (p.a_mm * 0.001)) ** 2)
            * np.mean(np.sin(np.pi * k * y / (p.b_mm * 0.001)) ** 2)
        )
        for m, k in modes
    ]
    start = time.perf_counter()
    core.write(
        folder / "plan.json",
        dict(
            params=asdict(p),
            selection=d.selection,
            dt=dt,
            n=n,
            t_off_steps=off,
            t_off_s=off * dt,
            placement=placement,
        ),
    )
    records, meta = core.record(d, n, folder / "records")
    result = analyse(d, records, meta, off, placement)
    result.update(
        name=name,
        expected_modes=modes,
        record_source=str(folder / "records"),
        record_timing=meta,
        source_end_details=details,
        block_analytic=dict(cell_center_energy=weights, first_over_second=weights[0] / weights[1]),
        wall_s=time.perf_counter() - start,
    )
    assert result["source_floor_passed"], ("incident floor", name, result["source_grid_floor"])
    core.write(folder / "analysis.json", result)
    print("CASE", name, "finished", result["wall_s"], flush=True)
    return result


def summarize(r):
    p = r["params"]
    name = r["name"]
    bi = name.startswith("Bii-")
    band = []
    for wi, row in enumerate(r["rows"]):
        for q in row["poles"]:
            if p["band_hz"][0] <= q["f_hz"] <= p["band_hz"][1]:
                band.append(
                    dict(
                        window=str(MULTIPLIERS[wi]) if wi < len(MULTIPLIERS) else "long",
                        f_hz=q["f_hz"],
                        alpha=q["alpha"],
                        Q=q["loaded_Q"],
                    )
                )

    accepted_band = [q for q in band if q["window"] in ("4", "long")]
    qpass = bool(accepted_band) and all(q["Q"] <= 300 for q in accepted_band)
    z = dict(
        name=name,
        params=p,
        selection=r["selection"],
        t_off_s=r["t_off_s"],
        T_L_s=r["T_L_s"],
        placement=r["placement"],
        reference=r["reference"],
        source_grid_floor=r["source_grid_floor"],
        block_analytic=r["block_analytic"],
        band_modes=band,
        all_band_Q_le_300=qpass,
    )
    if bi:
        pair = [expected(r["rows"][2], p, m)[0] for m in ((1, 2), (2, 1))]
        delta = (
            abs(pair[0]["s"] - pair[1]["s"]) * r["rows"][2]["T_s"] / (4 * np.pi) if all(pair) else None
        )
        ratio = abs(pair[0]["ds"]) / abs(pair[1]["ds"]) if all(pair) else None
        target = {24.5: 0.3, 25.0: 0.6, 26.5: 1.2}[p["b_mm"]]
        z.update(
            pair=pair,
            pair_delta=delta,
            ds_ratio=ratio,
            delta_target=target,
            delta_pass=delta is not None and abs(delta / target - 1) <= 0.2,
        )
    return z


def main():
    scene.check_revision()
    cases = []
    for item in core.load_json(PLAN)["requested"]:
        folder = OUT / item["name"]
        result = run_case((item["name"], scene.Params(**item["params"])), OUT)
        files = [folder / "analysis.json", *sorted((folder / "records").iterdir())]
        core.write(folder / "checksums.json", {str(p): core.sha(p) for p in files})
        cases.append(summarize(result))
    core.write(OUT / "summary.json", dict(cases=cases))


if __name__ == "__main__":
    main()
