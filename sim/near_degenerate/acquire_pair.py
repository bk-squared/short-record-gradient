"""Acquire and read C1 or C2, or evaluate the six coarse cases."""

import argparse

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--step",
        required=True,
        choices=("smoke", "C1-reference", "C2-reference", "C1-reading", "C2-reading", "rules"),
    )
    args = p.parse_args()
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from rfx.ringdown import RingdownSpec
import scene_mesh as mesh
import records as core
import analyse_modes as modes
import read_ladder as reader
import rules

OUT = Path("runs/boxes/summaries")
REF = Path("runs/boxes")
READINGS = REF / "readings"
MULTIPLIERS = (2, 3, 4, 6, 8)
PLAN = Path(__file__).with_name("designs.json")


def design(x, y):
    plan = json.loads(PLAN.read_text())
    p = dict(plan["requested"][1]["params"])
    p.update(port_y_mm=6.0, block=(x - 1, x + 1, y - 1, y + 1), n_bins=21)
    return mesh.build(mesh.Params(**p), 0.5)


COORDS = {"C1": (6.0, 19.0), "C2": (10.0, 6.0)}


def dump(path, obj):
    core.write(path, obj)


def setup(name):
    d = design(*COORDS[name])
    dt = d.sim._build_realized_grid().dt
    off, details = modes.scene.source_end(d, int(np.ceil(20e-9 / dt)))
    n, placement = core.choose_long(np.asarray(d.freqs), dt, minimum_s=40 * off * dt)
    return d, dt, off, details, n, placement


def reference(name):
    d, dt, off, details, n, placement = setup(name)
    folder = REF / name
    folder.mkdir(parents=True, exist_ok=True)
    records, meta = core.record(d, n, folder / "records")
    result = modes.analyse(d, records, meta, off, placement, MULTIPLIERS)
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
    target = (0.7, 1.4) if name == "C1" else (5.0, 13.0)
    checks = dict(
        h=result["reference"]["derivative_2h_relative"] <= 0.01,
        rule_a=result["reference"]["acceptance_a"]["passed"],
        delta=delta is not None and 0.545 * 0.8 <= delta <= 0.545 * 1.2,
        rho=rho is not None and target[0] <= rho <= target[1],
        q=bool(bands[0] and bands[1]) and all(q["loaded_Q"] <= 300 for band in bands for q in band),
        floor=floor >= 0.01,
    )
    summary = dict(
        name=name,
        n=n,
        dt=dt,
        T_L_s=n * dt,
        t_off_steps=off,
        params=asdict(d.params),
        ranges=d.block_ranges,
        placement=placement,
        source_end=details,
        reference=result["reference"],
        delta=delta,
        rho=rho,
        band_Q=[[q["loaded_Q"] for q in band] for band in bands],
        floor=floor,
        checks=checks,
        reference_ok=checks["h"] and checks["rule_a"],
        counts=all(checks[k] for k in ("delta", "rho", "q", "floor")),
    )
    dump(folder / "summary.json", summary)
    dump(OUT / (name + "-reference.json"), summary)
    print("REFERENCE", json.dumps(core.poles.safe(summary)), flush=True)


def load_new(name, setup_result=None):
    d, dt, off, _, n, _ = setup(name) if setup_result is None else setup_result
    folder = REF / name
    saved = json.loads((folder / "summary.json").read_text())
    metas = [reader.rc.load_json(folder / "records" / (core.stem(s) + ".json")) for s in core.SHIFTS]
    assert all(
        m["rfx_commit"] == reader.b.PIN
        and set(m["field_dtypes"].values()) == {"float64"}
        and m["series_dtypes"] == {"V": "float64", "I": "float64"}
        for m in metas
    )
    assert [m["s"] for m in metas] == [0.0, 1e-4, -1e-4, 2e-4, -2e-4]
    assert all(m["voltage_stamp_steps"] == 1.0 and m["current_stamp_steps"] == 0.5 for m in metas)
    records = []
    for shift in core.SHIFTS:
        with np.load(folder / "records" / (core.stem(shift) + ".npz"), allow_pickle=False) as f:
            records.append({k: f[k] for k in f.files})
    freqs = records[0]["freqs"].astype(np.float64)
    assert all(
        float(r["dt"]) == dt
        and len(r["V"]) == n
        and np.array_equal(r["freqs"], freqs)
        and r["V"].dtype == r["I"].dtype == np.float64
        for r in records
    )
    assert np.array_equal(freqs, np.asarray(d.freqs))
    steps = np.array([2 * n // 3, n])
    spectra = np.array(
        [
            reader.rc.cumulative_s11(r["V"], r["I"], dt, freqs, metas[0]["impedance"], steps)
            for r in records
        ]
    )
    delta = float(records[1]["realized_shift"].mean() - records[2]["realized_shift"].mean())
    ds = (spectra[1] - spectra[2]) / delta
    dj = 2 * np.mean(np.real(np.conj(spectra[0]) * ds), axis=1)
    ref = dict(
        S=spectra[0, -1],
        dS=ds[-1],
        dJ=float(dj[-1]),
        T_L_steps=n,
        acceptance_a=dict(
            S=float(max(abs(spectra[0, 0] - spectra[0, -1])) / max(abs(spectra[0, -1]))),
            u=float(abs(dj[0] - dj[-1]) / abs(dj[-1])),
        ),
        stored_acceptance=saved["reference"]["acceptance_a"],
    )
    ys = [np.column_stack((r["V"], r["I"])) for r in records]
    settings = dict(asdict(RingdownSpec()), freq_max=max(d.sim._freq_max, float(np.max(d.freqs))))
    printed = dict(
        effective=settings,
        channels=["port0.V_port", "port0.I"],
        record_channels=["V", "I"],
        h=abs(metas[1]["s"]),
        stamps=[1.0, 0.5],
    )
    h = printed["h"]
    return dict(
        name=name,
        design=d,
        settings=settings,
        printed=printed,
        ref=ref,
        dt=dt,
        freqs=freqs,
        z0=metas[0]["impedance"],
        h=h,
        ys=ys,
        dy=(ys[1] - ys[2]) / (2 * h),
        dy2=(ys[3] - ys[4]) / (4 * h),
        t_off_steps=off,
    )


def reading(name):
    started = time.monotonic()
    case = load_new(name)
    ladder = reader.ladder(case)
    result = reader.read_case(case, ladder["rows"], cap=ladder["T_max"])
    result["ladder"] = ladder
    result["metrics"] = rules.metrics(result["rows"], ladder["T_1"], ladder["T_max"])
    result["metrics_J"] = rules.metrics(result["rows"], ladder["T_1"], ladder["T_max"], denominator="J")
    result["elapsed_s"] = time.monotonic() - started
    dump(READINGS / (name + ".json"), result)
    summary = dict(
        case=name,
        dt=result["dt"],
        ladder=ladder,
        T_c=result["T_c"],
        metrics=result["metrics"],
        metrics_J=result["metrics_J"],
        rows_to_8000=[
            {
                k: r.get(k)
                for k in (
                    "n",
                    "e_S64",
                    "e_J",
                    "e_F",
                    "e_P",
                    "P_counts",
                    "P_cannot_judge",
                    "P_counts_match",
                )
            }
            for r in result["rows"]
            if r["n"] <= 8000
        ],
        judged_flags=[
            dict(n=r["n"], cannot_judge=r["P_cannot_judge"], counts_match=r["P_counts_match"])
            for r in result["rows"]
            if r["P_cannot_judge"] or not r["P_counts_match"]
        ],
    )
    dump(OUT / (name + ".json"), summary)
    print("SUMMARY", json.dumps(core.poles.safe(summary)), flush=True)


def restore(x):
    if isinstance(x, dict):
        return {k: restore(v) for k, v in x.items()}
    if isinstance(x, list):
        return [restore(v) for v in x]
    if x in ("inf", "-inf", "nan"):
        return float(x)
    return x


def rule_run():
    cases, j_cases = {}, {}
    for name in ("C0", "bii-1", "bii-2", "bii-3", "C1", "C2"):
        data = restore(json.loads((READINGS / (name + ".json")).read_text()))
        ref = (
            json.loads((REF / name / "summary.json").read_text())
            if name in COORDS
            else dict(reference_ok=True, counts=True)
        )
        summary = dict(
            case=name,
            dt=data["dt"],
            ladder=data["ladder"],
            T_c=data["T_c"],
            metrics=data["metrics"],
            metrics_J=data["metrics_J"],
            reference_ok=ref["reference_ok"],
            counts=ref["counts"],
            rows_to_8000=[
                {
                    k: r.get(k)
                    for k in (
                        "n",
                        "e_S64",
                        "e_J",
                        "e_F",
                        "e_P",
                        "P_counts",
                        "P_cannot_judge",
                        "P_counts_match",
                    )
                }
                for r in data["rows"]
                if r["n"] <= 8000
            ],
            judged_flags=[
                dict(n=r["n"], cannot_judge=r["P_cannot_judge"], counts_match=r["P_counts_match"])
                for r in data["rows"]
                if r["P_cannot_judge"] or not r["P_counts_match"]
            ],
        )
        dump(OUT / (name + ".json"), summary)
        print("CASE_SUMMARY", name, json.dumps(core.poles.safe(summary)), flush=True)
        for target, key in ((cases, "metrics"), (j_cases, "metrics_J")):
            m = data[key]
            target[name] = dict(
                reference_ok=ref["reference_ok"],
                counts=ref["counts"],
                P1_c=m["P1_c"]["passed"],
                P1_c_iso=m["P1_c_iso"]["passed"],
                L=m["L"],
                L_iso=m["L_iso"],
            )
    result = rules.evaluate_readings(cases)
    result["J_denominator"] = rules.evaluate_readings(j_cases)
    result["case_inputs"] = cases
    dump(OUT / "rules.json", result)
    print("RULES", json.dumps(core.poles.safe(result)), flush=True)


def main(args):

    core.scene.check_revision()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "smoke":
        for name in COORDS:
            d, dt, off, details, n, placement = setup(name)
            print("SMOKE", name, "ranges", d.block_ranges, "n", n, flush=True)
    elif args.step == "rules":
        READINGS.mkdir(parents=True, exist_ok=True)
        rule_run()
    elif args.step.endswith("-reference"):
        reference(args.step.split("-")[0])
    else:
        READINGS.mkdir(parents=True, exist_ok=True)
        reading(args.step.split("-")[0])


if __name__ == "__main__":
    main(args)
