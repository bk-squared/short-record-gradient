"""Tune the control pulse, acquire C0 and measure the separated pair."""

import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import numpy as np
import scene_mesh as mesh

import records as core
import analyse_modes as modes

OUT = Path("runs/boxes/control")


def check_inloop(host, reference):
    """Port convention check, generalized from 21 to the declared bin count."""
    host, reference = np.asarray(host), np.asarray(reference)
    if host.shape != reference.shape or host.shape != (123,):
        raise ValueError("expected 123 in-loop S11 bins")
    delta = np.abs(host - reference)
    relative = np.divide(
        delta, np.abs(reference), out=np.full(reference.shape, np.inf), where=np.abs(reference) > 0
    )
    relative[(reference == 0) & (delta == 0)] = 0
    error = float(relative.max())
    return dict(
        max_relative_error=error if np.isfinite(error) else None,
        passed=bool(np.isfinite(error) and error <= 1e-9),
    )


def plan():
    f = np.array([modes.scene.tm_frequency(24, 36, 2.2, *m) for m in ((1, 2), (2, 1))])
    band = (float(f[0] * (1 - 3 / 600)), float(f[1] * (1 + 3 / 600)))
    delta = (9388308320.667542 - 9070075100.690308) / 20
    bins = round((band[1] - band[0]) / delta) + 1
    p = mesh.Params(
        b_mm=36,
        port_y_mm=9,
        block=(11.0, 13.0, 8.0, 10.0),
        f0=float(f.mean()),
        loss_frequency_hz=float(f.mean()),
        band_hz=band,
        n_bins=bins,
    )
    p, history = modes.bisect_pulse(p, build=mesh.build)
    d = mesh.build(p, 0.5)
    dt = d.sim._build_realized_grid().dt
    off, details = modes.scene.source_end(d, int(np.ceil(20e-9 / dt)))
    n, placement = core.choose_long(np.asarray(d.freqs), dt, minimum_s=40 * off * dt)
    return (
        d,
        off,
        n,
        placement,
        dict(
            params=asdict(p),
            selection=d.selection,
            dt=dt,
            t_off_steps=off,
            t_off_s=off * dt,
            n=n,
            T_L_s=n * dt,
            band_hz=band,
            n_bins=bins,
            nominal_spacing_hz=(band[1] - band[0]) / (bins - 1),
            realized_spacings_hz=np.unique(np.diff(np.asarray(d.freqs))),
            placement=placement,
            pulse_bisection=history,
            source_end_details=details,
        ),
    )


def main(args):

    core.scene.check_revision()
    OUT.mkdir(parents=True, exist_ok=True)
    d, off, n, placement, p = plan()
    core.write(OUT / "plan.json", p)
    print(
        "PLAN bandwidth",
        d.params.bandwidth,
        "t_off_s",
        p["t_off_s"],
        "band_hz",
        p["band_hz"],
        "n_bins",
        p["n_bins"],
        "n",
        n,
        flush=True,
    )
    if args.smoke:
        return
    start = time.perf_counter()
    tries = []

    for attempt in range(4):
        h = 1e-4 / 2**attempt
        shifts = (0.0, h, -h, 2 * h, -2 * h)
        core.SHIFTS = shifts
        core.inloop_check = check_inloop
        folder = OUT / ("h-" + format(h, ".8g")) / "records"
        records, meta = core.record(d, n, folder)
        result = modes.analyse(d, records, meta, off, placement, shifts=shifts)
        difference = result["reference"]["derivative_2h_relative"]
        tries.append(
            dict(
                h=h,
                derivative_2h_relative=difference,
                passed=difference <= 1e-2,
                record_source=str(folder),
            )
        )
        core.write(OUT / "tries.json", tries)
        if difference <= 1e-2:
            break
    result.update(
        name="C0",
        record_source=str(folder),
        record_timing=meta,
        pulse_bisection=p["pulse_bisection"],
        h_tries=tries,
        wall_s=time.perf_counter() - start,
    )
    row = result["rows"][2]
    pair = [modes.expected(row, asdict(d.params), mode)[0] for mode in ((1, 2), (2, 1))]
    band_poles = [q for q in row["poles"] if d.params.band_hz[0] <= q["f_hz"] <= d.params.band_hz[1]]
    long_poles = [
        q for q in result["rows"][-1]["poles"] if d.params.band_hz[0] <= q["f_hz"] <= d.params.band_hz[1]
    ]
    delta = abs(pair[0]["s"] - pair[1]["s"]) * row["T_s"] / (4 * np.pi) if all(pair) else None
    rho = abs(pair[0]["ds"]) / abs(pair[1]["ds"]) if all(pair) else None
    incident = np.abs(result["reference"]["a_inc"])
    band_floor = float(incident.min() / incident.max())
    table = dict(
        window="4*t_off",
        modes=band_poles,
        long_band_modes=long_poles,
        delta=delta,
        rho=rho,
        incident_floor=band_floor,
        incident_floor_full_spectrum=result["source_grid_floor"],
        delta_pass=delta is not None and delta >= 3.8,
        q_pass=bool(band_poles and long_poles)
        and all(q["loaded_Q"] <= 300 for q in band_poles + long_poles),
        floor_pass=band_floor >= 1e-2,
        h_tries=tries,
        acceptance_a=result["reference"]["acceptance_a"],
    )
    hashes = []
    for path in sorted(folder.iterdir()):
        if path.is_file():
            hashes.append(
                dict(
                    path=str(path),
                    bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    core.write(OUT / "analysis.json", result)
    core.write(OUT / "table.json", table)
    core.write(OUT / "records-sha256.json", hashes)
    print("RESULT", table, flush=True)


if __name__ == "__main__":
    main(args)
