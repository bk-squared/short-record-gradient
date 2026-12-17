"""Record one C1 shift with the full-length matched pulse."""

import argparse
import os
from pathlib import Path

SHIFTS = {"zero": 0.0, "plus": 0.01, "minus": -0.01, "plus2": 0.02, "minus2": -0.02}


def acquire(out, shift, smoke):
    import hashlib
    import json
    import math
    import resource
    import time

    import numpy as np
    from CSXCAD.CSXCAD import ContinuousStructure
    from openEMS.openEMS import openEMS
    from openEMS.physical_constants import EPS0

    out.mkdir(parents=True, exist_ok=True)
    dt = 0.95 * 0.5e-3 / (299792458 * math.sqrt(3))
    nt = 400 if smoke else math.ceil(200e-9 / dt)
    f0 = 9228626843.300064
    bandwidth = 0.24813280105590818
    cutoff = 5.0
    tau = 1 / (f0 * bandwidth * math.pi)
    t0 = cutoff * tau
    expr = f"sin(2*pi*{f0:.17g}*t)*exp(-((t-{t0:.17g})/{tau:.17g})^2)"
    fd = openEMS(NrTS=nt, EndCriteria=0, TimeStep=dt, OverSampling=1000)
    fd.SetCustomExcite(expr, f0, 2 * f0)
    fd.SetBoundaryCond(["PEC"] * 6)
    csx = ContinuousStructure()
    fd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    for axis, length in zip("xyz", (24, 25, 10)):
        grid.AddLine(axis, np.linspace(0, length, round(length / 0.5) + 1))
    sigma = 2 * math.pi * f0 * EPS0 * 2.2 / 300
    csx.AddMaterial("fill", epsilon=2.2, kappa=sigma).AddBox([0, 0, 0], [24, 25, 10], priority=0)
    csx.AddMaterial("block", epsilon=2.2 + shift, kappa=sigma).AddBox(
        [5, 18, 0], [7, 20, 10], priority=1
    )
    fd.AddLumpedPort(1, 50, [6, 6, 0], [6, 6, 1], "z", 1, priority=5)
    start = time.monotonic()
    path = (out / "raw").resolve()
    cwd = os.getcwd()
    fd.Run(str(path), cleanup=True, numThreads=8)
    os.chdir(cwd)
    u = np.loadtxt(path / "port_ut_1", comments="%")
    i = np.loadtxt(path / "port_it_1", comments="%")
    et = np.loadtxt(path / "et", comments="%")
    assert u.shape == i.shape and u.shape[1] == 2 and len(u) >= nt - 1
    assert all(np.isfinite(x).all() for x in (u, i, et))
    t = et[:, 0]
    actual = et[:, 1]
    expected = np.sin(2 * np.pi * f0 * t) * np.exp(-(((t - t0) / tau) ** 2))
    peak = float(np.max(np.abs(actual)))
    assert peak > 0
    err = float(np.max(np.abs(actual - expected)) / peak)
    above = np.flatnonzero(np.abs(actual) > 1e-6 * peak)
    off = None if smoke else float(t[above[-1] + 1])
    check = dict(
        samples=len(t),
        peak=peak,
        max_difference_over_peak=err,
        source_off_s=off,
        rfx_source_off_s=1.2068618924e-9,
        dt_s=dt,
        smoke=smoke,
    )
    if not smoke:
        check["source_off_difference_s"] = off - check["rfx_source_off_s"]
        check["source_off_within_one_step"] = abs(check["source_off_difference_s"]) <= dt
        assert check["source_off_within_one_step"]
    (out / "excitation-check.json").write_text(json.dumps(check, indent=2) + "\n")
    np.savez_compressed(
        out / "record.npz", t_u=u[:, 0], u=u[:, 1], t_i=i[:, 0], i=i[:, 1], dt=dt, s=shift
    )
    meta = dict(
        s=shift,
        dt_s=dt,
        nrts=nt,
        voltage_samples=len(u),
        current_samples=len(i),
        stamps=[float(u[0, 0] / dt), float(i[0, 0] / dt)],
        voltage_first_s=float(u[0, 0]),
        current_first_s=float(i[0, 0]),
        voltage_last_s=float(u[-1, 0]),
        current_last_s=float(i[-1, 0]),
        wall_s=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        raw_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (path / "port_ut_1", path / "port_it_1", path / "et")
        },
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(dict(meta=meta, excitation_check=check)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=SHIFTS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = Path("runs/boxes/openems")
    if args.smoke:
        out = out / "smoke"
    acquire(out / args.label, SHIFTS[args.label], args.smoke)
