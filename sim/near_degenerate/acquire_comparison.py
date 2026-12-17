"""Record one C1 shift with the Gaussian comparison pulse."""

import argparse
import os
from pathlib import Path

SHIFTS = {"zero": 0.0, "plus": 0.01, "minus": -0.01}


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
    fd = openEMS(NrTS=nt, EndCriteria=1e-6, TimeStep=dt, OverSampling=20)
    fd.SetGaussExcite(9.228626843300064e9, 1.5e9)
    fd.SetBoundaryCond(["PEC"] * 6)
    csx = ContinuousStructure()
    fd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    for axis, length in zip("xyz", (24, 25, 10)):
        grid.AddLine(axis, np.linspace(0, length, round(length / 0.5) + 1))
    sigma = 2 * math.pi * 9228626843.300064 * EPS0 * 2.2 / 300
    csx.AddMaterial("fill", epsilon=2.2, kappa=sigma).AddBox([0, 0, 0], [24, 25, 10], priority=0)
    csx.AddMaterial("block", epsilon=2.2 + shift, kappa=sigma).AddBox(
        [5, 18, 0], [7, 20, 10], priority=1
    )
    p = fd.AddLumpedPort(1, 50, [6, 6, 0], [6, 6, 1], "z", 1, priority=5)
    start = time.monotonic()
    path = (out / "raw").resolve()
    cwd = os.getcwd()
    fd.Run(str(path), cleanup=True, numThreads=8)
    os.chdir(cwd)
    freq = np.linspace(9070075100.690308, 9388308320.667542, 21)
    p.CalcPort(str(path), freq)
    raw = {f.name: np.loadtxt(f, comments="%") for f in path.glob("port_*") if f.is_file()}
    assert raw and all(np.all(np.isfinite(a)) for a in raw.values())
    assert all(np.all(np.isfinite(v)) for v in (p.uf_tot, p.if_tot, p.uf_inc, p.uf_ref))
    assert np.any(abs(p.uf_inc) > 0)
    print("raw files", [(k, v.shape) for k, v in raw.items()], flush=True)

    np.savez_compressed(
        out / "record.npz",
        **{k: a[a[:, 0] < 15e-9] for k, a in raw.items()},
        freq_hz=freq,
        incident=p.uf_inc,
        reflected=p.uf_ref,
    )
    last = max(float(a[-1, 0]) for a in raw.values())
    meta = dict(
        shift=shift,
        dt_s=dt,
        last_time_s=last,
        ended="400 steps (smoke)"
        if smoke
        else ("200 ns cap" if last >= (nt - 2) * dt else "energy criterion 1e-6"),
        wall_s=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        sigma=sigma,
        raw_sha256={k: hashlib.sha256((path / k).read_bytes()).hexdigest() for k in raw},
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=SHIFTS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = Path("runs/boxes/comparison")
    if args.smoke:
        out = out / "smoke"
    acquire(out / args.label, SHIFTS[args.label], args.smoke)
