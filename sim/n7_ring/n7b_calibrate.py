'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.signal import find_peaks, hilbert

from n7b_meep import write


def identify_modes(rd, t, y, start, stop):
    """Use the public identification API and retain every passive in-band pole."""
    lo, hi = np.searchsorted(t, [start, stop])
    model = rd.identify(y[:, None], float(t[1]-t[0]), int(lo), int(hi), freq_max=.2)
    rows = []
    for k, pole in enumerate(model.s):
        f, alpha = float(pole.imag/(2*np.pi)), float(-pole.real)
        if .11 <= f <= .15 and alpha > 0:
            rows.append(dict(f=f, alpha=alpha, Q=float(np.pi*f/alpha), amplitude=float(abs(model.c[k, 0]))))
    rows.sort(key=lambda r: r["f"])
    idx = np.unique(np.linspace(lo, hi-1, 1800).astype(int))
    fit = np.real(np.exp((t[idx]-t[lo])[:, None]*model.s) @ model.c[:, 0])
    return dict(modes=rows, rank=model.rank, start=start, stop=stop, actual_bounds=[float(t[lo]),float(t[hi-1])],
                trace_t=t[idx].tolist(), observed=y[idx].tolist(), fit=fit.tolist())


def dft(t, y, frequencies):
    """Evaluate the native left-sum DFT without a frequency interpolation."""
    dt = t[1]-t[0]
    return np.asarray([dt*(np.exp(-2j*np.pi*f*t) @ y) for f in frequencies])


def comparator(t, values, powers):
    """Retain per-bin c2 measurements and the two prescribed maxima."""
    frequencies = np.arange(1100, 1501)/10000
    spectra = dft(t, values, frequencies)
    ratio = abs(spectra[:, 1]/spectra[:, 0])
    drop = abs(spectra[:, 2]/spectra[:, 0])
    shares = powers[1].sum(axis=-1)/powers.sum(axis=(0, 2))
    return dict(frequencies=frequencies.tolist(), through_ratio=ratio.tolist(), drop_ratio=drop.tolist(),
                max_through_deviation=float(max(abs(ratio-1))), max_drop_ratio=float(max(drop)),
                band2_share=shares.tolist(), max_band2_share=float(max(shares)),
                c2_thresholds_met=bool(max(abs(ratio-1)) <= .002 and max(drop) < .001))


def replica_seed(t, y):
    """Record the first five eligible envelope maxima and their median spacing."""
    env = abs(hilbert(y))
    peaks, _ = find_peaks(env)
    arrival = peaks[env[peaks] >= .5*max(env)][0]
    selected = peaks[(peaks > arrival) & (env[peaks] > .01*max(env))][:5]
    return dict(arrival=float(t[arrival]), peaks=t[selected].tolist(),
                round_trip=float(np.median(np.diff(t[selected]))) if len(selected) == 5 else None)


def main():
    """Write c2 first and refuse calibration reading when its thresholds fail."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--c2-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    out = root/("analysis-"+os.environ["JOB_ID"])
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    acquisitions = {}

    def load(name):
        """Read one native-clock acquisition and record its content hash."""
        m = json.loads((root/(name+".json")).read_text())
        p = Path(m["directory"])/"record.npz"
        z = np.load(p)
        assert str(z["meep_version"]) == "1.34.0" and str(z["numpy_version"]) == "1.26.4"
        acquisitions[name] = dict(**m, record_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        return m, z

    m, z = load("c2")
    c2 = comparator(z["t"], z["ez"], abs(z["mode_alpha"])**2)
    c2["mode_frequencies"] = z["mode_frequencies"].tolist()
    write(out/"c2.json", c2)
    write(root/"c2-analysis.json", dict(directory=str(out), **c2))
    print("c2", json.dumps({k:c2[k] for k in ("max_through_deviation","max_drop_ratio","max_band2_share","c2_thresholds_met")}), flush=True)
    if args.c2_only or not c2["c2_thresholds_met"]:
        if not c2["c2_thresholds_met"]:
            raise SystemExit("STOP: c2 thresholds not met; calibration not read")
        return
    import rfx.ringdown as rd
    rd.IDENTIFY_MEMORY_BOUND_BYTES = 32*2**30
    runs = []
    for gap in (.1, .15, .2, .25, .3):
        m, z = load(f"g{gap:g}")
        t, y, te = z["t"], z["ez"][:, 1], m["source"]["end"]
        seed = replica_seed(t, y)
        pair = [identify_modes(rd, t, y, te+offset, te+3000) for offset in (300, 450)]
        rows = []
        for mode in pair[0]["modes"]:
            other = min(pair[1]["modes"], key=lambda r:abs(r["f"]-mode["f"])) if pair[1]["modes"] else None
            delta = abs(other["alpha"]/mode["alpha"]-1) if other else None
            rows.append(dict(first=mode, second=other, alpha_relative_difference=delta,
                             identified=delta is not None and delta <= .0025))
        fsr = 1/seed["round_trip"] if seed["round_trip"] else None
        for i, row in enumerate(rows):
            spacings = [rows[j]["first"]["f"]-rows[j-1]["first"]["f"] for j in (i,i+1) if 0 < j < len(rows)]
            row["comb"] = bool(fsr and spacings and all(abs(v/fsr-1) <= .1 for v in spacings))
        candidates = [r for r in rows if r["comb"] and r["identified"]]
        nearest = min(candidates, key=lambda r:abs(r["first"]["f"]-.13)) if candidates else None
        runs.append(dict(gap=gap, realized=m["realized"], replica_seed=seed, windows=pair, modes=rows,
                         nearest=nearest, Q_nearest=nearest["first"]["Q"] if nearest else None))
        write(out/"calibration-partial.json", dict(runs=runs))
        print("gap", gap, json.dumps(rows), flush=True)
    eligible = [r for r in runs if r["Q_nearest"] is not None and 100 <= r["Q_nearest"] <= 400]
    chosen = min(eligible, key=lambda r:abs(r["Q_nearest"]-200))["gap"] if eligible else None
    result = dict(c2=c2, runs=runs, chosen_gap=chosen, rule="Q closest to 200 within inclusive 100-400",
        acquisitions=acquisitions, analysis_wall_s=time.monotonic()-started,
        rfx_commit=os.environ["N7_RFX_COMMIT"], source_commit=os.environ["N7_SOURCE_COMMIT"],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), conclusion='')
    write(out/"calibration.json", result)
    write(root/"calibration.json", dict(directory=str(out), chosen_gap=chosen))
    print("chosen_gap", chosen, flush=True)


if __name__ == "__main__":
    main()
