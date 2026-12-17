"""Compare rfx and openEMS pole pairs and full-run native spectra."""

import argparse

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from rfx.ringdown import identify
import acquire_pair

OUT = Path("runs/boxes/comparison")


def poles(y, dt, n, settings):
    m = identify(y, dt, n // 2, n, **settings)
    s = np.asarray(m.s)
    selected = []
    for target in (9.11e9, 9.34e9):
        candidates = s[(s.imag > 0) & (abs(s.imag / (2 * np.pi) - target) < 0.1e9)]
        if not len(candidates):
            raise ValueError(f"no pole near {target}: {s}")
        selected.append(candidates[np.argmin(abs(candidates.imag / (2 * np.pi) - target))])
    return np.array(selected)


def summarize(ps, T, h):
    s = ps[0]
    ds = (ps[1] - ps[2]) / (2 * h)
    return dict(
        f_hz=(s.imag / (2 * np.pi)).tolist(),
        Q=(abs(s.imag) / (-2 * s.real)).tolist(),
        delta=float(abs(s[0] - s[1]) * T / (4 * np.pi)),
        rho=float(abs(ds[0]) / abs(ds[1])),
        s=[[float(z.real), float(z.imag)] for z in s],
        ds=[[float(z.real), float(z.imag)] for z in ds],
    )


def main():
    acquire_pair.core.scene.check_revision()
    case = acquire_pair.load_new("C1")
    freqmax = case["settings"]["freq_max"]
    settings = dict(freq_max=freqmax, guard=0.9, sv_rel=1e-6, unit_tol=1e-6)
    n = 4 * case["t_off_steps"]
    dt = case["dt"]
    rfx_p = [poles(y, dt, n, settings) for y in case["ys"][:3]]
    rfx = summarize(rfx_p, n * dt, case["h"])
    freq = case["freqs"]
    sr = case["ref"]["S"]
    open_p = []
    records = {}
    for name in ("zero", "plus", "minus"):
        with np.load(OUT / name / "record.npz") as f:
            v = f["port_ut_1"]
            i = f["port_it_1"]
            assert len(v) == len(i) and np.allclose(
                np.diff(v[:, 0]), np.diff(i[:, 0]), rtol=1e-5, atol=1e-20
            )
            sample_dt = float(np.median(np.diff(v[:, 0])))
            off = 2088 * json.loads((OUT / name / "meta.json").read_text())["dt_s"]

            lo = int(np.searchsorted(v[:, 0], 2 * off))
            hi = int(np.searchsorted(v[:, 0], 4 * off))
            y = np.column_stack((v[:, 1], i[:, 1]))
            m = identify(y, sample_dt, lo, hi, **settings)
            s = np.asarray(m.s)
            selected = []
            for target in (9.11e9, 9.34e9):
                cand = s[(s.imag > 0) & (abs(s.imag / (2 * np.pi) - target) < 0.1e9)]
                if not len(cand):
                    raise ValueError(f"{name}: no pole near {target}: {s}")
                selected.append(cand[np.argmin(abs(cand.imag / (2 * np.pi) - target))])
            open_p.append(np.array(selected))
            records[name] = dict(
                off_s=off,
                dt_s=sample_dt,
                window=[lo, hi],
                poles=[[float(z.real), float(z.imag)] for z in selected],
            )
            if name == "zero":
                stored_freq = f["freq_hz"]
                matched = np.argmin(abs(freq[:, None] - stored_freq[None, :]), axis=1)
                matched_freq = stored_freq[matched]
                assert len(np.unique(matched)) == len(freq)
                assert np.allclose(matched_freq, freq, rtol=1e-7, atol=0)
                so = f["reflected"][matched] / f["incident"][matched]
                bin_match = dict(
                    method="nearest full-run native spectrum bin",
                    rtol=1e-7,
                    reason="float32 bin realization; copied V/I traces stop at 15 ns",
                    openems_frequency_hz=matched_freq.tolist(),
                    offset_hz=(matched_freq - freq).tolist(),
                    max_relative_offset=float(np.max(abs(matched_freq / freq - 1))),
                )
    openems = summarize(open_p, 4 * off, 0.01)

    def dip_indices(db):
        return [int(np.argmin(db[:11])), int(11 + np.argmin(db[11:]))]

    dr = 20 * np.log10(abs(sr))
    do = 20 * np.log10(abs(so))
    ir = dip_indices(dr)
    io = dip_indices(do)
    rows = []
    for j, name in enumerate(("TM120 frequency", "TM210 frequency")):
        a, b = rfx["f_hz"][j], openems["f_hz"][j]
        d = abs(b / a - 1)
        rows.append(
            dict(
                quantity=name,
                rfx=a,
                openems=b,
                difference=d,
                bar="relative <= 0.001",
                holds=bool(d <= 0.001),
            )
        )
    for j, name in enumerate(("TM120 loaded Q", "TM210 loaded Q")):
        a, b = rfx["Q"][j], openems["Q"][j]
        d = abs(math.log(b / a))
        rows.append(
            dict(
                quantity=name,
                rfx=a,
                openems=b,
                difference=d,
                bar="abs ln ratio <= ln 1.2",
                holds=bool(d <= math.log(1.2)),
            )
        )
    for name in ("delta", "rho"):
        a, b = rfx[name], openems[name]
        d = abs(math.log(b / a))
        rows.append(
            dict(
                quantity=name,
                rfx=a,
                openems=b,
                difference=d,
                bar="abs ln ratio <= ln 1.2",
                holds=bool(d <= math.log(1.2)),
            )
        )
    for k in range(2):
        a, b = float(freq[ir[k]]), float(matched_freq[io[k]])
        d = abs(b / a - 1)
        rows.append(
            dict(
                quantity=f"S11 dip {k + 1} frequency (21 bins)",
                rfx=a,
                openems=b,
                difference=d,
                bar="relative <= 0.01",
                holds=bool(d <= 0.01),
            )
        )
    db_diff = do - dr
    rows.append(
        dict(
            quantity="S11 max absolute dB difference",
            rfx=0.0,
            openems=float(max(abs(db_diff))),
            difference=float(max(abs(db_diff))),
            bar="<= 2 dB each bin",
            holds=bool(np.all(abs(db_diff) <= 2)),
        )
    )
    result = dict(
        settings=settings,
        rfx=rfx,
        openems=openems,
        records=records,
        rows=rows,
        bin_match=bin_match,
        bins=[
            dict(f_hz=float(f), rfx_db=float(a), openems_db=float(b), difference_db=float(c))
            for f, a, b, c in zip(freq, dr, do, db_diff)
        ],
        compact_sha256={
            n: hashlib.sha256((OUT / n / "record.npz").read_bytes()).hexdigest()
            for n in ("zero", "plus", "minus")
        },
    )
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
