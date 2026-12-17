"""Compute the reference or the completion ladder from native openEMS traces."""

import argparse

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", required=True, choices=("reference", "read"))
    p.add_argument("--rows", type=int)
    args = p.parse_args()

    if args.rows is not None and (args.step != "read" or args.rows < 1):
        p.error("--rows must be positive and used with --step read")
from contextlib import contextmanager
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from rfx.ringdown import RingdownSpec
import read_ladder as reader
import rules
import acquire_pair as search

OUT = Path("runs/boxes/openems")
RECORDS = OUT
LABELS = ("zero", "plus", "minus", "plus2", "minus2")
SHIFTS = (0.0, 0.01, -0.01, 0.02, -0.02)
H = 0.01
TL = 200e-9


def write(name, value):
    text = json.dumps(reader.rc.poles.safe(value), indent=2, allow_nan=False) + "\n"
    if len(text.encode()) >= 1_000_000:
        raise ValueError("summary exceeds 1 MB")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)
    print(text, flush=True)


def load():
    records = []
    hashes = {}
    for label, shift in zip(LABELS, SHIFTS):
        path = RECORDS / label / "record.npz"
        hashes[label] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as f:
            r = {k: f[k] for k in f.files}
        assert float(r["s"]) == shift
        assert all(np.isfinite(r[k]).all() for k in ("t_u", "t_i", "u", "i", "dt"))
        records.append(r)
    dt = float(records[0]["dt"])
    n = math.ceil(TL / dt)
    stamps = []
    for r in records:
        assert float(r["dt"]) == dt
        assert len(r["u"]) == len(r["t_u"]) and len(r["i"]) == len(r["t_i"])
        assert min(len(r["u"]), len(r["i"])) >= n
        offsets = [float(r[k][0] / dt) for k in ("t_u", "t_i")]
        for key, offset in zip(("t_u", "t_i"), offsets):
            assert np.allclose(r[key] / dt, np.arange(len(r[key])) + offset, rtol=0, atol=1e-5)
        stamps.append(offsets)
    assert np.allclose(stamps, [0.0, 0.5], rtol=0, atol=1e-5)
    stamps = stamps[0]
    excitation = json.loads((RECORDS / "zero" / "excitation-check.json").read_text())
    off_s = excitation["source_off_s"]
    assert not excitation["smoke"] and off_s is not None
    assert abs(float(excitation["dt_s"]) - dt) < dt * 1e-10
    assert abs(off_s - 1.2068618924e-9) <= dt
    off = int(round(off_s / dt))
    design = search.design(6.0, 19.0)
    freqs = np.asarray(design.freqs, dtype=np.float64)
    assert len(freqs) == 21
    rfx_dt = float(design.sim._build_realized_grid().dt)
    settings = dict(asdict(RingdownSpec()), freq_max=max(design.sim._freq_max, float(max(freqs))))
    printed = dict(
        effective=settings,
        channels=["port0.V_port", "port0.I"],
        record_channels=["u", "i"],
        h=H,
        stamps=stamps,
        stamps_rule="t_channel[0]/dt; all timestamps checked against (index+stamp)*dt",
        rfx_stamps=[1.0, 0.5],
        record_sha256=hashes,
        sample_selection=f"first {n} samples, [0, NrTS); native endpoint samples retained in NPZ",
    )
    ys = [np.column_stack((r["u"][:n], r["i"][:n])).astype(np.float64) for r in records]
    return dict(
        name="C1-openEMS",
        design=design,
        settings=settings,
        printed=printed,
        dt=dt,
        freqs=freqs,
        z0=50.0,
        h=H,
        ys=ys,
        dy=(ys[1] - ys[2]) / (2 * H),
        dy2=(ys[3] - ys[4]) / (4 * H),
        t_off_steps=off,
        excitation=excitation,
        rfx_dt=rfx_dt,
        n=n,
        stamps=stamps,
    )


def reference(case):
    """Direct rectangular DFT at TL and 2TL/3, with native physical stamps."""
    n, dt, freqs = case["n"], case["dt"], case["freqs"]
    stops = np.array([2 * n // 3, n])
    spectra = np.empty((5, 2, len(freqs)), dtype=np.complex128)
    slots = np.arange(n, dtype=np.float64)
    for j, y in enumerate(case["ys"]):
        for k, freq in enumerate(freqs):
            v = np.cumsum(y[:, 0] * np.exp(-2j * np.pi * freq * dt * (slots + case["stamps"][0])))[
                stops - 1
            ]
            i = np.cumsum(y[:, 1] * np.exp(-2j * np.pi * freq * dt * (slots + case["stamps"][1])))[
                stops - 1
            ]
            spectra[j, :, k] = (v - 50 * i) / (v + 50 * i)
    assert np.isfinite(spectra).all()
    ds = (spectra[1] - spectra[2]) / (2 * H)
    ds2 = (spectra[3] - spectra[4]) / (4 * H)
    dj = 2 * np.mean(np.real(np.conj(spectra[0]) * ds), axis=1)
    dj2 = 2 * np.mean(np.real(np.conj(spectra[0]) * ds2), axis=1)
    assert max(abs(ds[-1])) > 0 and abs(dj[-1]) > 0
    h_error = float(max(abs(ds[-1] - ds2[-1])) / max(abs(ds[-1])))
    acceptance = dict(
        S=float(max(abs(spectra[0, 0] - spectra[0, 1])) / max(abs(spectra[0, 1]))),
        u=float(abs(dj[0] - dj[1]) / abs(dj[1])),
        n_short=int(stops[0]),
    )
    acceptance["passed"] = acceptance["S"] <= 1e-3 and acceptance["u"] <= 1e-3
    ref = dict(
        S=spectra[0, -1],
        dS=ds[-1],
        dJ=float(dj[-1]),
        T_L_steps=n,
        acceptance_a=acceptance,
        derivative_2h_relative=h_error,
        derivative_J_2h_relative=float(abs(dj[-1] - dj2[-1]) / abs(dj[-1])),
        reference_ok=bool(acceptance["passed"] and h_error <= 0.01),
    )
    case["ref"] = ref
    return dict(
        case=case["name"],
        dt=dt,
        NrTS=n,
        T_L_s=n * dt,
        frequencies_hz=freqs,
        settings=case["printed"],
        reference=ref,
        excitation=case["excitation"],
    )


@contextmanager
def native_inputs(case):
    """Bind native stamps and clock to unchanged reader/completion/rule functions.

    Apply native phases in both completion paths and run the source guard
    at the openEMS clock.
    """
    b = reader.b
    old_s, old_response, old_forward = b.stamped_s, b.response, reader.RingdownForward
    stamps = np.asarray(case["stamps"])

    def stamped_s(channels, dt, freqs, z0):
        phase = b.jnp.exp(-2j * b.jnp.pi * b.jnp.asarray(freqs)[:, None] * dt * b.jnp.asarray(stamps))
        c = channels * phase
        return (c[:, 0] - z0 * c[:, 1]) / (c[:, 0] + z0 * c[:, 1])

    def response(y, dt, freqs, z0, settings):
        model = b.identify_record(y, dt, settings)
        c = b.complete_spectra(y, dt, freqs, model, len(y), unit_tol=settings["unit_tol"])
        c *= np.exp(-2j * np.pi * freqs[:, None] * dt * stamps)
        s = b.rc.poles.completion_s11(c, z0)
        return float(np.mean(abs(s) ** 2)), len(model.s)

    def forward(sim, spec, **kwargs):
        grid = copy.copy(kwargs["grid"])
        grid.dt = case["dt"]
        kwargs["grid"] = grid
        return old_forward(sim, spec, **kwargs)

    b.stamped_s, b.response, reader.RingdownForward = stamped_s, response, forward
    try:
        yield
    finally:
        b.stamped_s, b.response, reader.RingdownForward = old_s, old_response, old_forward


def read(case, row_limit):
    if not case["ref"]["reference_ok"]:
        raise ValueError("reference rejected by h rule or the short-reference check")
    started = time.monotonic()
    with native_inputs(case):
        ladder = reader.ladder(case)
        ns = ladder["rows"] if row_limit is None else ladder["rows"][:row_limit]

        cap = ladder["T_max"] if row_limit is None else ns[-1]
        result = reader.read_case(case, ns, cap=cap)
    metrics = rules.metrics(result["rows"], ladder["T_1"], cap)
    metrics_j = rules.metrics(result["rows"], ladder["T_1"], cap, denominator="J")
    rows = []
    for row in result["rows"]:
        small = {k: v for k, v in row.items() if k != "S64"}
        small.update(
            T_ns=row["n"] * case["dt"] * 1e9, rfx_equivalent_steps=row["n"] * case["dt"] / case["rfx_dt"]
        )
        rows.append(small)
    times = {
        q: dict(
            v,
            T_ns=None if v["n"] is None else v["n"] * case["dt"] * 1e9,
            bound_ns=v["bound_n"] * case["dt"] * 1e9,
        )
        for q, v in metrics["T_c"].items()
    }

    def compare(interval):
        side = (
            "above"
            if interval["low"] > 0.361
            else "at_or_below"
            if interval["high"] <= 0.361
            else "unsettled"
        )
        return dict(
            side_of_threshold=side,
            same_side_as_rfx=None if side == "unsettled" else side == "above",
            difference_from_rfx=dict(
                value=interval["value"] - 0.988,
                low=interval["low"] - 0.988,
                high=interval["high"] - 0.988,
                bound=interval["bound"],
            ),
        )

    return dict(
        case=case["name"],
        smoke=row_limit is not None,
        dt=case["dt"],
        settings=case["printed"],
        ladder=ladder,
        evaluated_rows=len(rows),
        evaluated_cap=cap,
        T_1_ns=ladder["T_1"] * case["dt"] * 1e9,
        T_c=times,
        metrics=metrics,
        metrics_J=metrics_j,
        rows=rows,
        rows_to_8000_rfx_steps=[r for r in rows if r["rfx_equivalent_steps"] <= 8000],
        rfx_8000_steps_ns=8000 * case["rfx_dt"] * 1e9,
        comparison=dict(
            rfx_L=0.988,
            threshold=0.361,
            primary=compare(metrics["L"]),
            isolated=compare(metrics["L_iso"]),
        ),
        elapsed_s=time.monotonic() - started,
    )


def main(args):
    reader.rc.scene.check_revision()
    case = load()
    ref = reference(case)
    if args.step == "reference":
        write("reference.json", ref)
    else:
        summary = read(case, args.rows)
        write("read.json" if args.rows is None else f"read-{args.rows}-rows.json", summary)


if __name__ == "__main__":
    main(args)
