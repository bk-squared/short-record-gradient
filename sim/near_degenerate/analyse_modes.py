"""Identify the two modes and test the long reference against its shorter prefix."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit

from dataclasses import asdict, replace
import numpy as np
import cavity_scene as scene
from records import cumulative_s11, SHIFTS
from poles import window_tails, window_visibility
import poles as tracking


def analyse(
    d, records, metadata, off, placement, multipliers=(2, 3, 4, 6, 8, 12, 16, 20), shifts=SHIFTS
):
    """Only forward-record predictor inputs; no completion or error rows."""
    from rfx.ringdown import identify

    dt = float(records[0]["dt"])
    freqs = records[0]["freqs"]
    nl = len(records[0]["V"])
    ns = [k * off for k in multipliers]
    windows = ns + [nl]
    short = 2 * nl // 3
    steps = np.asarray([short, nl], dtype=int)
    spectra = np.asarray([cumulative_s11(r["V"], r["I"], dt, freqs, 50.0, steps) for r in records])
    h = float(records[1]["realized_shift"].mean() - records[2]["realized_shift"].mean())
    h2 = float(records[3]["realized_shift"].mean() - records[4]["realized_shift"].mean())
    deriv = (spectra[1] - spectra[2]) / h
    deriv2 = (spectra[3] - spectra[4]) / h2
    sref = spectra[0, -1]
    dref = deriv[-1]
    dj = 2 * np.mean(np.real(np.conj(spectra[0]) * deriv), axis=1)
    accept_a = dict(
        S=float(max(abs(spectra[0, 0] - sref)) / max(abs(sref))),
        u=float(abs(dj[0] - dj[-1]) / abs(dj[-1])),
        n_short=short,
    )
    accept_a["passed"] = accept_a["S"] <= 1e-3 and accept_a["u"] <= 1e-3
    slots = np.arange(nl)
    stamps = [1.0, 0.5]
    y = np.column_stack([records[0]["V"], records[0]["I"]])
    inc = np.array(
        [
            dt
            * (
                np.sum(y[:, 0] * np.exp(-2j * np.pi * f * dt * (slots + 1)))
                + 50 * np.sum(y[:, 1] * np.exp(-2j * np.pi * f * dt * (slots + 0.5)))
            )
            / 2
            for f in freqs
        ]
    )
    gridf = np.fft.rfftfreq(nl, dt)
    gridinc = (
        dt
        * (
            np.fft.rfft(y[:, 0]) * np.exp(-2j * np.pi * gridf * dt)
            + 50 * np.fft.rfft(y[:, 1]) * np.exp(-1j * np.pi * gridf * dt)
        )
        / 2
    )
    floor = float(min(abs(inc)) / max(abs(gridinc)))
    models = []
    for shift, r in zip(shifts, records):
        yy = np.column_stack([r["V"], r["I"]])
        models.append(
            [
                identify(
                    yy, dt, n // 2, n, freq_max=d.sim._freq_max, guard=None, sv_rel=1e-6, unit_tol=1e-6
                )
                for n in windows
            ]
        )
        print(f"identify {shift:+g} finished", flush=True)

    def table(wi):
        m = models[0][wi]
        result = []
        for k, s in enumerate(m.s):
            match = [k] + [tracking.nearest(s, models[j][wi].s) for j in range(1, 5)]
            ss = np.array(
                [
                    models[j][wi].s[k] if k is not None else np.nan + 1j * np.nan
                    for j, k in enumerate(match)
                ]
            )
            cc = np.array(
                [
                    models[j][wi].c[k] if k is not None else np.full(2, np.nan + 1j * np.nan)
                    for j, k in enumerate(match)
                ]
            )
            ds = (ss[1] - ss[2]) / h
            dc = (cc[1] - cc[2]) / h
            result.append(
                dict(
                    s=s,
                    c_ref=cc[0],
                    n_ref=int(m.n_ref),
                    ds=ds,
                    dc_ref=dc,
                    ds_2h=(ss[3] - ss[4]) / h2,
                    dc_ref_2h=(cc[3] - cc[4]) / h2,
                    ds_check_abs=abs(ds - (ss[3] - ss[4]) / h2),
                    dc_check_abs=abs(dc - (cc[3] - cc[4]) / h2),
                    match_indices=match,
                    matched_h=all(k is not None for k in match[:3]),
                    matched_all=all(k is not None for k in match),
                )
            )
        return result

    tables = [table(wi) for wi in range(len(windows))]

    def terms(n, pt):
        rc, dc = window_tails(pt, dt, n, freqs, stamps)
        ws, wu = tracking.shares(
            tracking.reflected_tail(rc, 50.0, inc),
            tracking.reflected_tail(dc, 50.0, inc),
            sref,
            dref,
            dj[-1],
        )
        energy, v = window_visibility(pt, y, dt, n)
        return ws, wu, energy, v

    tracks, dropped = tracking.persistent_poles([m.s for m in models[0]])
    retained = [tables[t["latest"]][t["pole_index"]] for t in tracks]
    ws, wu, energy, v = terms(nl, retained)
    ls = np.array([p["s"] for p in tables[-1]])
    missing = [k for k, p in enumerate(retained) if tracking.nearest(p["s"], ls) is None]
    _, delta, ell = tracking.clusters(
        np.array([p["s"] for p in retained]), nl * dt, (ws >= 1e-3) | (wu >= 1e-3)
    )
    seen = v * delta ** (ell - 1) >= 1e-6
    accept_b = dict(
        S=float(ws.sum()),
        u=float(wu.sum()),
        missing_long=missing,
        all_significant_seen=bool(np.all(seen | ((ws < 1e-3) & (wu < 1e-3)))),
    )
    accept_b["passed"] = bool(
        not missing and accept_b["all_significant_seen"] and ws.sum() <= 1e-3 and wu.sum() <= 1e-3
    )
    rows = []
    for wi, n in enumerate(windows):
        pt = tables[wi]
        ss = np.array([p["s"] for p in pt])
        ws, wu, en, v = terms(n, pt)
        active = (ws >= 1e-3) | (wu >= 1e-3)
        comps, delta, ell = tracking.clusters(ss, n * dt, active)
        poles = []
        for k, p in enumerate(pt):
            distances = abs(ss - ss[k]) * n * dt / (4 * np.pi)
            neighbours = np.flatnonzero(np.arange(len(ss)) != k)
            dn = float(min(distances[neighbours])) if len(neighbours) else float("inf")
            poles.append(
                dict(
                    p,
                    f_hz=p["s"].imag / (2 * np.pi),
                    alpha=-p["s"].real,
                    loaded_Q=abs(p["s"].imag) / (-2 * p["s"].real),
                    v=v[k],
                    energy_fraction=en[k],
                    nearest_delta=dn,
                    cluster_delta=delta[k],
                    ell=ell[k],
                    w_S=ws[k],
                    w_u=wu[k],
                    seen=bool(v[k] * delta[k] ** (ell[k] - 1) >= 1e-6),
                )
            )
        missing = tracking.missing_slow_poles(ls, ss)
        extras = []
        if missing:
            longpt = [tables[-1][k] for k in missing]
            sw, uw, _, vv = terms(n, longpt)
            extras = [
                dict(
                    p, missing_slow=True, w_S=sw[k], w_u=uw[k], diagnostic_long_model_v=vv[k], seen=False
                )
                for k, p in enumerate(longpt)
            ]
        rows.append(
            dict(
                n=n,
                T_s=n * dt,
                window=[n // 2, n],
                dt_dec=models[0][wi].D * dt,
                poles=poles,
                missing_long=extras,
                clusters=comps,
            )
        )
    return dict(
        params=asdict(d.params),
        selection=d.selection,
        dt=dt,
        n_long=nl,
        T_L_s=nl * dt,
        placement=placement,
        t_off_steps=off,
        t_off_s=off * dt,
        frequencies_hz=freqs,
        reference=dict(
            S=sref,
            dS=dref,
            dJ=float(dj[-1]),
            a_inc=inc,
            derivative_2h_relative=float(max(abs(dref - deriv2[-1])) / max(abs(dref))),
            acceptance_a=accept_a,
            acceptance_b=accept_b,
            accepted=accept_a["passed"] or accept_b["passed"],
        ),
        source_grid_floor=floor,
        source_floor_passed=floor >= 1e-2,
        rows=rows,
        long_poles=tables[-1],
        retained_tracks=tracks,
        dropped_tracks=dropped,
    )


def bisect_pulse(p, target=1.2e-9, build=scene.build):
    history = []
    lo, hi = 0.03, 2.0
    best = None
    for _ in range(32):
        bw = (lo + hi) / 2
        q = replace(p, bandwidth=bw)
        d = build(q)
        dt = d.sim._build_realized_grid().dt
        off, detail = scene.source_end(d, int(np.ceil(20e-9 / dt)))
        actual = off * dt
        history.append(dict(bandwidth=bw, t_off_s=actual, injection_end=off))
        if best is None or abs(actual - target) < best[0]:
            best = (abs(actual - target), q)
        if abs(actual / target - 1) <= 0.005:
            break
        if actual > target:
            lo = bw
        else:
            hi = bw
    assert best[0] / target <= 0.01, history
    return best[1], history


def expected(row, p, mode):
    f = scene.tm_frequency(p["a_mm"], p["b_mm"], p["eps_r"], *mode)
    choices = [q for q in row["poles"] if q["f_hz"] > 0 and abs(q["f_hz"] / f - 1) < 0.03]
    if choices:
        return min(choices, key=lambda q: abs(q["f_hz"] - f)), "row"
    choices = [
        q
        for q in row["missing_long"]
        if q["s"].imag > 0 and abs(q["s"].imag / (2 * np.pi) / f - 1) < 0.03
    ]
    if choices:
        q = dict(min(choices, key=lambda q: abs(q["s"].imag / (2 * np.pi) - f)))
        q.update(
            v=q["diagnostic_long_model_v"],
            f_hz=q["s"].imag / (2 * np.pi),
            alpha=-q["s"].real,
            loaded_Q=abs(q["s"].imag) / (-2 * q["s"].real),
        )
        return q, "long-model (not row-identified)"
    return None, "unidentified"
