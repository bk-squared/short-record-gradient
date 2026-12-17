"""Load five port traces, test completion and compute errors on successive prefixes."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent

import completion as b
import records as rc
import rules
import scene_mesh
from rfx.ringdown import RingdownForward, RingdownSpec

BASE = Path("runs/boxes")


def complex_array(x):
    a = np.asarray(x, float)
    return a[..., 0] + 1j * a[..., 1]


def load_case(name):
    """Load only the declared reference records and their configuration."""
    if name.startswith("bii-"):
        plan = rc.load_json(HERE / "designs.json")
        pred = plan["requested"][int(name[-1]) - 1]
        folder = BASE / "spacing" / pred["name"]
        for path, digest in rc.load_json(folder / "checksums.json").items():
            if rc.sha(path) != digest:
                raise ValueError("spacing record SHA-256 mismatch: " + path)
        analysis = rc.load_json(folder / "analysis.json")
        assert analysis["params"] == pred["params"]
        metas = [rc.load_json(folder / "records" / (rc.stem(s) + ".json")) for s in rc.SHIFTS]
        settings, printed = b.settings_for(pred, metas)
        design = b.cavity_scene.build(pred["params"])
        off = analysis["t_off_steps"]
    elif name == "C0":
        plan = rc.load_json(BASE / "control/plan.json")
        analysis = rc.load_json(BASE / "control/analysis.json")
        folder = BASE / "control/h-0.0001"
        inventory = rc.load_json(BASE / "control/records-sha256.json")
        for item in inventory:
            path = Path(item["path"])
            if path.parent != folder / "records" or rc.sha(path) != item["sha256"]:
                raise ValueError("C0 record SHA-256 mismatch: " + str(path))
        metas = [rc.load_json(folder / "records" / (rc.stem(s) + ".json")) for s in rc.SHIFTS]
        design = scene_mesh.build(plan["params"], 0.5)
        spec = RingdownSpec()
        settings = dict(asdict(spec), freq_max=max(design.sim._freq_max, float(np.max(design.freqs))))
        printed = dict(
            effective=settings,
            channels=["port0.V_port", "port0.I"],
            record_channels=["V", "I"],
            h=abs(metas[1]["s"]),
            stamps=[metas[0]["voltage_stamp_steps"], metas[0]["current_stamp_steps"]],
        )
        assert all(
            m["rfx_commit"] == b.PIN
            and set(m["field_dtypes"].values()) == {"float64"}
            and m["series_dtypes"] == {"V": "float64", "I": "float64"}
            for m in metas
        )
        assert printed["stamps"] == [1.0, 0.5] and [m["s"] for m in metas] == [
            0.0,
            1e-4,
            -1e-4,
            2e-4,
            -2e-4,
        ]
        off = plan["t_off_steps"]
    else:
        raise ValueError("unknown case " + name)
    records = []
    for shift in rc.SHIFTS:
        with np.load(folder / "records" / (rc.stem(shift) + ".npz"), allow_pickle=False) as f:
            records.append({k: f[k] for k in f.files})
    freqs = records[0]["freqs"].astype(np.float64)
    dt = float(records[0]["dt"])
    assert all(
        float(r["dt"]) == dt
        and np.array_equal(r["freqs"], freqs)
        and r["V"].dtype == r["I"].dtype == np.float64
        for r in records
    )
    assert np.array_equal(freqs, np.asarray(design.freqs))
    if name == "C0":
        assert len(freqs) == 123 and dt == plan["dt"] and len(records[0]["V"]) == plan["n"]
        n = len(records[0]["V"])
        steps = np.array([2 * n // 3, n])
        spectra = np.array(
            [rc.cumulative_s11(r["V"], r["I"], dt, freqs, metas[0]["impedance"], steps) for r in records]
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
            stored_acceptance=analysis["reference"]["acceptance_a"],
        )
    else:
        stored = analysis["reference"]
        dt = float(records[0]["dt"])
        nl = len(records[0]["V"])
        steps = np.array([2 * nl // 3, nl])
        freqs = records[0]["freqs"]
        z0 = metas[0]["impedance"]
        spectra = np.array([rc.cumulative_s11(r["V"], r["I"], dt, freqs, z0, steps) for r in records])
        h = float(records[1]["realized_shift"].mean() - records[2]["realized_shift"].mean())
        h2 = float(records[3]["realized_shift"].mean() - records[4]["realized_shift"].mean())
        deriv = (spectra[1] - spectra[2]) / h
        deriv2 = (spectra[3] - spectra[4]) / h2
        sref, dref = spectra[0, -1], deriv[-1]
        dj_all = 2 * np.mean(np.real(np.conj(spectra[0]) * deriv), axis=1)
        dj = float(dj_all[-1])
        hcheck = float(np.max(abs(dref - deriv2[-1])) / np.max(abs(dref)))
        aa = dict(
            S=float(np.max(abs(spectra[0, 0] - sref)) / np.max(abs(sref))),
            u=float(abs(dj_all[0] - dj) / abs(dj)),
            n_short=int(steps[0]),
        )
        aa["passed"] = aa["S"] <= 1e-3 and aa["u"] <= 1e-3
        ab = stored["acceptance_b"]
        if not np.allclose(sref, complex_array(stored["S"]), rtol=1e-11, atol=1e-13) or not np.isclose(
            dj, stored["dJ"], rtol=1e-10
        ):
            raise ValueError("recomputed reference differs from stored reference")
        ref = dict(
            S=sref,
            dS=dref,
            dJ=dj,
            derivative_2h_relative=hcheck,
            acceptance_a=aa,
            acceptance_b=ab,
            accepted=bool(aa["passed"] or ab["passed"]),
            acceptance_b_source="stored reference analysis (no refit)",
            T_L_steps=nl,
        )
    ys = [np.column_stack((r["V"], r["I"])) for r in records]
    h = printed["h"]
    print(name, "settings", json.dumps(rc.poles.safe(printed)), flush=True)
    return dict(
        name=name,
        design=design,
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


def check_completion(case, n, index):
    """Product's source refusal and an actual completion of the selected record."""
    d = case["design"]
    try:
        RingdownForward(
            d.sim,
            RingdownSpec(),
            lane="uniform",
            n_steps=n,
            grid=d.sim._build_realized_grid(),
            bins=d.freqs,
        )
    except ValueError as exc:
        if "still on inside the identification window" in str(exc):
            raise rules.CompletionRefused(str(exc)) from exc
        raise
    b.response(case["ys"][index][:n], case["dt"], case["freqs"], case["z0"], case["settings"])


def ladder(case):
    return rules.ladder(
        case["t_off_steps"], case["dt"], len(case["ys"][0]), lambda n, i: check_completion(case, n, i)
    )


def read_case(case, ns, cap=None, program_a=None):
    """Return numerical rows and suffix times; program_a optionally maps n to g_A sum."""
    if not ns or any(a >= c for a, c in zip(ns, ns[1:])):
        raise ValueError("rows must be nonempty and strictly increasing")
    dt, freqs, z, settings = (case[k] for k in ("dt", "freqs", "z0", "settings"))
    ys, dy, dy2, h, ref = (case[k] for k in ("ys", "dy", "dy2", "h", "ref"))
    dj, sr = ref["dJ"], ref["S"]
    jr = float(np.mean(abs(sr) ** 2))
    if not np.isfinite(dj) or dj == 0 or jr == 0:
        raise ValueError("invalid reference")
    rows = []
    for n in ns:
        try:
            d = case["design"]
            RingdownForward(
                d.sim,
                RingdownSpec(),
                lane="uniform",
                n_steps=n,
                grid=d.sim._build_realized_grid(),
                bins=d.freqs,
            )
        except ValueError as exc:
            if "still on inside the identification window" not in str(exc):
                raise
            rows.append(rules.refusal_row(n, str(exc)))
            continue
        row = dict(n=n, refused=False, failures=[])
        try:
            s, df, k = b.frozen(ys[0][:n], dy[:n], dt, freqs, z, settings)
            j = float(np.mean(abs(s) ** 2))
            row.update(
                S64=np.stack([s.real, s.imag], axis=-1),
                J=j,
                D_F=df,
                F_count=k,
                e_S64=float(max(abs(s - sr)) / max(abs(sr))),
                e_J=abs(j - jr) / abs(jr),
                e_F=abs(df - dj) / abs(dj),
            )
            if program_a is not None:
                row.update(g_A_sum=program_a[n], replica_row_error=abs(df - program_a[n]) / abs(dj))
        except Exception as exc:
            row.update(
                S64=None, J=np.nan, D_F=np.nan, F_count=None, e_S64=np.inf, e_J=np.inf, e_F=np.inf
            )
            row["failures"].append("F: " + repr(exc))
        for label, direction, ip, im, hh in [("P", dy, 1, 2, h), ("P_2h", dy2, 3, 4, 2 * h)]:
            try:
                v, counts = b.perturbed(
                    ys[0][:n], direction[:n], ys[ip][:n], ys[im][:n], hh, dt, freqs, z, settings
                )
                row.update({f"D_{label}": v, f"{label}_counts": counts})
            except Exception as exc:
                row.update({f"D_{label}": np.nan, f"{label}_counts": [None, None]})
                row["failures"].append(label + ": " + repr(exc))
        try:
            jp, kp = b.response(ys[1][:n], dt, freqs, z, settings)
            jm, km = b.response(ys[2][:n], dt, freqs, z, settings)
            row.update(D_Pprime=(jp - jm) / (2 * h), Pprime_counts=[kp, km])
        except Exception as exc:
            row.update(D_Pprime=np.nan, Pprime_counts=[None, None])
            row["failures"].append("Pprime: " + repr(exc))
        check = abs(row["D_P"] - row["D_P_2h"]) / abs(dj)
        cannot = bool(not np.isfinite([row["D_P"], row["D_P_2h"], check]).all() or check > b.BAR)
        row.update(
            P_2h_relative=check,
            P_cannot_judge=cannot,
            P_counts_match=bool(None not in row["P_counts"] and len(set(row["P_counts"])) == 1),
            e_P=np.inf if cannot else abs(row["D_P"] - dj) / abs(dj),
            e_Pprime=abs(row["D_Pprime"] - dj) / abs(dj),
        )
        rows.append(row)
        print(
            case["name"],
            n,
            json.dumps(rc.poles.safe({k: v for k, v in row.items() if k != "S64"})),
            flush=True,
        )
        jax.clear_caches()
    cap = ns[-1] if cap is None else cap
    tc = {q: rules.shortest(ns, [r["e_" + q] for r in rows], cap) for q in rules.QUANTITIES}
    return dict(
        case=case["name"],
        settings=case["printed"],
        dt=dt,
        h=h,
        eta=b.ETA,
        reference=dict(ref, J=jr),
        rows=rows,
        T_c=tc,
    )
