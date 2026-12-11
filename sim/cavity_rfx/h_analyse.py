"""H measurements from frozen bins; all interpretation belongs to the lead."""
from __future__ import annotations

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

import h_run as hr
import e1_completion as ec
import e2_gradient as eg
import e4_method as em
import e4_run as er
import e4_scene as es
import rg_common as rg


def read(path):
    return json.loads(path.read_text())


def plain(data, n, dt, freqs):
    """E4's complex128 DFT and wire S11 map, with both FDTD JVP records."""
    import jax
    t = time.perf_counter()
    C = ec.plain_dft(data["y"][:n], dt, freqs)
    half = np.exp(1j * np.pi * freqs * dt)
    gs = []
    for k in range(2):
        dC = ec.plain_dft(data[f"dy{k}"][:n], dt, freqs)
        with jax.enable_x64():
            s, g = eg.s11_grad_of_spectra(C, dC, half, z0=50., freqs=freqs, dt=dt)
        gs.append(g)
    return np.asarray(s), np.asarray(gs), time.perf_counter() - t


def errors(s, g, sr, gr):
    return dict(value=em.strip_arrays(em.value_metrics(s, sr)),
                e_g=[eg.rel_max_error(v, r) for v, r in zip(g, gr)],
                finite=bool(np.all(np.isfinite(s)) and np.all(np.isfinite(g))))


def rules(poles, T):
    """Both exemptions operate on retained poles, per original simulation step."""
    decl_static, product_static, decl_grow, product_grow = [], [], [], []
    for p in poles:
        f, lam = abs(p["f_hz"]), p["abs_lambda"]
        d = f < 1e6 and abs(lam - 1) < 1e-6
        q = f < 1 / T and abs(lam - 1) < 1e-6
        if d:
            decl_static.append(p)
        if q:
            product_static.append(p)
        if lam > 1 and not d:
            decl_grow.append(p)
        if lam > 1 and not q:
            product_grow.append(p)
    return dict(declaration_rule1=dict(exempt=decl_static, kept_growing=decl_grow,
                                      no_kept_growing=not decl_grow),
                product_rule=dict(exempt=product_static, kept_growing=product_grow,
                                  no_kept_growing=not product_grow))


def witness(s, se, g, ge, sr, gr, w2):
    actual = np.max(abs(s - sr))
    we = float(np.max(abs(s - se)))
    ae = np.max(abs(g - gr), axis=1)
    wg = np.max(abs(g - ge), axis=1)
    return dict(W2_value=w2, WE_value=we,
                W2_over_actual=None if not actual or w2 is None else w2 / actual,
                WE_over_actual=None if not actual else we / actual,
                value_ratio_applicable=bool(actual > 1e-5),
                rho_g=[float(w / a) if a > 0 else None for w, a in zip(wg, ae)],
                gradient_witness_relative=wg / np.max(abs(gr), axis=1),
                rho_g_applicable=[bool(eg.rel_max_error(v, r) > 1e-4) for v, r in zip(g, gr)])


def measure_floor(out, dt, freqs):
    floors = []
    for k in (1, 2):
        with np.load(out / f"floor_{k}.npz") as d:
            floors.append(plain(d, len(d["y"]), dt, freqs)[:2])
    fs, fg = floors[0]
    ds, dg = abs(fs - floors[1][0]), abs(fg - floors[1][1])
    with np.errstate(divide="ignore", invalid="ignore"):
        perbin = dg / abs(fg)
    workers = [read(out / f"floor_{k}.json") for k in (1, 2)]
    floor = dict(value_relative=float(ds.max() / abs(fs).max()),
        gradient_relative=[float(v.max() / abs(g).max()) for v, g in zip(dg, fg)],
        per_bin_value_absolute=ds, per_bin_gradient_absolute=dg,
        per_bin_gradient_relative=perbin, workers=workers,
        record_steps=workers[0]["steps"],
        definition="two fresh-process records at job start; reevaluated on frozen bins before reference or ladder; per-bin relative gradient floor normalizes by first-run gradient")
    hr.write(out / "floor.json", floor)
    return floor



def product_status(source, n, declared):
    """Only an explicit recorded status permits a missing product result."""
    arrays = source / f"product_{n}.npz"
    meta = source / f"product_{n}.json"
    status = declared.get(n)
    if status is None and meta.exists():
        status = read(meta).get("status")
    if status is not None and status.startswith("not run:"):
        if arrays.exists():
            raise ValueError(f"not-run status conflicts with existing product arrays at {n}")
        return status
    if not arrays.exists() or not meta.exists():
        raise FileNotFoundError(f"product rung {n} missing without an explicit not-run status")
    if n in declared:
        raise ValueError("product status must start with 'not run:'")
    return None


def declaration_tables(result):
    """Facts for H-a..H-e; preserve unavailable product rows in every table."""
    missing = [r for r in result["completed"] if r.get("status", "").startswith("not run:")]
    rows = {
        "H-a": result["completed"], "H-b": result["completed"],
        "H-c": result["plain"], "H-d": result["completed"],
        "H-e": [dict(steps=r["steps"], H_e=r["H_e"]) for r in result["plain"]],
    }
    return {name: dict(rows=value, not_run_product_rungs=missing, interpretation='')
            for name, value in rows.items()}

def analyse(out, *, source=None, product_not_run=None):
    import jax
    source = out if source is None else Path(source)
    out.mkdir(parents=True, exist_ok=True)
    product_not_run = product_not_run or {}
    plan = read(source / "plan.json")
    if set(product_not_run) - set(plan["completed_steps"]):
        raise ValueError("not-run status refers to an undeclared rung")
    dt, tau = plan["dt"], plan["tau_s"]
    path = source / "bins_hz.txt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != plan["bins_sha256"]:
        raise RuntimeError("fixed bin file changed")
    f = np.loadtxt(path)
    data = np.load(source / "reference.npz")
    sr, gr, ref_dft_wall = plain(data, plan["reference_steps"], dt, f)
    sw, gw, witness_wall = plain(data, plan["reference_witness_steps"], dt, f)
    rmeta = read(source / "reference.json")
    result = dict(input_directory=str(source.resolve()), explicit_product_not_run=product_not_run,
                  acquisition_environment=rmeta.get("environment"), plan=plan, bins_sha256=digest, environment=hr.hs.environment(),
                  parameters=list(hr.PARAMS),
                  witness_definitions=dict(rho_g="max|g_half-g_quarter| / max|g_half-g_reference|",
                      product_W2="public lazy report W2 (host float64, same record)",
                      product_WE="traced forward s_params vs s_params_long",
                      lane_W2="E4 same record, [T/2,T] vs [T/2,0.9T]",
                      lane_WE="E4 same record, [T/2,T] vs [T/4,T]"),
                  reference=dict(steps=plan["reference_steps"],
                      wall_s=rmeta["wall_s"] + ref_dft_wall, acquisition=rmeta,
                      dft_wall_s=ref_dft_wall),
                  reference_witness=dict(**errors(sw, gw, sr, gr), wall_s=witness_wall),
                  plain=[], completed=[])
    trace = dict(freqs_hz=f, reference_s=sr, reference_g=gr,
                 reference_witness_s=sw, reference_witness_g=gw)
    result["floor"] = read(source / "floor.json")
    perbin = np.asarray(result["floor"]["per_bin_gradient_relative"], dtype=float)
    f0 = 6.08e9 if plan["cpu_smoke"] else plan["identification"]["selected"]["f_hz"]
    q0 = 2607. if plan["cpu_smoke"] else plan["identification"]["selected"]["Q"]
    tm = np.flatnonzero(abs(f - f0) <= 5 * f0 / (2 * q0))
    center = int(np.argmin(abs(f - f0)))
    result["tm110"] = dict(center_bin=center, center_frequency_hz=float(f[center]),
                            indices=tm, alpha_per_s=1 / tau)
    for n in plan["plain_steps"]:
        rung_data = np.load(source / f"record_{n}.npz")
        s, g, wall = plain(rung_data, n, dt, f)
        acquisition = read(source / f"record_{n}.json")
        x = n * dt / tau
        envelope = (1 + x) * np.exp(-x)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_error = abs(g[:, tm] - gr[:, tm]) / abs(gr[:, tm])
        row = dict(steps=n, T_s=n * dt, T_over_tau=x, **errors(s, g, sr, gr),
                   dft_wall_s=wall, acquisition=acquisition, wall_s=wall + acquisition["wall_s"],
                   H_e=dict(bin_indices=tm, per_bin_gradient_error=per_error,
                       envelope=envelope, ratio=per_error / envelope,
                       per_bin_floor=perbin[:, tm],
                       error_ge_10_floor=per_error >= 10 * perbin[:, tm]))
        result["plain"].append(row)
        trace.update({f"plain_s_{n}": s, f"plain_g_{n}": g})
    # Lane JAX completion is E4/E3' (float64). Scope x64 to analysis, never FDTD.
    with jax.enable_x64(), em.e1_map_context(es.FREQ_MAX_HZ):
        for n in plan["completed_steps"]:
            pulse = plan["pulse"]
            times = np.arange(n) * dt
            u = (times - pulse["t0_s"]) / pulse["tau_s"]
            drive = abs(-2 * u * np.exp(-u * u))
            source_ratio = float(drive[round(n / 4):].max() / drive.max())
            status = product_status(source, n, product_not_run)
            if status is not None:
                row = dict(method="product", steps=n, T_s=n * dt, T_over_tau=n * dt / tau,
                           status=status, finite=None, e_g=[None, None], value=None,
                           W2_value=None, WE_value=None, rho_g=[None, None], wall_s=None)
                result["completed"].append(row)
            else:
                p = np.load(source / f"product_{n}.npz")
                meta = read(source / f"product_{n}.json")
                s, se = p["s"], p["se"]
                g, ge = np.array([p[f"g{k}"] for k in range(2)]), np.array([p[f"ge{k}"] for k in range(2)])
                ws = meta["report"]["witnesses"]
                w2 = next((w["value"] for w in ws if w["name"] == "W2"), None)
                row = dict(status="ok", method="product", steps=n, T_s=n * dt, T_over_tau=n * dt / tau,
                           **errors(s, g, sr, gr), **witness(s, se, g, ge, sr, gr, w2),
                           **rules(meta["report"]["poles"], n * dt), acquisition=meta,
                           wall_s=meta["wall_s"], max_abs_s=float(abs(s).max()),
                           source_ratio_quarter_window=source_ratio,
                           gradient_witness_determined=bool(source_ratio <= 1e-6 and np.all(np.isfinite(ge))
                                                            and np.all(np.isfinite(g))),
                           pole_rules_determined=bool(meta["report"]["poles"]))
                result["completed"].append(row)
                trace.update({f"product_s_{n}": s, f"product_g_{n}": g,
                              f"product_se_{n}": se, f"product_ge_{n}": ge})
            d = np.load(source / f"record_{n}.npz")
            acq = read(source / f"record_{n}.json")
            t = time.perf_counter()
            with em.cached_host_identification():
                y, tangents = d["y"], [d[f"dy{k}"] for k in range(2)]
                win = rg.gradients_on_windows(y, tangents, dt, f, 50., n)
                poles = []
                if win["half"]["ok"]:
                    a, b = rg.windows(n)["half"]
                    _, model = em.host_model(y[a:b], dt)
                    poles = [dict(f_hz=float(v.imag / (2 * np.pi)),
                                  abs_lambda=float(abs(np.exp(v * dt)))) for v in model.s]
            wall = time.perf_counter() - t
            row = dict(status="ok", method="lane_multichannel", steps=n, T_s=n * dt, T_over_tau=n * dt / tau,
                       acquisition=acq, completion_wall_s=wall, wall_s=wall + acq["wall_s"],
                       windows={k: {kk: vv for kk, vv in v.items() if kk not in ("s11", "grads")}
                                for k, v in win.items()}, **rules(poles, n * dt),
                       source_ratio_quarter_window=source_ratio,
                       pole_rules_determined=bool(poles))
            if all(w["ok"] for w in win.values()):
                s, se, ss = [win[k]["s11"] for k in ("half", "q1", "split")]
                g, ge = [np.asarray(win[k]["grads"]) for k in ("half", "q1")]
                row.update(**errors(s, g, sr, gr), **witness(s, se, g, ge, sr, gr, float(abs(s - ss).max())),
                           max_abs_s=float(abs(s).max()),
                           gradient_witness_determined=bool(source_ratio <= 1e-6 and np.all(np.isfinite(ge))
                                                            and np.all(np.isfinite(g))))
                trace.update({f"lane_s_{n}": s, f"lane_g_{n}": g,
                              f"lane_se_{n}": se, f"lane_ge_{n}": ge, f"lane_split_s_{n}": ss})
            else:
                row.update(status="analysis failed", finite=False, failure="one or more identification windows failed",
                           e_g=[None, None], value=None, W2_value=None, WE_value=None, rho_g=[None, None])
            row.update(peak_device_bytes=er._device_peak_bytes(), peak_host_bytes=er._maxrss_bytes())
            result["completed"].append(row)
            hr.write(out / "h_results.json", result)
            np.savez(out / "h_traces.npz", **trace)
            print("H_ANALYSED", out.name, n, "product_finite", result["completed"][-2]["finite"],
                  "lane_finite", row["finite"], flush=True)
            jax.clear_caches()
    peaks = [er._device_peak_bytes(), rmeta["peak_device_bytes"]]
    peaks += [r.get("acquisition", {}).get("peak_device_bytes") for r in result["plain"] + result["completed"]]
    result["peak_device_bytes"] = max((v for v in peaks if v is not None), default=None)
    result["peak_host_bytes"] = er._maxrss_bytes()
    result["declaration_tables"] = declaration_tables(result)
    hr.write(out / "h_tables.json", result["declaration_tables"])
    hr.write(out / "h_results.json", result)
    np.savez(out / "h_traces.npz", **trace)
    plot(out, result)
    return result


def plot(out, result):
    """Simulation input or post-processing routine."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for method in ("plain", "product", "lane_multichannel"):
        rows = result["plain"] if method == "plain" else [r for r in result["completed"] if r["method"] == method]
        x = [r["T_s"] * 1e9 for r in rows]
        ys = [[(r.get("value") or {}).get(key, np.nan) for r in rows]
              for key in ("max_abs_dmag_db", "max_abs_darg_deg")]
        ys += [[r["e_g"][k] for r in rows] for k in (0, 1)]
        for ax, y in zip(axes.flat, ys):
            ax.loglog(x, y, "o-", label=method)
    for ax, label in zip(axes.flat, ("max magnitude error (dB)", "max phase error (deg)",
                                   "relative gradient error: ln eps_r", "relative gradient error: ln sigma")):
        ax.set(xlabel="record length (ns)", ylabel=label)
        ax.grid(True, which="both", alpha=.2)
    missing = [f"{r['steps']} steps: {r['status']}" for r in result["completed"]
               if r.get("status", "").startswith("not run:")]
    if missing:
        fig.get_layout_engine().set(rect=(0, .06, 1, .94))
        fig.text(.01, .015, "Product " + "; ".join(missing), fontsize=7, wrap=True)
    axes[0, 0].legend()
    fig.suptitle("H CPU plumbing only" if result["plan"]["cpu_smoke"] else "H board " + result["plan"]["board"])
    fig.savefig(out / "h_errors.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boards", nargs="+", choices=hr.BOARDS)
    p.add_argument("--source", type=Path, help="read-only acquisition root containing h_run.json and board_N")
    p.add_argument("--product-not-run", nargs=2, action="append", default=[], metavar=("STEPS", "STATUS"))
    a = p.parse_args()
    source = a.source or a.out
    if a.source and a.out.resolve() == source.resolve():
        raise ValueError("recovery requires a separate output subdirectory")
    a.out.mkdir(parents=True, exist_ok=True)
    runs = read(source / "h_run.json")
    missing = {int(n): status for n, status in a.product_not_run}
    if missing and len(a.boards or runs["boards"]) != 1:
        raise ValueError("explicit not-run statuses require exactly one board")
    for board in sorted(set(a.boards or runs["boards"])):
        if board not in runs["boards"]:
            raise ValueError(f"board {board} was not requested in h_run.json")
        collected = a.out / f"board_{board}_collected.json"
        if collected.exists():
            manifest = read(collected)
            current = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (hr.HERE / "h_run.py", hr.HERE / "h_analyse.py")}
            if manifest["implementation_sha256"] != current:
                raise RuntimeError("collected board belongs to a different implementation")
            for name, digest in manifest["artifacts_sha256"].items():
                if hashlib.sha256((a.out / name).read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f"collected artifact changed: {name}")
            print("H_COLLECTED_VERIFIED", board, flush=True)
            continue
        result = analyse(a.out / f"board_{board}", source=source / f"board_{board}",
                         product_not_run=missing)
        summary = dict(board=board, cpu_smoke=runs["cpu_smoke"], bins_sha256=result["bins_sha256"],
                       floor=result["floor"]["value_relative"],
                       reference_witness=result["reference_witness"], plain_rows=len(result["plain"]),
                       completed_rows=[{k: r.get(k) for k in ("method", "steps", "status", "finite", "e_g", "W2_value", "WE_value", "rho_g")}
                                       for r in result["completed"]])
        hr.write(a.out / f"summary_{board}.json", summary)
        print("H_DONE", json.dumps(hr.clean(summary)), flush=True)
        
        # board artifact before publishing the collection marker, which is also
        # the guard against repeating the expensive analysis in the final pass.
        files = sorted((a.out / f"board_{board}").iterdir()) + [a.out / f"summary_{board}.json"]
        hashes = {}
        for path in files:
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            hashes[str(path.relative_to(a.out))] = digest
        hr.write(collected, dict(board=board, artifacts_sha256=hashes,
                                 collection="all board outputs flushed at destination before next board"))
        with collected.open("rb") as stream:
            os.fsync(stream.fileno())
        print("H_COLLECTED", board, flush=True)


if __name__ == "__main__":
    main()
