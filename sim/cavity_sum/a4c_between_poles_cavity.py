from __future__ import annotations
import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np




@dataclass
class Configuration:
    """Supply all record, modal, grid, role and comparator inputs explicitly."""

    dt: float
    n: int
    frequencies: np.ndarray
    roles: tuple[str, ...]
    poles: np.ndarray
    named_targets: dict[str, float]
    window: tuple[int, int]
    later_window: tuple[int, int]
    counts: np.ndarray
    lower_bound: int
    floor_count: int
    comparator_steps: np.ndarray
    expected_steps: np.ndarray
    stored_gradient: np.ndarray
    stored_reference: np.ndarray
    floor_override: dict[int, float] = field(default_factory=dict)
    pole_metadata: list[dict] = field(default_factory=list)


def nearest(poles, frequency):
    """Return the nearest pole index, choosing lower frequency on a tie."""
    return min(range(len(poles)), key=lambda k: (abs(poles[k, 0] - frequency),
                                                poles[k, 0]))


def gradient_of_spectra(c, dc, config):
    """Apply the pinned S11 chain once, enabling JAX x64 only for that call."""
    import jax
    from e2_gradient import s11_grad_of_spectra

    with jax.enable_x64():
        _, g = s11_grad_of_spectra(
            c, dc, np.exp(1j * np.pi * config.frequencies * config.dt),
            z0=50., freqs=config.frequencies, dt=config.dt)
    return np.asarray(g, dtype=np.complex128)


def prefix_route(y, dy, config, ends):
    """Compute the pinned plain DFT at all ends and its S11 gradient."""
    from e1_completion import plain_dft
    c = plain_dft(y[:, :2], config.dt, config.frequencies, ends=ends)
    dc = plain_dft(dy[:, :2], config.dt, config.frequencies, ends=ends)
    g = np.asarray([gradient_of_spectra(a, b, config) for a, b in zip(c, dc)])
    return c, dc, g


def fit_records(y, dy, config, window):
    """Fit normalized real pole columns and unscale coefficients at time zero.

    Primal columns are cos, sin per pole. Tangent columns append t*cos,
    t*sin per pole. Each fit uses float64 lstsq(rcond=None) independently.
    """
    start, stop = window
    t = np.arange(start, stop, dtype=np.float64) * config.dt
    f, alpha = config.poles.T
    e = np.exp(-t[:, None] * alpha)
    angle = t[:, None] * (2 * np.pi * f)
    base = np.stack((e * np.cos(angle), e * np.sin(angle)), axis=2).reshape(len(t), -1)
    tangent = np.concatenate((base, t[:, None] * base), axis=1)
    result = {"window": list(window)}
    for label, matrix, data in (("y", base, y[start:stop, :2]),
                                ("dy0", tangent, dy[start:stop, :2])):
        scale = np.linalg.norm(matrix, axis=0)
        normalized = matrix / scale
        coef, _, rank, _ = np.linalg.lstsq(normalized, data, rcond=None)
        residual = np.linalg.norm(normalized @ coef - data, axis=0) / np.linalg.norm(data, axis=0)
        coef = coef / scale[:, None]
        residues = (coef[0::2] - 1j * coef[1::2]) / 2
        result[label] = {"rank": int(rank), "required_rank": matrix.shape[1],
                         "relative_residual": residual, "residues": residues}
    k = len(config.poles)
    result["r"] = result["y"]["residues"]
    result["dr"] = result["dy0"]["residues"][:k]
    result["rds"] = result["dy0"]["residues"][k:]
    return result


def finite_sums(s, starts, n, dt, frequencies):
    """Return dt*sum exp(z*n) and dt*sum t_n*exp(z*n), starts <= n < N.

    The second series is the derivative of the finite geometric series.
    Every pole has positive decay, so its denominator is nonzero.
    """
    z = (s[None, :] - 2j * np.pi * frequencies[:, None]) * dt
    a = np.asarray(starts)[:, None, None]
    denominator = -np.expm1(z)
    first = np.exp(a * z)
    last = np.exp(n * z)
    difference = first * (-np.expm1((n - a) * z))
    total = difference / denominator
    weighted = (a * first - n * last) / denominator + np.exp(z) * difference / denominator**2
    return dt * total, dt**2 * weighted


def model_tails(fit, config):
    """Sum each supplied positive pole and its conjugate exactly once."""
    s = -config.poles[:, 1] + 2j * np.pi * config.poles[:, 0]
    k = len(s)
    s = np.concatenate((s, s.conj()))
    sums, weighted = finite_sums(s, config.counts, config.n, config.dt, config.frequencies)
    r = np.concatenate((fit["r"], fit["r"].conj()))
    dr = np.concatenate((fit["dr"], fit["dr"].conj()))
    rds = np.concatenate((fit["rds"], fit["rds"].conj()))
    primal = sums[..., None] * r
    tangent = sums[..., None] * dr + weighted[..., None] * rds
    return primal[:, :, :k] + primal[:, :, k:], tangent[:, :, :k] + tangent[:, :, k:]


def predictions(fit, config, full_c, full_dc):
    """Subtract all, nearest-only and distinct named-mode tails before S11."""
    primal, tangent = model_tails(fit, config)
    nearest_indices = [nearest(config.poles, f) for f in config.frequencies]
    named = sorted({nearest(config.poles, f) for f in config.named_targets.values()})
    masks = {"pred": np.ones((len(config.frequencies), len(config.poles))),
             "one": np.eye(len(config.poles))[nearest_indices],
             "three": np.broadcast_to(np.isin(np.arange(len(config.poles)), named),
                                       (len(config.frequencies), len(config.poles)))}
    result = {}
    for label, mask in masks.items():
        c = full_c - np.sum(primal * mask[None, :, :, None], axis=2)
        dc = full_dc - np.sum(tangent * mask[None, :, :, None], axis=2)
        result[label] = np.asarray([gradient_of_spectra(a, b, config) for a, b in zip(c, dc)])
    return result


def clean(value):
    """Encode unformed numbers as null and complex diagnostics as real/imag."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": clean(float(value.real)), "imag": clean(float(value.imag))}
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path, result):
    """Write strict JSON with no numeric placeholders for unformed values."""
    path.write_text(json.dumps(clean(result), indent=2, allow_nan=False) + "\n")


def comparator_report(config, computed, full):
    """Check stored steps first, then every stored prefix and reference bin."""
    if not np.array_equal(config.comparator_steps, config.expected_steps):
        return {"passed": False, "steps_equal": False,
                "stored_steps": config.comparator_steps, "expected_steps": config.expected_steps}
    tolerance = 1e-9 * np.abs(config.stored_reference)
    failed = []
    for i, j in np.argwhere(~(np.abs(computed - config.stored_gradient) <= tolerance)):
        failed.append({"step": int(config.comparator_steps[i]),
                       "frequency_hz": float(config.frequencies[j]),
                       "absolute_difference": abs(computed[i, j] - config.stored_gradient[i, j]),
                       "tolerance": tolerance[j]})
    for j in np.flatnonzero(~(np.abs(full - config.stored_reference) <= tolerance)):
        failed.append({"step": config.n, "frequency_hz": float(config.frequencies[j]),
                       "absolute_difference": abs(full[j] - config.stored_reference[j]),
                       "tolerance": tolerance[j]})
    return {"passed": not failed, "steps_equal": True, "failures": failed,
            "relative_tolerance": 1e-9}


def make_figure(config, result, curves, out):
    """Draw median/worst eligible judged bins once, and formable controls."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eligible = sorted((b for b in result["bins"] if b["role"] == "judged"
                       and b["raw_reading"] in ("E1", "E2")),
                      key=lambda b: (b["max_relative_miss"], b["frequency_hz"]))
    chosen = []
    if eligible:
        chosen = [eligible[(len(eligible) - 1) // 2]["index"], eligible[-1]["index"]]
    chosen += [b["index"] for b in result["bins"] if b["role"] != "judged"
               and np.any(np.isfinite(curves["eps_pred"][:, b["index"]]))]
    chosen = list(dict.fromkeys(chosen))
    fig, axes = plt.subplots(max(1, len(chosen)), 1, figsize=(8, 3.4 * max(1, len(chosen))),
                             squeeze=False)
    no_marker = []
    for ax, j in zip(axes[:, 0], chosen):
        for name in ("eps_meas", "eps_pred", "eps_1", "eps_3", "est"):
            ax.semilogy(config.counts * config.dt, curves[name][:, j], label=name)
        bin_result = result["bins"][j]
        marker = bin_result["worst_count"]
        if marker is None:
            no_marker.append(config.frequencies[j])
        else:
            i = int(np.flatnonzero(config.counts == marker)[0])
            ax.plot(marker * config.dt, curves["eps_pred"][i, j], "ko")
        ax.set(title=f'{config.frequencies[j] / 1e9:.9g} GHz ({config.roles[j]})',
               xlabel="T from record start (s)", ylabel="Normalized error")
        ax.legend(ncol=5, fontsize=8)
        ax.grid(True)
    if not chosen:
        axes[0, 0].text(.5, .5, "No formable selected curves", ha="center")
    caption = "Marker: earliest compared count with largest relative prediction miss."
    if no_marker:
        caption += " No compared count; no marker at " + ", ".join(f"{f / 1e9:.9g} GHz" for f in no_marker) + "."
    fig.text(.02, .01, caption, fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(out / "fig_a4c.png", dpi=160)
    plt.close(fig)
    return {"bin_indices": chosen, "caption": caption}


def analyse(y, dy, config, out):
    """Run C0, reference, C1, floor and readings through the production entry.

    A C0 failure writes only the check report. Raw readings precede control
    gating; no finite-record result changes any manuscript claim.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("a4c_curves.csv", "fig_a4c.png"):
        (out / name).unlink(missing_ok=True)
    if y.shape[0] != config.n or dy.shape[0] != config.n or min(y.shape[1], dy.shape[1]) < 2:
        raise ValueError("records must have N samples and at least V, I columns")
    if not np.array_equal(config.comparator_steps, config.expected_steps):
        result = {"checks": {"C0": comparator_report(config, None, None)}}
        write_json(out / "a4c_result.json", result)
        return result
    ends = np.unique(np.concatenate((config.counts, config.comparator_steps,
                                    [config.floor_count, config.n])))
    c, dc, g = prefix_route(y, dy, config, ends)
    indices = np.searchsorted(ends, config.counts)
    full_c, full_dc, full = c[-1], dc[-1], g[-1]
    c0 = comparator_report(config, g[np.searchsorted(ends, config.comparator_steps)], full)
    result = {"checks": {"C0": c0}}
    if not c0["passed"]:
        write_json(out / "a4c_result.json", result)
        return result
    fits = [fit_records(y, dy, config, w) for w in (config.window, config.later_window)]
    rank_ok = all(f[label]["rank"] == f[label]["required_rank"]
                  for f in fits for label in ("y", "dy0"))
    shape = (len(config.counts), len(config.frequencies))
    pred = {label: np.full(shape, np.nan, dtype=np.complex128) for label in ("pred", "one", "three")}
    later = np.full(shape, np.nan, dtype=np.complex128)
    if rank_ok:
        pred = predictions(fits[0], config, full_c, full_dc)
        later = predictions(fits[1], config, full_c, full_dc)["pred"]
    measured = g[indices]
    with np.errstate(divide="ignore", invalid="ignore"):
        meas_error = np.abs(measured - full) / np.abs(full)
        errors = {label: np.abs(value - full) / np.abs(full) for label, value in pred.items()}
        later_error = np.abs(later - full) / np.abs(full)
        floor = np.abs(g[np.searchsorted(ends, config.floor_count)] - full) / np.abs(full)
    for j, value in config.floor_override.items():
        floor[j] = value
    nearest_indices = [nearest(config.poles, f) for f in config.frequencies]
    x = config.counts[:, None] * config.dt * config.poles[nearest_indices, 1]
    est = (1 + x) * np.exp(-x)
    compared = ((config.counts[:, None] >= config.lower_bound) & np.isfinite(meas_error)
                & np.isfinite(errors["pred"]) & (meas_error > 0) & (meas_error >= 50 * floor))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = {"eps_1_over_meas": errors["one"] / meas_error,
                  "eps_3_over_meas": errors["three"] / meas_error,
                  "eps_meas_over_est": meas_error / est,
                  "eps_pred_over_meas": errors["pred"] / meas_error}
        phase = np.angle((pred["pred"] - full) / (measured - full))
    phase[(pred["pred"] == full) | (measured == full)] = np.nan
    phase[phase == -np.pi] = np.pi
    result.update({"poles": config.pole_metadata or config.poles.tolist(),
                   "named_pole_indices": {name: nearest(config.poles, target)
                                          for name, target in config.named_targets.items()},
                   "fits": fits, "grid_count": len(config.counts),
                   "candidate_count": int(np.count_nonzero(config.counts >= config.lower_bound)),
                   "configuration": {k: v for k, v in vars(config).items()
                                     if k not in ("stored_gradient", "stored_reference")},
                   "bins": []})
    for j, frequency in enumerate(config.frequencies):
        selected = compared[:, j]
        count = int(np.count_nonzero(selected))
        stability = None
        score = None
        worst_count = None
        if count:
            miss = np.abs(ratios["eps_pred_over_meas"][:, j] - 1)
            positions = np.flatnonzero(selected)
            worst = positions[np.argmax(miss[selected])]
            score, worst_count = float(miss[worst]), int(config.counts[worst])
            if np.all(np.isfinite(later_error[selected, j])):
                stability = float(np.max(np.abs(errors["pred"][selected, j] - later_error[selected, j])
                                         / meas_error[selected, j]))
        if not np.isfinite(full[j]) or full[j] == 0 or not np.isfinite(floor[j]):
            reading = "cannot judge (reference)"
        elif not rank_ok or (count and (stability is None or stability > .02)):
            reading = "cannot judge (fit)"
        elif count < 20:
            reading = "cannot judge (samples)"
        else:
            reading = "E1" if score <= .10 else "E2"
        result["bins"].append({"index": j, "frequency_hz": frequency, "role": config.roles[j],
                               "nearest_pole_index": nearest_indices[j], "raw_reading": reading,
                               "I": stability, "F": floor[j], "compared_count": count,
                               "max_relative_miss": score, "worst_count": worst_count})
    controls_pass = all(b["raw_reading"] == "E1" for b in result["bins"] if b["role"] != "judged")
    for b in result["bins"]:
        b["final_reading"] = ("cannot judge (control)" if b["role"] == "judged" and not controls_pass
                              else b["raw_reading"])
    judged = [b for b in result["bins"] if b["role"] == "judged"]
    categories = {label: [b["frequency_hz"] for b in judged if b["final_reading"] == label]
                  for label in ("E1", "E2")}
    categories["cannot_judge"] = [b["frequency_hz"] for b in judged if b["final_reading"] not in ("E1", "E2")]
    result["part_reading"] = ("predicts" if judged and len(categories["E1"]) == len(judged)
                              else "does not at " + ", ".join(str(f) for f in categories["E2"])
                              if categories["E2"] else "cannot judge")
    result["categories"] = categories
    result["checks"]["C1"] = {"ranks_passed": rank_ok,
                                 "per_bin": [{"frequency_hz": b["frequency_hz"], "I": b["I"],
                                              "passed": (False if not rank_ok else
                                                         None if b["compared_count"] == 0 else
                                                         b["I"] is not None and b["I"] <= .02)}
                                             for b in result["bins"]], "bar": .02}
    curves = {"eps_meas": meas_error, "eps_pred": errors["pred"], "eps_1": errors["one"],
              "eps_3": errors["three"], "est": est, "phase": phase, **ratios}
    rows = []
    for j, frequency in enumerate(config.frequencies):
        for i, n in enumerate(config.counts):
            rows.append({"frequency_hz": frequency, "role": config.roles[j], "count": n,
                         "T_s": n * config.dt, "compared": bool(compared[i, j]),
                         **{name: clean(values[i, j]) for name, values in curves.items()}})
    result["curves"] = rows
    with (out / "a4c_curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: "null" if value is None else value for key, value in row.items()}
                         for row in rows)
    result["figure"] = make_figure(config, result, curves, out)
    write_json(out / "a4c_result.json", result)
    return result


def production_configuration(plan, analysis, fullband, bins, trace, n):
    """Parse and refuse changes to the stored cavity experiment."""
    dt = float(plan["dt"])
    if n != 4412429 or dt != 9.532874347654823e-13:
        raise ValueError("stored record length or dt differs from Design")
    if len(bins) != 434 or not np.array_equal(bins[323:334], np.arange(9.52e9, 9.7201e9, 20e6)):
        raise ValueError("the eleven judged bins are absent")
    modes = analysis["modes"]
    targets = {name: float(modes[name]["frequency_hz"]) for name in ("TM110", "TM210", "TM120")}
    frequencies = np.r_[bins[323:334], targets["TM210"], targets["TM120"]]
    positions = np.r_[np.arange(323, 334), 434, 435]
    if len(trace["frequencies_hz"]) != 436 or not np.array_equal(trace["frequencies_hz"][positions], frequencies):
        raise ValueError("stored comparator frequencies differ from Design")
    positive = [p for p in fullband["poles"] if p["frequency_hz"] > 0 and p["alpha_per_s"] > 0]
    threshold = 1e-3 * max(p["amplitude"] for p in positive)
    selected = sorted((p for p in positive if p["amplitude"] >= threshold), key=lambda p: p["frequency_hz"])
    if len(selected) != 28:
        raise ValueError("threshold-selected pole count differs from 28")
    poles = np.array([(p["frequency_hz"], p["alpha_per_s"]) for p in selected], dtype=np.float64)
    named = {name: nearest(poles, target) for name, target in targets.items()}
    expected_nearest = [named["TM210"]] * 5 + [named["TM120"]] * 6 + [named["TM210"], named["TM120"]]
    if [nearest(poles, f) for f in frequencies] != expected_nearest:
        raise ValueError("nearest poles at judged/control bins differ from Design")
    window = tuple(fullband["window_steps"])
    if window != (551820, 882752):
        raise ValueError("stored identification window differs from W")
    later = (window[0] + (window[1] - window[0] + 3) // 4, window[1])
    alpha = float(modes["TM110"]["alpha_per_s"])
    counts = np.unique(np.rint(np.linspace(1, 8, 141) / (alpha * dt)).astype(np.int64))
    expected_steps = np.rint(np.arange(1, 8.001, .25) / (alpha * dt)).astype(np.int64)
    return Configuration(dt, n, frequencies, ("judged",) * 11 + ("TM210", "TM120"), poles,
                         targets, window, later, counts, window[0], 3 * n // 4,
                         np.asarray(trace["steps"]), expected_steps, trace["gradient"][:, positions],
                         trace["reference_gradient"][positions], pole_metadata=selected)


def main():
    """Load only y and dy0, retaining channels V and I, then run the analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stored-dir", type=Path, default=Path("runs/cavity/board_2"))
    parser.add_argument("--analysis-dir", type=Path,
                        default=Path("runs/mesh-analysis/stored"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.stored_dir / "reference.npz") as archive:
        y = np.array(archive["y"][:, :2], dtype=np.float64, copy=True)
        dy = np.array(archive["dy0"][:, :2], dtype=np.float64, copy=True)
    with np.load(args.analysis_dir / "per_bin_trace.npz") as trace:
        config = production_configuration(
            json.loads((args.stored_dir / "plan.json").read_text()),
            json.loads((args.analysis_dir / "analysis.json").read_text()),
            json.loads((args.analysis_dir / "same_window_fullband.json").read_text()),
            np.loadtxt(args.stored_dir / "bins_hz.txt"), trace, len(y))
    print(f"Grid: {len(config.counts)} counts; {np.count_nonzero(config.counts >= config.lower_bound)} candidates", flush=True)
    result = analyse(y, dy, config, args.out)
    print(json.dumps(clean({"checks": result["checks"], "part_reading": result.get("part_reading")})), flush=True)


if __name__ == "__main__":
    main()
