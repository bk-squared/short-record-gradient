import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "n7_ring"))
from n7_analyse import clean, identify_fit, sensitivity_curve


H = 1e-5
RFX_COMMIT = os.environ.get("N7_RFX_COMMIT", "")
ROOT = Path("runs/ring")
RECORDS = {k: k + "-local" for k in ("nominal", "plus", "minus")}
COLUMNS = ["curve", "kind", "frequency", "nearest_mode", "count", "T", "epsilon_meas",
           "epsilon_pred", "epsilon_1", "est", "F", "compared", "pred_over_meas",
           "one_over_meas", "meas_over_est", "phase_rad"]


def detail(exc):
    """Retain exception type and message in the named check that encountered it."""
    return f"{type(exc).__name__}: {exc}"


def decode(value):
    """Read the complex representation written by N7's clean helper."""
    return np.complex128(complex(value["real"], value["imag"]))


def finite_json(value):
    """Apply N7's encoding and replace unformed numerical values with null."""
    value = clean(value)
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, result):
    """Write strict JSON with no numerical placeholder for an unformed value."""
    path.write_text(json.dumps(finite_json(result), indent=2, allow_nan=False) + "\n")


def load_records(paths):
    """Read real arrays as float64 on one finite, increasing, uniform native clock."""
    records = {}
    for name, path in paths.items():
        with np.load(path, allow_pickle=False) as z:
            if z["t"].dtype.kind not in "fiu" or z["ez"].dtype.kind not in "fiu":
                raise ValueError(f"{name}: real t and ez required")
            t, y = (np.asarray(z[key], dtype=np.float64) for key in ("t", "ez"))
        if t.ndim != 1 or y.shape != t.shape or len(t) < 3:
            raise ValueError(f"{name}: invalid record shape")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
            raise ValueError(f"{name}: nonfinite record")
        records[name] = (t, y)
    t = records["nominal"][0]
    dt = t[1] - t[0]
    if dt <= 0 or not np.all(np.diff(t) > 0) or not np.allclose(np.diff(t), dt, rtol=1e-8, atol=0):
        raise ValueError("nonuniform or nonincreasing clock")
    if any(not np.array_equal(t, record[0]) for record in records.values()):
        raise ValueError("records have different clocks")
    return t, {name: record[1] for name, record in records.items()}


def nearest_mode(curve):
    """Use the stored midpoint nearest_mode or the resonance's stored mode."""
    return int(curve["nearest_mode"] if "nearest_mode" in curve else curve["mode"])


def comparator(t, records, analysis):
    """Check every stored prefix and full complex gradient with the absolute C0 bar.

    A reference rejected by the imported helper is an unformed reference check,
    not an invented numerical comparator value. Other exceptions fail C0.
    """
    report = dict(passed=True, tolerance="1e-9 * abs(stored g_full)", curves=[])
    curves = analysis["curves"]
    if (len(curves) != 5 or sum(c["kind"] == "midpoint" for c in curves) != 2
            or sum(c["kind"] == "resonance" for c in curves) != 3):
        raise ValueError("C0 requires two stored midpoints and three resonances")
    for index, stored in enumerate(curves):
        check = dict(curve=index, frequency=stored["frequency"], passed=None)
        try:
            counts = np.asarray(stored["counts"], dtype=np.int64)
            if (counts.ndim != 1 or not len(counts) or np.any(counts < 1)
                    or np.any(counts >= len(t)) or not np.array_equal(counts, stored["counts"])):
                raise ValueError("invalid stored counts")
            expected = np.asarray([decode(g) for g in stored["g_T"]], dtype=np.complex128)
            full = decode(stored["g_full"])
            if expected.shape != counts.shape or not np.all(np.isfinite(expected)) or not np.isfinite(full):
                raise ValueError("invalid stored complex gradients")
            try:
                actual = sensitivity_curve(t, records["plus"], records["minus"], H,
                                           stored["frequency"], t[counts])
            except ValueError as exc:
                if str(exc) != "nonfinite or zero full-record sensitivity" or full != 0:
                    raise
                check.update(outcome="cannot judge (reference)", detail=detail(exc))
                report["curves"].append(check)
                continue
            errors = abs(actual["g_T"] - expected)
            full_error = abs(actual["g_full"] - full)
            tolerance = 1e-9 * abs(full)
            passed = bool(np.all(errors <= tolerance) and full_error <= tolerance)
            check.update(passed=passed, counts=counts, prefix_absolute_errors=errors,
                         full_absolute_error=full_error, absolute_tolerance=tolerance,
                         failed_counts=counts[errors > tolerance])
        except Exception as exc:
            check.update(passed=False, detail=detail(exc))
        if check["passed"] is False:
            report["passed"] = False
        report["curves"].append(check)
    return report


def identify_modes(rd, t, records, modes):
    """Run all six window-0 N7 fits under its 32 GiB bound; name each refusal.

    The stored stage-one estimate is printed before each call. Above 24 GiB the
    call is refused. N7's stored validity replaces the base design's C1 and I.
    """
    rd.IDENTIFY_MEMORY_BOUND_BYTES = 32 * 2**30
    fits, checks = [], []
    for k in range(3):
        pair, check = {}, dict(mode=k, outcome="valid", records={})
        for name in ("plus", "minus"):
            try:
                mode = modes[k]
                nominal = mode["windows"][0]
                plan = nominal["window"]
                estimate = float(plan["stage1_GiB"])
                print(f"mode {k} {name}: stored stage1_GiB={estimate:.9g}", flush=True)
                if not np.isfinite(estimate) or estimate > 24:
                    raise MemoryError("stored stage-one estimate exceeds 24 GiB or is nonfinite")
                fit = identify_fit(rd, t, records[name], plan, nominal["f"])
                s, c = np.complex128(fit["s"]), np.complex128(fit["c"])
                if not np.isfinite(s) or not np.isfinite(c) or s.real >= 0 or s.imag <= 0:
                    raise ValueError("nonfinite or nonpassive selected fit")
                pair[name] = dict(s=s, c=c, start=int(plan["start"]), window=plan)
                check["records"][name] = dict(outcome="valid", s=s, c=c, window=plan)
            except Exception as exc:
                check["outcome"] = f"cannot judge (fit {k})"
                check["records"][name] = dict(outcome=check["outcome"], detail=detail(exc))
        try:
            difference = float(modes[k]["window_relative_difference"]["alpha"])
            check.update(stored_status=modes[k]["identification_status"], alpha_relative_difference=difference)
            if modes[k]["identification_status"] != "valid" or not np.isfinite(difference) or difference > .0025:
                raise ValueError("N7 stored window validity fails alpha within 0.25 percent")
        except Exception as exc:
            check.update(outcome=f"cannot judge (fit {k})", stored_check_error=detail(exc))
        fits.append(pair)
        checks.append(check)
    return fits, checks


def mode_tail(t, count, frequency, fit):
    """Sum [count,N) in complex128, using each conjugate's own geometric ratio.

    c is referred to t[start]. expm1 evaluates the finite geometric sum with
    its removable limit at ratio one; no time-zero residue is constructed.
    """
    t = np.asarray(t, dtype=np.float64)
    dt = np.float64(t[1] - t[0])
    count = np.asarray(count, dtype=np.int64)
    if np.any(count < 0) or np.any(count >= len(t)):
        raise ValueError("tail count outside record")
    s, c = np.complex128(fit["s"]), np.complex128(fit["c"])
    result = np.zeros(count.shape, dtype=np.complex128)
    for pole, residue in ((s, c), (s.conjugate(), c.conjugate())):
        exponent = (pole - 2j * np.pi * frequency) * dt
        denominator = np.expm1(exponent)
        geometric = (len(t) - count).astype(np.complex128)
        if denominator != 0:
            geometric = np.expm1(exponent * (len(t) - count)) / denominator
        result += dt * residue * np.exp(pole * (t[count] - t[fit["start"]])
                                       - 2j * np.pi * frequency * t[count]) * geometric
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("nonfinite closed-form tail")
    return result


def gradient_tail(t, counts, frequency, fits, selected):
    """Difference the selected modes' plus and minus real-record DFT tails."""
    result = np.zeros(np.asarray(counts).shape, dtype=np.complex128)
    for k in selected:
        result += (mode_tail(t, counts, frequency, fits[k]["plus"])
                   - mode_tail(t, counts, frequency, fits[k]["minus"])) / (2 * H)
    return result


def phase_difference(predicted_error, measured_error):
    """Return principal radians in (-pi,pi], null for zero or unformed errors."""
    if (predicted_error is None or measured_error is None or predicted_error == 0
            or measured_error == 0 or not np.isfinite(predicted_error) or not np.isfinite(measured_error)):
        return None
    angle = float(np.angle(predicted_error) - np.angle(measured_error))
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    return float(np.pi if angle <= -np.pi else angle)


def reading(c0_passed, reference_valid, fit_failures, distinct_compared, maximum):
    """Apply Revision 1 item 8 in order, including the inclusive 10 percent bar."""
    if not c0_passed:
        return "C0 failure"
    if not reference_valid:
        return "cannot judge (reference)"
    if fit_failures:
        return f"cannot judge (fit {min(fit_failures)})"
    if distinct_compared < 20:
        return "cannot judge (samples)"
    return "E1" if maximum <= .10 else "E2"


def evaluate_curve(index, stored, t, records, modes, fits, fit_checks):
    """Form every available measurement and prediction, preserving failed checks."""
    curve = dict(curve=index, kind=stored["kind"], frequency=stored["frequency"], nearest_mode=None,
                 F=None, g_full=None, checks=[], samples=[], compared_counts=[],
                 max_abs_ratio_minus_1=None, largest_mismatch=None)
    failures = {check["mode"] for check in fit_checks if check["outcome"] != "valid"}
    reference_valid = False
    try:
        k, frequency = nearest_mode(stored), float(stored["frequency"])
        curve["nearest_mode"] = k
        alpha = float(modes[k]["windows"][0]["alpha"])
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("nonpositive or nonfinite stored alpha")
        stops = np.linspace(1, 8, 141, dtype=np.float64) / alpha
        counts = np.searchsorted(t, stops, side="left")
        if np.any(counts < 1) or np.any(counts >= len(t)):
            raise ValueError("a truncation time falls outside the reference")
        for count in counts:
            time = float(t[count])
            curve["samples"].append(dict(curve=index, kind=curve["kind"], frequency=frequency,
                nearest_mode=k, count=int(count), T=time, epsilon_meas=None, epsilon_pred=None,
                epsilon_1=None, est=float((1 + alpha * time) * np.exp(-alpha * time)), F=None,
                compared=False, pred_over_meas=None, one_over_meas=None, meas_over_est=None, phase_rad=None))
        floor_count = int(np.floor(.75 * len(t)))
        measured = sensitivity_curve(t, records["plus"], records["minus"], H, frequency,
                                     np.concatenate((stops, [t[floor_count]])))
        full = measured["g_full"]
        counts, times = measured["counts"][:-1], measured["T"][:-1]
        measured_error = measured["g_T"][:-1] - full
        epsilon = measured["epsilon_g"][:-1]
        floor = float(measured["epsilon_g"][-1])
        curve.update(g_full=full, g_T=measured["g_T"][:-1], g_75=measured["g_T"][-1],
                     F=floor, floor_count=floor_count, alpha=alpha)
        reference_valid = np.isfinite(full) and abs(full) > 0 and np.isfinite(floor)
        curve["checks"].append(dict(name="reference", passed=bool(reference_valid)))
    except Exception as exc:
        curve["checks"].append(dict(name="reference", passed=False, detail=detail(exc)))
        curve["raw_reading"] = reading(True, False, failures, 0, None)
        return curve
    mode_tails = {}
    for mode in range(3):
        if all(name in fits[mode] for name in ("plus", "minus")):
            try:
                mode_tails[mode] = gradient_tail(t, counts, frequency, fits, [mode])
            except Exception as exc:
                failures.add(mode)
                curve["checks"].append(dict(name=f"fit {mode}", passed=False, detail=detail(exc)))
    g_pred = full - sum(mode_tails.values()) if len(mode_tails) == 3 else None
    g_one = full - mode_tails[k] if k in mode_tails else None
    curve.update(g_pred=g_pred, g_1=g_one, mode_gradient_tails=mode_tails)
    predicted_error = None if g_pred is None else g_pred - full
    one_error = None if g_one is None else g_one - full
    compared_indices = []
    for j, (count, time) in enumerate(zip(counts, times)):
        pred = None if predicted_error is None else float(abs(predicted_error[j]) / abs(full))
        one = None if one_error is None else float(abs(one_error[j]) / abs(full))
        est = float((1 + alpha * time) * np.exp(-alpha * time))
        compared = bool(pred is not None and np.isfinite(epsilon[j]) and np.isfinite(pred)
                        and epsilon[j] >= 50 * floor and epsilon[j] > 0)
        row = dict(curve=index, kind=curve["kind"], frequency=frequency, nearest_mode=k,
                   count=int(count), T=float(time), epsilon_meas=float(epsilon[j]), epsilon_pred=pred,
                   epsilon_1=one, est=est, F=floor, compared=compared, pred_over_meas=None,
                   one_over_meas=None, meas_over_est=None, phase_rad=None)
        if compared:
            row.update(pred_over_meas=pred / epsilon[j],
                       one_over_meas=None if one is None else one / epsilon[j],
                       meas_over_est=None if est == 0 else epsilon[j] / est,
                       phase_rad=phase_difference(predicted_error[j], measured_error[j]))
            compared_indices.append(j)
        curve["samples"][j] = row
    distinct = sorted({int(counts[j]) for j in compared_indices})
    curve["compared_counts"] = distinct
    if compared_indices:
        worst = max(compared_indices, key=lambda j: (abs(curve["samples"][j]["pred_over_meas"] - 1),
                                                     -int(counts[j])))
        curve["largest_mismatch"] = curve["samples"][worst].copy()
        curve["max_abs_ratio_minus_1"] = abs(curve["samples"][worst]["pred_over_meas"] - 1)
    curve["checks"].append(dict(name="samples", passed=len(distinct) >= 20, distinct_counts=len(distinct)))
    curve["raw_reading"] = reading(True, reference_valid, failures, len(distinct),
                                    curve["max_abs_ratio_minus_1"])
    return curve


def apply_controls(curves):
    """Override both midpoint readings unless all three resonance controls are E1."""
    controls = [c for c in curves if c["kind"] == "resonance"]
    valid = len(controls) == 3 and all(c["raw_reading"] == "E1" for c in controls)
    for curve in curves:
        curve["reading"] = ("cannot judge (control)" if curve["kind"] == "midpoint" and not valid
                            else curve["raw_reading"])
    judged = [c for c in curves if c["kind"] == "midpoint"]
    if all(c["reading"] == "E1" for c in judged) and len(judged) == 2:
        part = "the multi-pole sum predicts the error at both midpoints"
    elif len(judged) == 2 and all(c["reading"] in ("E1", "E2") for c in judged):
        part = "does not"
    else:
        part = "cannot judge"
    return dict(passed=valid, controls=[c["curve"] for c in controls], part_reading=part,
                curves_named=[dict(curve=c["curve"], frequency=c["frequency"], reading=c["reading"])
                              for c in judged if c["reading"] != "E1"])


def write_figure(path, curves):
    """Draw both midpoints beside their stored nearest-mode controls, captioning gaps."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 8))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    caption = []
    midpoints = [c for c in curves if c["kind"] == "midpoint"]
    for row, midpoint in enumerate(midpoints):
        control = next(c for c in curves if c["kind"] == "resonance"
                       and c["nearest_mode"] == midpoint["nearest_mode"])
        for ax, curve in zip(axes[row], (midpoint, control)):
            samples = curve["samples"]
            for key in ("epsilon_meas", "epsilon_pred", "epsilon_1", "est"):
                formed = [s for s in samples if s[key] is not None and np.isfinite(s[key])]
                if formed:
                    ax.semilogy([s["T"] for s in formed], [s[key] for s in formed], label=key)
                else:
                    caption.append(f"curve {curve['curve']}: missing {key}")
            worst = curve["largest_mismatch"]
            if worst is not None:
                ax.scatter([worst["T"]], [worst["epsilon_pred"]], c="black", zorder=5,
                           label=f"largest mismatch, count {worst['count']}")
            else:
                caption.append(f"curve {curve['curve']}: no compared count, no marker")
            ax.set_title(f"{curve['kind']} f={curve['frequency']:.9g}: {curve['reading']}", fontsize=9)
            ax.set_xlabel("T (Meep units)")
            ax.set_ylabel("normalised error")
            if ax.lines:
                ax.legend(fontsize=7)
    import textwrap
    text = "\n".join(textwrap.wrap("; ".join(caption) or "Markers show the earliest largest compared magnitude mismatch.", 150))
    figure.text(.02, .01, text, fontsize=7, va="bottom")
    figure.tight_layout(rect=(0, min(.30, .05 + .015 * len(text.splitlines())), 1, 1))
    figure.savefig(path, dpi=150)
    return caption


def run(paths, analysis_path, out, rd=None):
    """Run C0 before importing rfx; retain all formed diagnostics after later failures."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("a4_result.json", "a4_curves.csv", "a4_figure.png")):
        raise FileExistsError("use a fresh --out to preserve failure-only output semantics")
    try:
        analysis = json.loads(Path(analysis_path).read_text())
        t, records = load_records(paths)
        c0 = comparator(t, records, analysis)
    except Exception as exc:
        c0 = dict(passed=False, detail=detail(exc))
    if not c0["passed"]:
        result = dict(checks=dict(C0=c0))
        write_json(out / "a4_result.json", result)
        return result
    try:
        if rd is None:
            import rfx.ringdown as rd
        fits, fit_checks = identify_modes(rd, t, records, analysis["modes"])
    except Exception as exc:
        fits = [{} for _ in range(3)]
        fit_checks = [dict(mode=k, outcome=f"cannot judge (fit {k})", detail=detail(exc)) for k in range(3)]
    curves = [evaluate_curve(i, c, t, records, analysis.get("modes", []), fits, fit_checks)
              for i, c in enumerate(analysis["curves"])]
    control = apply_controls(curves)
    result = dict(checks=dict(C0=c0, C1=fit_checks, control=control), curves=curves, poles=fits, I=None,
                  indicator_rule="Revision 1 item 4: N7 stored window-0/window-1 alpha check, not base C1 I",
                  part_reading=control["part_reading"], rfx_commit=RFX_COMMIT,
                  source_commit=os.environ.get("A4_SOURCE_COMMIT"),
                  analysis_numpy_version=np.__version__, h=H, memory_bound_bytes=32 * 2**30,
                  inputs={name: str(path) for name, path in paths.items()}, analysis_path=str(analysis_path))
    result["input_sha256"] = {}
    for name, path in dict(paths, analysis=analysis_path).items():
        try:
            result["input_sha256"][name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except Exception as exc:
            result["input_sha256"][name] = dict(detail=detail(exc))
    with (out / "a4_curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for curve in curves:
            writer.writerows(finite_json(curve["samples"]))
    try:
        result["figure_caption"] = write_figure(out / "a4_figure.png", curves)
        result["figure"] = "a4_figure.png"
    except Exception as exc:
        result["figure"] = None
        result["checks"]["figure"] = dict(outcome="cannot judge (figure)", detail=detail(exc))
    write_json(out / "a4_result.json", result)
    return result


def main():
    """Accept the four stored input paths and an exclusive output destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name, folder in RECORDS.items():
        parser.add_argument("--" + name, type=Path, default=ROOT / folder / "record.npz")
    parser.add_argument("--analysis", type=Path,
                        default=ROOT / "analysis-local" / "analysis.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run({name: getattr(args, name) for name in RECORDS}, args.analysis, args.out)
    print(result.get("part_reading", "C0 failure"), flush=True)
    return 0 if result["checks"]["C0"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
