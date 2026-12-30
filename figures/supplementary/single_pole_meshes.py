"""Plot the single-pole optimum on three meshes from reduced numerical data."""
from types import SimpleNamespace
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


TIMES = ("1tau", "1.5tau", "2tau", "3tau", "4.6tau", "6.6tau", "6.64tau", "full")
TICKS = ("1", "1.5", "2", "3", "4.6", "6.6", "6.64", "full")
MESHES = ("0p5", "0p25", "0p167")
LABELS = {"0p5": "0.5 mm", "0p25": "0.25 mm", "0p167": "1/6 mm"}
COLORS = dict(zip(MESHES, ("#0072B2", "#D55E00", "#009E73")))
CODES = {"pass": "P", "fail": "F", "split": "S", "not resolved": "N"}
STYLE = {"font.family": "serif", "font.size": 8, "axes.titlesize": 8,
         "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42}


def selected_results(base, refit=None):
    """Replace only rows whose matching refit explicitly used refinement."""
    replacements = {r["T"]: r for r in (refit or {}).get("results", [])
                    if r["refinement_used"]}
    return [replacements.get(r["T"], r) for r in base["results"]]


def largest_displacement(mesh_results):
    """Return mesh, row, fit size and signed value over both fits and all T."""
    candidates = [(mesh, row, size, row[f"d_{size}"])
                  for mesh, rows in mesh_results.items() for row in rows
                  for size in (3, 5) if row[f"d_{size}"] is not None]
    return max(candidates, key=lambda item: abs(item[3]))


def quadratic(fit, x):
    """Evaluate stored coefficients using their stored shifted origin."""
    return np.polyval(fit["coefficients"], np.asarray(x) - fit["origin"])


def normalized_values(fit, values):
    """Divide stored ordinates by the three-point parabola's vertex value."""
    vertex_value = float(quadratic(fit, fit["vertex"]))
    if not np.isfinite(vertex_value) or vertex_value == 0:
        raise ValueError("Cannot normalize by a nonfinite or zero vertex value")
    return np.asarray(values) / vertex_value


def arm_end_values(rows, fit):
    """Select the unique identified end row and normalize its stored objective."""
    ends = [row for row in rows if row["label"].endswith("_end")]
    if len(ends) != 1 or ends[0]["status"] != "identified":
        raise ValueError("Expected one identified optimizer end")
    row = ends[0]
    x, value = float(row["x"]), float(row["J_full"])
    if not (np.isfinite(x) and np.isfinite(value)):
        raise ValueError("Optimizer end x and J_full must be finite")
    return x, float(normalized_values(fit, value))


def read_csv(path):
    """Read a declared input table without changing its values."""
    with path.open() as stream:
        return list(csv.DictReader(stream))


def load_inputs(args):
    """Validate each declared file's keys and print its file:key witnesses."""
    bundles = {}
    for index, mesh in enumerate(MESHES):
        fit_path, readout_path, diagnosis_path = (
            args.fit[index], args.readout[index], args.diagnosis[index])
        base = json.loads(fit_path.read_text())
        required = {"T", "fits", "full_fits", "d_3", "d_5", "u_d", "outcome", "refinement_used"}
        if not {"half_width_hz", "map", "results"} <= base.keys():
            raise ValueError(f"FACT 1 false: {fit_path}: keys")
        if not {"slope", "intercept"} <= base["map"].keys():
            raise ValueError(f"FACT 1 false: {fit_path}: map")
        if tuple(r["T"] for r in base["results"]) != TIMES:
            raise ValueError(f"FACT 1 false: {fit_path}: results.T")
        for row in base["results"]:
            if not required <= row.keys() or row["outcome"] not in CODES:
                raise ValueError(f"FACT 1 false: {fit_path}: results")
        readout = read_csv(readout_path)
        columns = {"label", "x", "status"} | {f"{key}_{t}" for t in TIMES for key in ("J", "step")}
        if not readout or not columns <= readout[0].keys():
            raise ValueError(f"FACT 1 false: {readout_path}: columns")
        diagnosis = read_csv(diagnosis_path)
        columns = {"T", "a_3", "a_5", "delta", "a_3_status", "a_5_status", "delta_status"}
        if not diagnosis or not columns <= diagnosis[0].keys():
            raise ValueError(f"FACT 1 false: {diagnosis_path}: columns")
        refit = None
        refinements = []
        if args.refit[index] != "-":
            refit = json.loads(Path(args.refit[index]).read_text())
        if args.refinement_readout[index] != "-":
            refinements = read_csv(Path(args.refinement_readout[index]))
        bundles[mesh] = {"base": base, "rows": selected_results(base, refit),
                         "readout": readout, "refinement": refinements, "diagnosis": diagnosis}
    return bundles


def reply_tick_label(label):
    """Express a stored duration label as alpha times simulation time."""
    return "16" if label == "full" else label.removesuffix("tau")


def mesh_label(mesh, reply=False):
    """Use the paper's decimal finest-mesh label in reply figures."""
    return "0.167 mm" if reply and mesh == "0p167" else LABELS[mesh]


def time_axis(ax):
    """Use labelled discrete record durations, ending with the full record."""
    ax.set_xticks(range(len(TIMES)), TICKS)
    ax.set_xlim(-.3, 7.3)
    ax.set_xlabel(r"Record duration $T/\tau$ (discrete ticks)")
    ax.grid(alpha=.15, lw=.5)


def draw_displacement(bundles, ax=None, reply=False, compact=False):
    """Draw saved displacements, stored outcomes and the declared expectation."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3))
        fig.subplots_adjust(left=.11, right=.98, top=.86, bottom=.42)
    else:
        fig = ax.figure
    ax.axhspan(-.01, .01, color=".9", label=r"$\pm0.01$ half-width")
    ax.axhline(0, color=".35", lw=.7)
    for mi, (mesh, bundle) in enumerate(bundles.items()):
        color = COLORS[mesh]
        rows = bundle["rows"]
        for size, style in ((3, "-"), (5, "--")):
            values = [np.nan if r[f"d_{size}"] is None else r[f"d_{size}"] for r in rows]
            ax.plot(range(8), values, style, color=color, lw=.9)
            for i, row in enumerate(rows):
                refined = row["refinement_used"]
                if refined and not reply:
                    ax.plot(i, bundle["base"]["results"][i][f"d_{size}"], "o",
                            color=color, alpha=.25, ms=4, mfc=color if size == 3 else "none")
                ax.plot(i, values[i], "s" if refined else "o", color=color,
                        mfc=color if size == 3 else "none", ms=4, mew=.8)
        if not reply:
            y = -.45 - .14 * mi
            ax.text(-.025, y, LABELS[mesh], transform=ax.transAxes, ha="right", color=color)
            for i, row in enumerate(rows):
                ax.text(i, y, CODES[row["outcome"]], transform=ax.get_xaxis_transform(),
                        ha="center", color=color)
    mesh, row, size, value = largest_displacement({m: b["rows"] for m, b in bundles.items()})
    i = TIMES.index(row["T"])
    ax.plot(i, value, "o", mfc="none", mec="black", ms=10, mew=.8)
    annotation = ("largest: " + f"{value:.3f}".replace("-", "−")
                  if reply else f"{value:.6g}; {LABELS[mesh]}, {row['T']}, {size}-point")
    ax.annotate(annotation,
                (i, value), xytext=(.35, .06), textcoords="axes fraction",
                arrowprops={"arrowstyle": "->", "lw": .6}, fontsize=6 if compact else 8)
    if reply:
        ax.set_xticks(range(len(TIMES)), [reply_tick_label(t) for t in TIMES])
        ax.set_xlim(-.3, 7.3)
        ax.set_xlabel(r"Simulation time $\alpha T$ (values evaluated)")
        ax.set_ylabel("Shift (half-widths)")
        ax.set_title("(d)", loc="left")
        ax.grid(alpha=.15, lw=.5)
    else:
        time_axis(ax)
        ax.set_ylabel(r"$d_T$ (half-widths)")
    handles = [Line2D([], [], color=COLORS[m], label=mesh_label(m, reply)) for m in MESHES]
    handles += [Line2D([], [], color=".2", ls=ls, marker="o", mfc=fill, label=({"3-point": "maximum of a fit through three designs", "5-point": "maximum of a fit through five designs"}[label] if reply else label))
                for ls, fill, label in (("-", ".2", "3-point"), ("--", "none", "5-point"))]
    if reply:
        handles.append(Line2D([], [], color=COLORS["0p167"], marker="s", ls="none",
                              label="0.167 mm, fit with two more designs"))
    handles.append(Line2D([], [], color=".7", lw=5, label="±0.01 half-width" if reply else r"$\pm0.01$ half-width"))
    fig.legend(handles=handles, loc="lower center", ncol=2 if compact else (3 if reply else 6), frameon=False,
               bbox_to_anchor=(.34, .0) if compact else None,
               fontsize=7 if compact else 8, handlelength=1.3, columnspacing=.9)
    caption = ("Stored three-point (solid, filled) and five-point (dashed, hollow) displacements are shown at discrete duration ticks against zero and the ±0.01 half-width band; squares denote refits with base values faint, and outcome codes are P=pass, F=fail, S=split, N=not resolved. "
               f"The circled largest absolute displacement is d={value:.9g} half-widths at {LABELS[mesh]}, {row['T']}, {size}-point fit.")
    return fig, caption


def draw_objectives(bundles, axes=None, reply=False):
    """Draw each readout and stored local parabola with its own normalization."""
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)
        fig.subplots_adjust(left=.09, right=.99, top=.85, bottom=.29, wspace=.18)
    else:
        fig = axes[0].figure
    colors = plt.get_cmap("viridis")(np.linspace(.05, .9, 7))
    for ax, (mesh, bundle) in zip(axes, bundles.items()):
        _, worst, _, _ = largest_displacement({mesh: bundle["rows"]})
        ordered = [r for r in bundle["rows"] if r["T"] != worst["T"]] + [worst]
        for row in ordered:
            t = row["T"]
            fit = row["fits"]["3"]
            if not fit["valid"]:
                raise ValueError(f"No valid three-point normalization: {mesh}/{t}")
            color = "black" if t == "full" else colors[TIMES.index(t)]
            width = 1.5 if t == "full" else .7
            data = [r for r in bundle["readout"] if r.get(f"J_{t}", "") and r.get("x", "")]
            if row["refinement_used"]:
                data += [r for r in bundle["refinement"] if r["label"].startswith(f"s2_ref_{t}_")
                         and r.get(f"J_{t}", "") and r.get("x", "")]
                seen = {r["label"] for r in data}
                data += [r | {f"J_{t}": r["J"]} for r in fit["support"] if r["label"] not in seen]
            data = sorted(data, key=lambda r: float(r["x"]))
            x = [float(r["x"]) for r in data]
            y = normalized_values(fit, [float(r[f"J_{t}"]) for r in data])
            ax.plot(x, y, "o", color=color, ms=2.5, mfc="none", mew=.5)
            support = [r["x"] for r in fit["support"]]
            grid = np.linspace(min(support), max(support), 100)
            ax.plot(grid, normalized_values(fit, quadratic(fit, grid)), color=color, lw=width)
            ax.plot(fit["vertex"], 1, "|", color=color, ms=7, mew=width)
        ax.set_title(f"({chr(97 + MESHES.index(mesh))}) {mesh_label(mesh, True)}" if reply
                     else f"{LABELS[mesh]}; largest |d|: {worst['T']}")
        ax.set_xlabel(r"$x$ (half-widths)")
        ax.grid(alpha=.15, lw=.5)
    axes[0].set_ylabel("Objective / fitted maximum" if reply else r"$J_T/J_T(x_T^*)$")
    handles = [Line2D([], [], color="black" if t == "full" else colors[i],
                      lw=1.5 if t == "full" else .8, label=rf"$\alpha T = {reply_tick_label(t)}$"
                      if reply else t.replace("tau", r"$\tau$"))
               for i, t in enumerate(TIMES)]
    legend_position = {"loc": "center", "bbox_to_anchor": (.53, .535)} if reply else {"loc": "lower center"}
    fig.legend(handles=handles, ncol=4 if reply else 8, frameon=False,
               handlelength=1.1, columnspacing=.8, **legend_position)
    mesh, row, size, value = largest_displacement({m: b["rows"] for m, b in bundles.items()})
    caption = ("Stored objective samples, support-limited three-point parabolas and vertex ticks are normalized by each parabola's vertex value, with the full record in thick black and each mesh's largest-displacement duration drawn last. "
               f"The largest absolute displacement identifying these durations is d={value:.9g} half-widths at {LABELS[mesh]}, {row['T']}, {size}-point fit.")
    return fig, caption


def draw_optimizer_ends(bundle, arm_paths, ax):
    """Draw stored optimizer ends against the stored untruncated parabola."""
    row = next(row for row in bundle["rows"] if row["T"] == "full")
    fit = row["fits"]["3"]
    if not fit["valid"]:
        raise ValueError("Expected a valid three-design normalization")
    vertex = fit["vertex"]
    grid = np.linspace(-.06, .06, 200)
    support = [point["x"] for point in fit["support"]]
    if min(support) > min(grid) or max(support) < max(grid):
        raise ValueError("Optimizer panel exceeds parabola support")
    curve = normalized_values(fit, quadratic(fit, grid))
    ax.axvspan(vertex - .03, vertex + .03, color=".92",
               label="±0.03 half-width")
    ax.plot(grid, curve, color="black", lw=1.5, label=r"fit through three designs, $\alpha T = 16$")
    ax.plot(vertex, 1, "|", color="black", ms=7, mew=1.5)
    ax.axvline(row["fits"]["5"]["vertex"], color=".5", lw=.7, ls="--",
               label="maximum, fit through five designs")
    ax.axvline(0, color=".4", lw=.5, label="target")
    ends = [arm_end_values(read_csv(path), fit) for path in arm_paths]
    for (x, y), color, marker, duration in zip(
            ends, ("#CC79A7", "#E69F00"), ("D", "^"), ("= 2", r"\geq 6.64")):
        ax.plot(x, y, marker, color=color, mec="black", mew=.6, ms=5,
                label=rf"final design, $\alpha T {duration}$")
    farther = max(range(len(ends)), key=lambda i: abs(ends[i][0] - vertex))
    x, y = ends[farther]
    distance = x - vertex
    values = [*curve, 1, *(end[1] for end in ends)]
    margin = .18 * (max(values) - min(values))
    ax.set_ylim(min(values) - margin, max(values) + margin)
    ax.set_xlim(-.06, .06)
    ax.set_xticks([-.06, 0, .06])
    ax.get_xticklabels()[-1].set_ha("right")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.tick_params(labelsize=6)
    ax.set_title("(e) 0.25 mm, optimizations", fontsize=7)
    ax.set_xlabel(r"$x$ (half-widths)")
    ax.set_ylabel("Objective / fitted maximum", labelpad=1)
    ax.grid(alpha=.15, lw=.5)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.38),
              frameon=False, fontsize=6, handlelength=1.2, labelspacing=.3)
    for path, end in zip(arm_paths, ends):
        print(f"ARM {path}: x={end[0]:.17g} normalized_J={end[1]:.17g}")
    print(f"FIT optimizer panel: {fit}; five_vertex={row['fits']['5']['vertex']}")
    return (" The 0.25 mm optimizer ends are shown against the untruncated "
            "three-design parabola, its vertex and ±0.03 half-width band, the "
            "five-design vertex and target; the farther end design "
            f"(αT {('= 2', '≥ 6.64')[farther]}) is {distance:+.3f} half-widths from x*.")


def draw_reply(bundles, arm_paths=None):
    """Combine normalized objectives and displacements in the reply layout."""
    fig = plt.figure(figsize=(7, 5))
    grid = fig.add_gridspec(2, 3, left=.10, right=.97 if arm_paths else .99, top=.94, bottom=.30 if arm_paths else .22,
                           hspace=.92, wspace=.22)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for ax in axes[1:]:
        ax.sharey(axes[0])
        ax.tick_params(labelleft=False)
    draw_objectives(bundles, axes=axes, reply=True)
    if arm_paths:
        fig.legends[-1].set_bbox_to_anchor((.53, .59))
    if arm_paths:
        bottom = grid[1, :].subgridspec(1, 3, wspace=.85)
        draw_displacement(bundles, ax=fig.add_subplot(bottom[0, :2]),
                          reply=True, compact=True)
        extra_caption = draw_optimizer_ends(
            bundles["0p25"], arm_paths, fig.add_subplot(bottom[0, 2]))
    else:
        draw_displacement(bundles, ax=fig.add_subplot(grid[1, :]), reply=True)
        extra_caption = ""
    mesh, row, size, value = largest_displacement({m: b["rows"] for m, b in bundles.items()})
    designs = "three designs" if size == 3 else "five designs"
    caption = ("Stored normalized objective samples, support-limited three-design parabolas and vertex ticks are shown above displacements against αT with zero and the ±0.01 half-width band; squares show the 0.167 mm fits with two more designs. "
               f"The circled largest absolute displacement is d={value:.4f} half-widths at {mesh_label(mesh, True)}, αT = {reply_tick_label(row['T'])}, {designs}.")
    return fig, caption + extra_caption


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "out")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2] / "data" / "supplementary" / 'single_pole_meshes'

    paths = SimpleNamespace(**{name: [root / m / (name + suffix) for m in MESHES]
                               for name, suffix in (("fit", ".json"), ("readout", ".csv"), ("diagnosis", ".csv"))},
                            refit=["-", "-", root / "0p167/refit.json"],
                            refinement_readout=["-", "-", root / "0p167/refinement.csv"])
    with plt.rc_context(STYLE):
        fig, _ = draw_reply(load_inputs(paths), [root / "A.csv", root / "B.csv"])

    for suffix in ("png", "pdf"):
        fig.savefig(args.out / f"single_pole_meshes.{suffix}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
