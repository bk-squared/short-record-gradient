'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


STRUCTURES = ("rfx_board1", "rfx_board2", "openems_cavity",
              "meep_q1000", "meep_q3000", "meep_q300")
TITLES = ("rfx cavity\n$Q_L$ 2607", "rfx cavity\n$Q_L$ 5025",
          "openEMS\ncavity $Q_L$ 582", "Meep $Q_d$ 1000",
          "Meep $Q_d$ 3000", "Meep $Q_d$ 300\n(P-b)")
RUNGS = [1, 1.5, 2, 3, 4, 5, 6]
ROW_KEYS = ("requested_alpha_ref_T", "alpha_ref_T", "alpha_relative_error",
            "ratio_ref", "ratio_record", "pc_measured_log_change",
            "pc_first_order", "pc_exact_log_change", "status", "eligible",
            "numeric_pass")
FIELDS = ("structure", "population", "row_type", *ROW_KEYS[:8],
          "epsilon_g_over_floor", "status", "exclusions", "eligible",
          "numeric_pass", "passed", "largest_abs_difference", "tolerance")


def population(name):
    """Assign the specified structure population."""
    return "P-b" if name == "meep_q300" else "P-a"


def comparator_tolerance(name):
    """Return clarification 8's absolute tolerance for this structure."""
    return .001 if name in ("rfx_board1", "rfx_board2") else .02


def load_inputs(root):
    'Numerical simulation or post-processing.'
    alpha = json.loads((root / "alpha_rows.json").read_text())["structures"]
    comparator = json.loads((root / "comparator.json").read_text())["structures"]
    if set(alpha) != set(STRUCTURES) or set(comparator) != set(STRUCTURES):
        raise ValueError("expected the six declared structures")
    required = set(ROW_KEYS) | {"epsilon_g", "floor", "exclusions", "manuscript_rungs"}
    for name in STRUCTURES:
        rows = alpha[name]["rows"]
        if [r["requested_alpha_ref_T"] for r in rows] != RUNGS:
            raise ValueError(f"seven requested rungs required for {name}")
        if any(not required <= row.keys() for row in rows):
            raise ValueError(f"missing row keys for {name}")
        comp = comparator[name]
        if not isinstance(comp["passed"], bool) or not comp["rows"]:
            raise ValueError(f"missing comparator outcome for {name}")
        for row in comp["rows"]:
            if not math.isfinite(row["difference"]):
                raise ValueError(f"nonfinite comparator difference for {name}")
    return alpha, comparator


def build_table(alpha, comparator):
    """Use the same row dictionaries for CSV serialization and plotting."""
    table = []
    for name in STRUCTURES:
        for row in alpha[name]["rows"]:
            floor = row["floor"]
            table.append(dict(structure=name, population=population(name),
                              row_type="sample", **{k: row[k] for k in ROW_KEYS},
                              epsilon_g_over_floor=(row["epsilon_g"] / floor
                                                    if floor else None),
                              exclusions=";".join(row["exclusions"])))
        comp = comparator[name]
        table.append(dict(structure=name, population=population(name),
                          row_type="comparator", passed=comp["passed"],
                          largest_abs_difference=max(abs(r["difference"])
                                                     for r in comp["rows"]),
                          tolerance=comparator_tolerance(name)))
    return table


def marked_row(rows):
    'Numerical simulation or post-processing.'
    candidates = [r for r in rows if r["eligible"] or r["population"] == "P-b"]
    return max(candidates, key=lambda r: abs(r["ratio_record"] - 1)) if candidates else None


def finite(value):
    """Allow an unavailable saved result without inventing a plotted value."""
    return value is not None and math.isfinite(value)


def build_figure(table):
    """Draw every saved sample, using table columns for values and markers."""
    samples = [r for r in table if r["row_type"] == "sample"]
    pa_values = [r[k] for r in samples if r["population"] == "P-a"
                 for k in ("ratio_ref", "ratio_record") if finite(r[k])]
    lo, hi = min(.96, *pa_values), max(1.04, *pa_values)
    margin = .12 * (hi - lo)
    style = {"font.family": "serif", "font.size": 8, "axes.titlesize": 8,
             "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
             "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 3, figsize=(3.5, 4.8))
        fig.subplots_adjust(left=.15, right=.98, bottom=.23, top=.90,
                            wspace=.38, hspace=.95)
        for index, (name, title, ax) in enumerate(zip(STRUCTURES, TITLES, axes.flat)):
            rows = [r for r in samples if r["structure"] == name]
            ax.axhspan(.96, 1.04, color=".92", zorder=0)
            ax.axhline(1, color="black", ls="--", lw=.6)
            for row in rows:
                color = "C0" if row["eligible"] else ".65"
                for key, filled, size in (("ratio_ref", False, 4.2),
                                          ("ratio_record", True, 2.2)):
                    if finite(row[key]):
                        ax.plot(row["requested_alpha_ref_T"], row[key], "o",
                                ms=size, mew=.6, mec=color,
                                mfc=color if filled else "none",
                                gid=f"{name}:{key}:{row['requested_alpha_ref_T']}")
            ax.set_title(title, pad=6)
            ax.set_xlim(.7, 6.3)
            ax.set_xticks([1, 2, 4, 6])
            ax.set_xlabel(r"Requested $\alpha T$")
            if index % 3 == 0:
                ax.set_ylabel(r"$\epsilon_g/\hat\epsilon$")
            if population(name) == "P-a":
                ax.set_ylim(lo - margin, hi + margin + .055)
                if index % 3:
                    ax.tick_params(labelleft=False)
            else:
                ax.set_ylim(.945, 1.30)
            errors = [abs(r["alpha_relative_error"]) for r in rows
                      if finite(r["alpha_relative_error"])]
            error_text = f"{max(errors):.1e}" if errors else "unavailable"
            ax.text(.05, .96, r"max $|\frac{\alpha_T}{\alpha_{ref}}-1|$" + "\n" + error_text,
                    transform=ax.transAxes, va="top", fontsize=8)
            chosen = marked_row(rows)
            if chosen is not None and finite(chosen["ratio_record"]):
                point = (chosen["requested_alpha_ref_T"], chosen["ratio_record"])
                ax.plot(*point, "o", ms=7, mfc="none", mec="C3", mew=.7,
                        gid=f"largest:{name}")
                ax.annotate(f"{point[1]:.5f}", point, xytext=(.03, .15),
                            textcoords="axes fraction", fontsize=8,
                            arrowprops={"arrowstyle": "->", "lw": .6, "color": "C3"})
        handles = [Line2D([], [], marker="o", color="C0", mfc=face,
                          ls="none", ms=size, label=label)
                   for face, size, label in (("none", 4.2, r"With $\alpha_{ref}$"),
                                              ("C0", 2.2, r"With $\alpha_T$"))]
        handles += [Line2D([], [], color="black", ls="--", lw=.6, label="Prediction"),
                    Line2D([], [], marker="o", color=".65", ls="none", ms=3,
                           label="Not eligible")]
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8,
                   frameon=False, columnspacing=1, handlelength=1.2)
    return fig


def main(argv=None):
    'Numerical simulation or post-processing.'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    alpha, comparator = load_inputs(args.root / "outputs")
    table = build_table(alpha, comparator)
    path = args.root / "n12_table.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(table)
    print(path)
    figure = build_figure(table)
    try:
        for suffix in ("png", "pdf"):
            path = args.root / f"fig_n12.{suffix}"
            figure.savefig(path, dpi=300)
            print(path)
        for name in STRUCTURES:
            rows = [r for r in table if r["structure"] == name and r["row_type"] == "sample"]
            chosen = marked_row(rows)
            print(f"{name}: structures.{name}.rows; seven rungs and all required keys")
            print(f"MARKER {name}: requested_alpha_ref_T={chosen['requested_alpha_ref_T']}, "
                  f"ratio_record={chosen['ratio_record']:.17g}")
        for row in table:
            if row["row_type"] == "comparator":
                print("COMPARATOR " + json.dumps(row, sort_keys=True))
    finally:
        plt.close(figure)


if __name__ == "__main__":
    main()
