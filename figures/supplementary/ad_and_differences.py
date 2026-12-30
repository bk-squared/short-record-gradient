"""Compare forward-mode AD with Richardson differences from reduced numerical data."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLUMNS = (
    "alpha_T", "epsilon_g_AD", "epsilon_g_FD", "epsilon_g_FD_k1",
    "epsilon_g_FD_k2", "complex_bar_difference", "complex_bar_limit",
    "delta", "k1", "k2",
)
ERROR_COLUMNS = COLUMNS[1:5]
ALPHA_T = (1, 1.5, 2, 3, 4, 5, 6, 16)


def load_rows(root):
    """Verify the declared table facts and return rows with column witnesses."""
    path = root / "n13a_analysis_A.csv"
    reader = csv.DictReader(path.open())
    if not set(COLUMNS) <= set(reader.fieldnames or ()):
        raise ValueError("FACT 1: missing declared columns")
    columns = {key: reader.fieldnames.index(key) + 1 for key in COLUMNS}
    rows = [{key: float(row[key]) for key in COLUMNS} for row in reader]
    if tuple(row["alpha_T"] for row in rows) != ALPHA_T:
        raise ValueError("FACT 1: unexpected alpha_T rows")
    if any((row["k1"], row["k2"]) != (29, 58) for row in rows):
        raise ValueError("FACT 1: expected k1=29 and k2=58")
    if any(rows[-1][key] != 0 for key in ERROR_COLUMNS):
        raise ValueError("FACT 2: reference errors must be zero")
    return rows, columns


def expectation(alpha_t):
    """Evaluate the declared single-pole analytic curve."""
    alpha_t = np.asarray(alpha_t)
    return (1 + alpha_t) * np.exp(-alpha_t)


def largest_ratio_row(rows):
    """Return the row and ratio with the largest absolute departure from one."""
    ratios = np.asarray([row["epsilon_g_AD"] for row in rows]) / expectation(
        [row["alpha_T"] for row in rows])
    index = int(np.argmax(np.abs(ratios - 1)))
    return rows[index], float(ratios[index])


BLUE, ORANGE, RING = "#0072B2", "#D55E00", "#D62728"


def power_of_ten(value):
    """Write a magnitude as m x 10^e in mathtext, two significant figures."""
    mantissa, exponent = f"{abs(value):.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def build_figure(rows):
    """Draw only the seven nonreference rows, with computed extrema rings."""
    samples = [row for row in rows if row["alpha_T"] != 16]
    x = [row["alpha_T"] for row in samples]
    style = {"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
             "xtick.labelsize": 8, "ytick.labelsize": 8,
             "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.8))
        fig.subplots_adjust(left=.115, right=.98, bottom=.36, top=.88, wspace=.48)
        grid = np.linspace(1, 6, 400)
        left.plot(grid, expectation(grid), color="black", lw=.7,
                  label=r"$(1+\alpha T)e^{-\alpha T}$", zorder=1)
        for key, marker, color, label in (
            ("epsilon_g_FD_k1", "^", ".45", "AD − difference at step $h$"),
            ("epsilon_g_FD_k2", "v", ".65", "AD − difference at step $2h$"),
        ):
            right.plot(x, [abs(row[key] - row["epsilon_g_AD"]) for row in samples],
                       ls="none", marker=marker, color=color, ms=4, label=label)
        left.plot(x, [row["epsilon_g_AD"] for row in samples], "o", color=BLUE,
                  ms=4.2, label="forward-mode AD", zorder=3)
        left.plot(x, [row["epsilon_g_FD"] for row in samples], "s", color=ORANGE,
                  mfc="none", ms=5, mew=.8, label="Richardson differences", zorder=4)
        ratio_row, ratio = largest_ratio_row(samples)
        left.plot(ratio_row["alpha_T"], ratio_row["epsilon_g_AD"], "o",
                  ms=9, mfc="none", mec=RING, mew=.8, zorder=5)
        left.annotate(f"{ratio:.3g} of the estimate",
                      (ratio_row["alpha_T"], ratio_row["epsilon_g_AD"]),
                      xytext=(.03, .13), textcoords="axes fraction",
                      arrowprops={"arrowstyle": "->", "lw": .6, "color": RING})
        right.plot(x, [abs(row["complex_bar_difference"]) for row in samples],
                   "o", color="black", ms=4, label="AD − Richardson")
        right.plot(x, [row["complex_bar_limit"] for row in samples], "--o",
                   color=".4", ms=3, lw=.8, label="0.1 × error")
        difference_row = max(samples, key=lambda row: abs(row["complex_bar_difference"]))
        difference = abs(difference_row["complex_bar_difference"])
        right.plot(difference_row["alpha_T"], difference, "o", ms=9,
                   mfc="none", mec=RING, mew=.8)
        right.annotate(power_of_ten(difference), (difference_row["alpha_T"], difference),
                       xytext=(.42, .37), textcoords="axes fraction",
                       arrowprops={"arrowstyle": "->", "lw": .6, "color": RING})
        for label, ax in zip(("(a)", "(b)"), (left, right)):
            ax.set_xlim(.8, 6.2)
            ax.set_yscale("log")
            ax.set_xlabel(r"simulation time $\alpha T$")
            ax.text(0, 1.06, label, transform=ax.transAxes, va="bottom")
            ax.grid(alpha=.15, lw=.5)
        left.set_ylabel(r"relative error of $\partial S/\partial p$")
        right.set_ylabel("difference of relative errors")
        handles, labels = left.get_legend_handles_labels()
        other_handles, other_labels = right.get_legend_handles_labels()
        order = (1, 2, 0)
        fig.legend([handles[i] for i in order] + other_handles,
                   [labels[i] for i in order] + other_labels,
                   loc="lower center", ncol=3, frameon=False,
                   columnspacing=1.3, handlelength=1.6, fontsize=8)
    return fig, ratio_row, ratio, difference_row


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "out")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2] / "data" / "supplementary" / 'ad_and_differences'

    rows, _ = load_rows(root)
    fig, *_ = build_figure(rows)

    for suffix in ("png", "pdf"):
        fig.savefig(args.out / f"ad_and_differences.{suffix}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
