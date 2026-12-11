"""Reproduction figure script."""
import matplotlib
matplotlib.use("Agg")  # headless-safe; deliberately overrides any interactive backend
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  -- importing registers the SciencePlots styles

COL_W = 3.4    # IEEE single-column width (in)
DCOL_W = 7.16  # IEEE double-column (full text) width (in)


def use_pubstyle():
    # SciencePlots base look (Times serif, thin spines, inward minor ticks,
    # accessible cycle). no-latex -> mathtext: no LaTeX/dvipng dependency.
    plt.style.use(["science", "ieee", "no-latex"])
    # lineage overrides on top of the SciencePlots base.
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.autolayout": False,      # composites own layout via constrained_layout
        "pdf.fonttype": 42,              # TrueType, not Type 3: IEEE PDF eXpress rejects Type 3 fonts
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.default": "regular",
        # readable, consistent sizes (explicit per-call sizes still win).
        # Full-width figure* panels are placed at ~1:1, so these pt values are
        # the on-page sizes; kept generous so multi-panel composites stay as
        # legible as the upscaled single-column schematics.
        "font.size": 10,
        # titles stay banned (docstring; the pre-build check enforces it) --
        # this only keeps a stray title from rendering at an outsized default.
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.borderpad": 0.3,
        "legend.labelspacing": 0.3,
        "legend.handlelength": 1.6,
        # keep the submitted-lineage colormap discipline (unchanged on purpose)
        "image.cmap": "viridis",
        # grid is applied per-axes in the figure code, not globally
        "axes.grid": False,
    })


def panel_label(ax, tag):
    """One panel-label style for every figure (IEEE: lowercase letter in parentheses, consistent within the article):
    plain '(a)' just above the top-left corner of the axes, at the axis-label size."""
    ax.text(0.0, 1.015, f"({tag.strip('()')})", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=plt.rcParams["axes.labelsize"], fontweight="normal")
