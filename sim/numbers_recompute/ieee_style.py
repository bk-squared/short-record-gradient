"""IEEE publication style using SciencePlots."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import scienceplots  # noqa: F401  -- importing registers the SciencePlots styles

COL_W = 3.4
DCOL_W = 7.16


def use_pubstyle():


    plt.style.use(["science", "ieee", "no-latex"])

    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.autolayout": False,
        "font.family": "serif",
        "mathtext.default": "regular",




        "font.size": 10,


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

        "image.cmap": "viridis",

        "axes.grid": False,
    })


    try:
        font_manager.findfont('STIXGeneral', fallback_to_default=False)
        plt.rcParams['font.serif'] = ['STIXGeneral']
    except ValueError:
        pass
