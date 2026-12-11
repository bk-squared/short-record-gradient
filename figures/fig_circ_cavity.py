"""Reproduction figure script."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ieee_style import use_pubstyle, COL_W

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def main():
    use_pubstyle()
    fig, ax = plt.subplots(figsize=(COL_W * 0.5, COL_W * 0.5), constrained_layout=True)
    m = np.load(os.path.join(DATA, "two_pole_circ_wall_mask.npy"))
    ax.imshow(np.where(m.T, 0.93, 0.55), origin="lower", extent=(0, 24, 0, 24), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for ix in range(4):
        for iy in range(4):
            x, y = 8 + 2 * ix, 8 + 2 * iy
            plus = (ix < 2) == (iy < 2)
            ax.add_patch(Rectangle((x, y), 2, 2, fc="#c6dbef" if plus else "#fcbba1", ec="k", lw=0.3))
            ax.text(x + 1, y + 1, "+" if plus else "−", ha="center", va="center", fontsize=6)
    for (x, y), name in (((6, 12), "1"), ((12, 18), "2")):
        ax.plot(x, y, "s", color="k", ms=3)
        ax.text(x - 0.8, y + 0.9, f"port {name}", fontsize=6.5, ha="right" if name == "1" else "center")
    ax.set_xlim(0, 24); ax.set_ylim(0, 24); ax.set_aspect("equal")
    ax.set_xlabel("$x$ (mm)", fontsize=8); ax.set_ylabel("$y$ (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_circ_cavity.{ext}"))


if __name__ == "__main__":
    main()
