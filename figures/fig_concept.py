"""Reproduction figure script."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from ieee_style import use_pubstyle, COL_W, panel_label

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
C_V = "0.35"
C_G = "#c62828"
C_REF = "k"


def main():
    use_pubstyle()
    plt.rcParams.update({"axes.grid": False})
    fig, (ax_t, ax_e) = plt.subplots(2, 1, figsize=(COL_W, COL_W * 1.25), constrained_layout=True)


    t = np.linspace(0, 8, 800)
    T = np.log(100.0)
    env_v = np.exp(-t)
    env_g = t * np.exp(-t) / (1 / np.e)
    ax_t.plot(t, env_v, color=C_V, lw=1.2, ls="-")
    ax_t.plot(t, env_g, color=C_G, lw=1.4, ls="-")
    ax_t.text(1.75, 0.95, r"$\partial v/\partial p \propto t\,e^{-\alpha t}$", color=C_G, fontsize=7.5, va="center")
    ax_t.text(1.15, 0.36, r"$v \propto e^{-\alpha t}$", color=C_V, fontsize=7.5, va="center")
    m = t >= T
    ax_t.fill_between(t[m], 0, env_g[m], color=C_G, alpha=0.18, lw=0)
    ax_t.fill_between(t[m], 0, env_v[m], facecolor="none", edgecolor=C_V, hatch="////", lw=0)
    ax_t.axvline(T, color=C_REF, lw=0.8, ls="--")
    ax_t.text(T + 0.1, 1.02, "simulation ends at $T$\n(resonant part of $S$\nwithin 1 %)", fontsize=7.2, va="top")
    ax_t.annotate("lost from $\\partial S/\\partial p$", xy=(5.0, 0.10), xytext=(7.75, 0.48), fontsize=7, color=C_G,
                  ha="right", va="center", arrowprops=dict(arrowstyle="->", lw=0.6, color=C_G))
    ax_t.annotate("lost from $S$", xy=(4.75, 0.004), xytext=(7.75, 0.25), fontsize=7, color=C_V, ha="right", va="center",
                  arrowprops=dict(arrowstyle="->", lw=0.6, color=C_V))
    ax_t.set_xlim(0, 8)
    ax_t.set_ylim(0, 1.12)
    ax_t.set_xlabel(r"Time $\alpha t$")
    ax_t.set_ylabel("Envelope (norm.)")
    panel_label(ax_t, "(a)")


    TT = np.linspace(0.2, 9, 400)
    ax_e.semilogy(TT, np.exp(-TT), color=C_V, lw=1.2, ls="-")
    ax_e.semilogy(TT, (1 + TT) * np.exp(-TT), color=C_G, lw=1.4, ls="-")
    ax_e.text(4.5, 8e-2, r"$\epsilon_g$ of $\partial S/\partial p$: $(1+\alpha T)\,e^{-\alpha T}$", color=C_G, fontsize=7.0, rotation=-23)
    ax_e.text(5.3, 3.2e-4, r"$\epsilon_{S,\mathrm{r}}$ of $S$: $e^{-\alpha T}$", color=C_V, fontsize=7.0, rotation=-29)
    ax_e.axhline(1e-2, color="0.75", lw=0.6)
    ax_e.plot([np.log(100)], [1e-2], "o", color=C_V, ms=3.5)
    ax_e.plot([6.638], [1e-2], "o", color=C_G, ms=3.5)
    ax_e.annotate("", xy=(6.55, 1e-2), xytext=(np.log(100) + 0.1, 1e-2),
                  arrowprops=dict(arrowstyle="-|>", lw=0.8, color=C_G, mutation_scale=7))
    ax_e.text(0.25, 1.2e-2, "1 %", color="0.4", fontsize=7.0, va="bottom")
    ax_e.text(6.6, 1.7e-2, r"$\alpha T \geq 6.64$ ($\times$1.44)", color=C_G, fontsize=7.0, va="bottom")
    ax_e.set_xlim(0, 9)
    ax_e.set_xticks([0, 2, 4, 6, 8])
    ax_e.set_ylim(1.2e-4, 1.6)
    ax_e.set_xlabel(r"Simulation time $\alpha T$")
    ax_e.set_ylabel("Relative error")
    panel_label(ax_e, "(b)")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_concept.{ext}"))


if __name__ == "__main__":
    main()
