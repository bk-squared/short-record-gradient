"""Reproduction figure script."""
import csv, os
import numpy as np
import matplotlib.pyplot as plt
from ieee_style import use_pubstyle, COL_W, panel_label

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def s11_power(omega, m, g, duration=np.inf):
    total = -1.0 + 0j
    for sign in (1, -1):
        d = g + 1j * (omega - sign * m)
        total = total + g * (1.0 if np.isinf(duration) else -np.expm1(-d * duration)) / d
    return np.abs(total) ** 2


def main():
    use_pubstyle()
    rows = {r["alpha_T"]: r for r in csv.DictReader(open(os.path.join(DATA, "twopole_model", "synthesis_designs.csv")))}
    get = lambda k: (float(rows[k]["m"]), float(rows[k]["g"]), float(rows[k]["duration"]))
    w = np.linspace(-4, 4, 1601)
    db = lambda p: 10 * np.log10(np.maximum(p, 1e-12))
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, COL_W * 0.6), sharex=True, constrained_layout=True)
    m, g, _ = get("inf")
    ax[0].plot(w, db(s11_power(w, m, g)), "k-", lw=1.0, label="designed on a converged run")
    ax[1].plot(w, db(1 - s11_power(w, m, g)), "k-", lw=1.0)
    for key, c in (("1.0", "#c0392b"), ("2.0", "#e08e45")):
        m, g, duration = get(key)
        p = s11_power(w, m, g)
        ax[0].plot(w, db(p), "-", color=c, lw=1.0, label=rf"designed on runs of $\bar\alpha T={float(key):g}$")
        ax[1].plot(w, db(1 - p), "-", color=c, lw=1.0)
        if key == "1.0":
            ax[0].plot(w, db(s11_power(w, m, g, duration)), ":", color=c, lw=1.0, label=r"the same design as its run of $\bar\alpha T=1$ shows it")
    for a in ax:
        a.axvspan(-1, 1, color="0.93", lw=0, zorder=0)
        a.set_xlim(-4, 4); a.set_xticks([-4, -2, 0, 2, 4]); a.set_xlabel(r"$(f-f_c)/(B/2)$")
    ax[0].axhline(-20, color="0.6", lw=0.5, zorder=1)
    ax[0].set_ylim(-45, 0); ax[0].set_ylabel(r"$|S_{11}|$ (dB)")
    ax[1].set_ylim(-12, 0.5); ax[1].set_yticks([-12, -9, -6, -3, 0]); ax[1].set_ylabel(r"$|S_{21}|$ (dB)")
    handles, labels = ax[0].get_legend_handles_labels()
    order = [0, 1, 3, 2]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center", ncol=1, frameon=False,
               fontsize=7, handlelength=1.8)
    for a, tag in zip(ax, "ab"):
        panel_label(a, tag)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_synthesis.{ext}"))


if __name__ == "__main__":
    main()
