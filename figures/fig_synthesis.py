"""Reproduction figure script."""
import csv, os
import numpy as np
import matplotlib.pyplot as plt
from ieee_style import use_pubstyle, DCOL_W, panel_label, ALPHA_T, ALPHA_T_COLOR, LEGEND_FS, time_strip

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
    rows = list(csv.DictReader(open(os.path.join(DATA, "twopole_model", "synthesis_designs.csv"))))
    design = {r["alpha_T"]: (float(r["m"]), float(r["g"]), float(r["duration"])) for r in rows}
    loss = {r["alpha_T"]: float(r["return_loss_db"]) for r in rows}
    w = np.linspace(-4, 4, 1601)
    db = lambda p: 10 * np.log10(np.maximum(p, 1e-12))
    fig, ax = plt.subplots(1, 3, figsize=(DCOL_W, DCOL_W * 0.30), constrained_layout=True)
    for k in ALPHA_T:
        m, g, _ = design[repr(k)]
        p = s11_power(w, m, g)
        ax[0].plot(w, db(p), "-", color=ALPHA_T_COLOR[k], lw=1.0)
        ax[1].plot(w, db(1 - p), "-", color=ALPHA_T_COLOR[k], lw=1.0)
    m, g, duration = design["1.0"]
    ax[0].plot(w, db(s11_power(w, m, g, duration)), "--", color=ALPHA_T_COLOR[1.0], lw=1.0)
    for a in ax[:2]:
        a.axvspan(-1, 1, color="0.93", lw=0, zorder=0)
        a.set_xlim(-4, 4); a.set_xticks([-4, -2, 0, 2, 4]); a.set_xlabel(r"$(f-f_c)/(B/2)$")
    ax[0].axhline(-20, color="0.6", lw=0.5, zorder=1)
    ax[1].text(0, -11.3, "passband", fontsize=LEGEND_FS, ha="center", va="bottom", color="0.35")
    ax[0].set_ylim(-45, 9); ax[0].set_yticks([-40, -30, -20, -10, 0]); ax[0].set_ylabel(r"$|S_{11}|$ (dB)")
    ax[1].set_ylim(-12, 0.5); ax[1].set_yticks([-12, -9, -6, -3, 0]); ax[1].set_ylabel(r"$|S_{21}|$ (dB)")
    ax[0].legend(handles=[plt.Line2D([], [], color="k", lw=1.0, ls="-", label="long run"),
                          plt.Line2D([], [], color=ALPHA_T_COLOR[1.0], lw=1.0, ls="--", label=r"run of $\bar\alpha T=1$")],
                 loc="upper center", ncol=2, fontsize=LEGEND_FS, columnspacing=1.0)
    scan = sorted((float(k), v) for k, v in loss.items() if k != "inf")
    ax[2].axhline(20, color="0.6", lw=0.5, zorder=1)
    ax[2].plot([x for x, _ in scan], [y for _, y in scan], "-", color="0.6", lw=1.0)
    for k in ALPHA_T:
        ax[2].plot(k, loss[repr(k)], "o", color=ALPHA_T_COLOR[k], ms=3.2, zorder=5)
    ax[2].set_xlim(0.8, 8.2); ax[2].set_ylim(11, 22.5)
    ax[2].set_xlabel(r"Simulation time $\bar\alpha T$"); ax[2].set_ylabel("Return loss, long run (dB)")
    for a, tag in zip(ax, "abc"):
        panel_label(a, tag)
    time_strip(fig, r"\bar\alpha T")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_synthesis.{ext}"))


if __name__ == "__main__":
    main()
