"""Reproduction figure script."""
import csv, json, os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from ieee_style import (use_pubstyle, DCOL_W, panel_label, ALPHA_T, ALPHA_T_COLOR, SOLVER_MARK, LEGEND_FS, time_strip,
                        solver_handles, color_handles)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
KS = ALPHA_T
KCOL = ALPHA_T_COLOR
ONE_POLE = "#c62828"
FT, HW = 6.091415157384745e9, 1.220626795775488e6
DB = 10 / np.log(10)


def rows(f):
    return list(csv.DictReader(open(os.path.join(DATA, f))))


def onepole():
    r = sorted(rows("onepole_scan_round39.csv"), key=lambda z: float(z["f110_hz"]))
    x = np.array([(float(z["f110_hz"]) - FT) / HW for z in r])
    xs = np.linspace(x[0], x[-1], 2401)
    out = {}
    for k in KS + (4.6,):
        g = CubicSpline(x, [float(z[f"J_T_{k}"]) for z in r])(xs)
        out[k] = (xs, 10 * np.log10(g / g.max()), xs[int(np.argmax(g))])
    return out


def twopole_rfx():
    r = sorted((z for z in rows("two_pole_circ_scan.csv") if z["solver"] == "rfx"), key=lambda z: float(z["u"]))
    u = np.array([float(z["u"]) for z in r]); d = np.array([float(z["delta_over_alpha"]) for z in r])
    ug = np.linspace(u[0], u[-1], 2401); dg = CubicSpline(u, d)(ug)
    out = {}
    for k in KS:
        J = CubicSpline(u, [float(z[f"J_k{k}"]) for z in r])(ug)
        out[k] = (dg, -DB * (J - J.min()) / 3, dg[int(np.argmin(J))])   # dB of the geometric-mean transmission
    return out


def ideal_shift(k):
    def S(w, d, T):
        out = 0
        for rr, s in ((1, -1), (-1, 1)):
            den = 1 + 1j * (w - s * d); out = out + rr * (1 - np.exp(-den * T)) / den
        return out
    J = lambda d, T: -np.sum(np.log(np.abs(S(np.array([-1., 0., 1.]), d, T)) ** 2))
    opt = lambda T: minimize_scalar(lambda d: J(d, T), bounds=(.3, 5), method="bounded", options=dict(xatol=1e-10)).x
    return opt(k) - opt(6.6)


def curves(ax, data, xlabel, xlim):
    for k in KS:
        xs, y, xm = data[k]
        ax.plot(xs, y, "-", color=KCOL[k], lw=1.0)
        ax.plot(xm, 0, "o", color=KCOL[k], ms=3.2, zorder=5)
    ax.set_xlim(*xlim); ax.set_ylim(-6, 0.5)
    ax.set_xlabel(xlabel); ax.set_ylabel("Objective relative to optimum (dB)")


def main():
    use_pubstyle()
    fig, ax = plt.subplots(1, 3, figsize=(DCOL_W, DCOL_W * 0.30), constrained_layout=True)
    op = onepole(); tp = twopole_rfx()
    curves(ax[0], op, r"$(f_{110}-f_t)/\Delta f_{1/2}$", (-4, 4))
    curves(ax[1], tp, r"Pole half-separation $\delta/\bar\alpha$", (0.7, 3.2)); ax[1].set_ylabel("")
    a = ax[2]
    kk = np.linspace(1.0, 6.6, 113)
    a.plot(kk, [ideal_shift(k) for k in kk], "-", color="0.6", lw=1.0)
    opt = rows("two_pole_circ_optimum.csv"); o46 = json.load(open(os.path.join(DATA, "two_pole_circ_optimum_4p6tau.json")))
    for s, name in (("rfx", "rfx"), ("openems", "openEMS"), ("meep", "Meep")):
        r = [z for z in opt if z["solver"] == s and float(z["k"]) < 6.6]
        T = [float(z["k"]) for z in r] + [4.6]; y = [float(z["delta_star_minus_delta_star_6p6"]) for z in r] + [o46[s]["J_T"]["4.6"]["shift"]]
        a.plot(T, y, SOLVER_MARK[name], color="k", mfc="none", ms=3.4, mew=0.7)
    sq = rows("two_pole_square_loop.csv")
    a.plot([float(z["k"]) for z in sq], [float(z["measured_shift"]) for z in sq], "x", color="k", ms=4, mew=0.8)
    x66 = op[6.6][2]
    a.plot([1.0, 1.5, 2.0, 3.0, 4.6], [op[k][2] - x66 for k in (1.0, 1.5, 2.0, 3.0, 4.6)], SOLVER_MARK["rfx"], color=ONE_POLE,
           mfc="none", ms=3.4, mew=0.7)
    fd = {z["label"]: float(z["f_minus_target_linewidths"]) for z in rows("dl2_final_designs.csv")}
    a.plot([2.0], [2 * (fd["A_final"] - fd["B_final"])], "x", color=ONE_POLE, ms=4, mew=0.8, zorder=6)
    a.axhline(0, color="0.8", lw=0.5, zorder=0)
    a.set_xlabel(r"Simulation time $\alpha T$ ($\bar\alpha T$ for two poles)"); a.set_ylabel(r"Optimum shift / $\Delta f_{1/2}$")
    a.set_xlim(0.8, 6.8); a.set_ylim(-0.08, 1.62)
    handles = ([plt.Line2D([], [], color="0.6", lw=1.0, label="model")] + solver_handles(ms=3.4)
               + [plt.Line2D([], [], marker="x", ls="", color="k", ms=4, mew=0.8, label="rfx, optimizer")]
               + color_handles([("k", "two poles"), (ONE_POLE, "one pole")]))
    a.legend(handles=handles, loc="upper right", fontsize=LEGEND_FS, ncol=2, columnspacing=1.0)
    for axx, t in zip(ax, "abc"):
        panel_label(axx, t)
    time_strip(fig, r"\alpha T,\ \bar\alpha T")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_optimum_pair.{ext}"))


if __name__ == "__main__":
    main()
