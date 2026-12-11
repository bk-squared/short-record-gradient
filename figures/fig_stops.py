"""Reproduction figure script."""
import csv, json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from ieee_style import use_pubstyle, COL_W, panel_label

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
MARK = {"rfx": "o", "openEMS": "s", "Meep": "^"}
COL = {"signal": "#1f77b4", "energy": "#d95f02", "dft": "#2a9d55"}
KIND = {"signal": "port or field signal", "energy": "domain energy", "dft": "DFT convergence"}
SOLVER = {"rfx": "rfx, wire port", "openEMS": "openEMS, lumped port", "Meep": "Meep, field monitor"}


def kind(criterion):
    c = criterion.lower()
    if "dft" in c:
        return "dft"
    if "energy" in c or "endcriteria" in c:
        return "energy"
    return "signal"


def stops():
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, "table2", "combined.csv"))) if r["in_range"] == "True"]
    cav = {r["criterion"]: r for r in json.load(open(os.path.join(DATA, "table2", "case2_samecount.json")))["rows_a"]}
    pat = {w["criterion"]: w["stop"] for w in json.load(open(os.path.join(DATA, "table2", "samecount.json")))["windows"]}
    out = []
    for r in rows:
        eg, late = float(r["epsilon_g"]), None
        if r["record"] == "case2":
            eg = cav[r["criterion"]]["same_count"]["epsilon_g"]
        if r["record"] == "case5":
            eg = pat[r["criterion"]]["same_count"]["epsilon_g"]
            late = pat[r["criterion"]]["same_count"]["epsilon_over_estimate_F_D"]
        out.append(dict(solver=r["solver"], kind=kind(r["criterion"]), aT=float(r["alpha_T"]), eg=eg,
                        est=float(r["estimate"]), low=r["record"] == "case5", late=late))
    return out


def main():
    use_pubstyle()
    pts = stops()
    fig, ax = plt.subplots(2, 1, figsize=(COL_W, COL_W * 1.12), sharex=True, constrained_layout=True,
                           gridspec_kw={"height_ratios": [2.1, 1]})
    x = np.linspace(0, 16, 400)
    ax[0].semilogy(x, (1 + x) * np.exp(-x), "k-", lw=1.0, zorder=1)
    ax[0].semilogy(x, np.exp(-x), "--", color="0.55", lw=0.9, zorder=1)
    ax[0].axhline(0.01, color="0.8", lw=0.6, zorder=0)
    ax[0].text(15.8, 0.0125, "1 %", ha="right", va="bottom", fontsize=7, color="0.4")
    ax[0].text(9.3, 3.2e-3, r"$(1+\alpha T)e^{-\alpha T}$", fontsize=8, rotation=-34, ha="center")
    ax[0].text(6.2, 3.0e-4, r"$e^{-\alpha T}$", fontsize=8, color="0.4", rotation=-37, ha="center")
    for p in pts:
        c = COL[p["kind"]]
        style = dict(ms=3.6, mew=0.8, mec=c, mfc=c if p["low"] else "white", zorder=3)
        ax[0].plot(p["aT"], p["eg"], MARK[p["solver"]], **style)
        ax[1].plot(p["aT"], p["eg"] / p["est"], MARK[p["solver"]], **style)
        if p["low"]:
            ax[1].plot([p["aT"], p["aT"]], [p["late"] + 0.045, p["eg"] / p["est"] - 0.045], "-", color="0.6", lw=0.5, zorder=2)
            ax[1].plot(p["aT"], p["late"], MARK[p["solver"]], ms=3.6, mew=0.8, mec="0.25", mfc="white", zorder=3)
    ax[1].axhline(1.0, color="k", lw=0.6, zorder=1)
    ax[0].set_xlim(0, 16); ax[0].set_xticks(range(0, 17, 2)); ax[0].set_ylim(2e-6, 1.6)
    ax[0].set_ylabel(r"Sensitivity error $\epsilon_g$ at the stop")
    ax[1].set_ylim(0.85, 1.85); ax[1].set_yticks([1.0, 1.25, 1.5, 1.75])
    ax[1].set_ylabel(r"$\epsilon_g$ / estimate (3)"); ax[1].set_xlabel(r"$\alpha T$ at the stop")
    ax[1].text(7.9, 1.62, r"patch, $Q$ 20", fontsize=7, ha="left", va="center")
    ax[1].text(7.9, 1.13, r"same stops, $\epsilon_g$ / (6)", fontsize=7, ha="left", va="center", color="0.25")
    h1 = [Line2D([], [], marker=MARK[s], ls="", ms=3.6, mew=0.8, mec="k", mfc="white", label=SOLVER[s]) for s in ("rfx", "openEMS", "Meep")]
    h2 = [Line2D([], [], marker="o", ls="", ms=3.6, mew=0.8, mec=COL[k], mfc="white", label=KIND[k]) for k in ("signal", "energy", "dft")]
    first = ax[0].legend(handles=h1, loc="lower left", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.3)
    ax[0].add_artist(first)
    ax[0].legend(handles=h2, loc="upper right", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.3)
    for a, tag in zip(ax, "ab"):
        panel_label(a, tag)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_stops.{ext}"))


if __name__ == "__main__":
    main()
