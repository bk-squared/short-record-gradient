"""Reproduction figure script."""
import csv, json, os
import numpy as np
from _cavity_bins import resonance_index
import matplotlib.pyplot as plt
from ieee_style import use_pubstyle, COL_W, SOLVER_MARK, LEGEND_FS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
TAU2_NS = 262.9
EXTRAPOLATION = "#01665e"
PENCIL = "#6a3d9a"


def main():
    use_pubstyle()
    fig, a0 = plt.subplots(figsize=(COL_W, COL_W * 0.8), constrained_layout=True)
    ax = [a0]
    t = json.load(open(os.path.join(DATA, "H_board2_h_tables.json")))
    T, e = [], []
    for rc, re_ in zip(t["H-c"]["rows"], t["H-e"]["rows"]):
        i = resonance_index(2, re_["H_e"]["bin_indices"])
        T.append(rc["T_s"] * 1e9)
        e.append(re_["H_e"]["per_bin_gradient_error"][0][i])
    m = SOLVER_MARK["rfx"]
    ax[0].loglog(T, e, "-", marker=m, color="k", mfc="white", ms=3.6, mew=0.8, lw=1.0, label="direct DFT")
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, "d1_tm110_gradients.csv")))
            if r["board"] == "2" and r["parameter"] == "ln_eps_r"]
    for method, ls, lab in [("P+F", "-", "frozen derivative, port and probes"), ("P", "--", "frozen derivative, port alone")]:
        rr = sorted([r for r in rows if r["method"] == method], key=lambda r: float(r["T_ns"]))
        ax[0].loglog([float(r["T_ns"]) for r in rr], [float(r["relative_error"]) for r in rr], ls, marker=m, color=EXTRAPOLATION,
                     mfc="white", ms=3.6, mew=0.8, lw=1.0, label=lab)
    cells = [r for r in csv.DictReader(open(os.path.join(DATA, "coupling", "n11_cells.csv")))
             if r["record"] == "d0.5" and r["channels"] == "P"]
    frozen = sorted(float(r["relative_error"]) for r in cells if r["route"] == "frozen")
    assert np.allclose(frozen, sorted(float(r["relative_error"]) for r in rows if r["method"] == "P"), rtol=1e-6)
    rr = sorted([r for r in cells if r["route"] == "pencil"], key=lambda r: float(r["T_ns"]))
    ax[0].loglog([float(r["T_ns"]) for r in rr], [float(r["relative_error"]) for r in rr], "--", marker=m, color=PENCIL,
                 mfc="white", ms=3.6, mew=0.8, lw=1.0, label="pencil derivative, port alone")
    ax[0].axhline(1e-2, color="0.75", lw=0.6)
    ax[0].text(150, 1.15e-2, "1 %", ha="center", va="bottom", fontsize=7, color="0.4")
    ax[0].set_ylim(1.2e-3, 40)
    ax[0].set_xlabel("Simulation time (ns)")
    ax[0].set_ylabel(r"Sensitivity error $\epsilon_g$ at TM$_{110}$", labelpad=3.44)
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.37, 1.0), fontsize=LEGEND_FS)
    sec = ax[0].secondary_xaxis("top", functions=(lambda x: x / TAU2_NS, lambda y: y * TAU2_NS))
    sec.set_xlabel(r"$\alpha T$")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_extrapolation.{ext}"))


if __name__ == "__main__":
    main()
