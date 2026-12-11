"""Reproduction figure script."""
import csv, json, os
import numpy as np
import matplotlib.pyplot as plt
from ieee_style import use_pubstyle, COL_W, panel_label

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
bound = lambda x: (1 + x) * np.exp(-x)
OPENEMS_PATCH_EXCITATION_END_S = 2.86489511e-9


def cavity_tm110():
    T, e = [], []
    for b in (1, 2):
        t = json.load(open(os.path.join(DATA, f"H_board{b}_h_tables.json")))
        for rc, re_ in zip(t["H-c"]["rows"], t["H-e"]["rows"]):
            i = int(np.argmin(np.array(re_["H_e"]["ratio"][0])))
            T.append(rc["T_over_tau"]); e.append(re_["H_e"]["per_bin_gradient_error"][0][i])
    return np.array(T), np.array(e)


def rows(fname, keep):
    r = [x for x in csv.DictReader(open(os.path.join(DATA, fname))) if keep(x)]
    key = next(k for k in ("actual_tau_multiple", "tau_multiple", "T_over_tau", "requested_tau_multiple") if k in r[0])
    return np.array([float(x[key]) for x in r]), np.array([float(x["measured"]) for x in r])


def other_modes_by_q():
    r = [x for x in csv.DictReader(open(os.path.join(DATA, "cavity_other_modes.csv"))) if x["counts"] == "True" and x["board"] in ("H1", "H2")]
    groups = {}
    for x in r:
        k = (x["board"], x["mode"])
        groups.setdefault(k, []).append(x)
    out = []
    for k, g in groups.items():
        q = np.median([np.pi * float(x["frequency_hz"]) / float(x["alpha_per_s"]) for x in g])
        T = np.array([float(x["actual_tau_multiple"]) for x in g]); e = np.array([float(x["measured"]) for x in g])
        out.append((q, T, e))
    return out


def main():
    use_pubstyle()
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(COL_W, COL_W * 1.45), constrained_layout=True,
                                  gridspec_kw={"height_ratios": [1.35, 1]})
    x = np.linspace(0.8, 8.3, 200)
    ax.semilogy(x, bound(x), "k-", lw=1.0, label=r"estimate (3), $(1+\alpha T)e^{-\alpha T}$")
    tmT, tme = cavity_tm110()
    hi = [
        ((tmT, tme), "s", "cavity, rfx ($Q$ 2500–7100)"),
        (rows("cavity_other_modes.csv", lambda r: r["counts"] == "True" and r["board"] in ("H1", "H2")), "s", None),
        (rows("meep_law_round6_q3000.csv", lambda r: True), "D", "2-D cavity, Meep ($Q$ 940, 2830)"),
        (rows("meep_law_round5.csv", lambda r: r["q_d"] == "1000"), "D", None),
        (rows("openems_law.csv", lambda r: r["structure"] == "cavity_q1000" and r["counts"] == "True"), "o", "cavity, openEMS ($Q$ 580)"),
    ]
    lo = [
        (rows("meep_law_round5.csv", lambda r: r["q_d"] == "300"), "D", "C2", "2-D cavity, Meep ($Q$ 280)"),
        (rows("patch_law.csv", lambda r: float(r["offset_halfwidths"]) == 0), "^", "C1", "patch, rfx ($Q$ 20)"),
        (rows("openems_law.csv", lambda r: r["structure"] != "cavity_q1000" and r["counts"] == "True" and float(r["T_s"]) >= OPENEMS_PATCH_EXCITATION_END_S), "v", "C5", "patch, openEMS ($Q$ 20)"),
        (rows("notch_law.csv", lambda r: float(r["offset_halfwidths"]) == 0), "x", "C3", "notch filter, rfx ($Q$ 4)"),
    ]
    for (T, e), m, lab in hi:
        ax.semilogy(T, e, m, color="k", mfc="k", ms=2.8, mew=0.6, label=lab)
    for (T, e), m, c, lab in lo:
        ax.semilogy(T, e, m, color=c, mfc="none", ms=3.2, mew=0.8, label=lab)
    ax.set_xlabel(r"Simulation time $\alpha T$")
    ax.set_ylabel(r"Sensitivity error $\epsilon_g$ at resonance or notch", labelpad=3.44)
    ax.legend(loc="lower left", fontsize=6.3)

    r = list(csv.DictReader(open(os.path.join(DATA, "detuning_per_bin.csv"))))
    g = lambda k: np.array([float(z[k]) for z in r])
    d, meas = 2 * g("dw_over_linewidth"), g("r")
    xx = np.linspace(-120, 120, 2401)
    est = lambda a: np.exp(-a) * np.abs(1 + a * (1 + 1j * xx))
    axd.fill_between(xx, est(2.0), est(2.14), color="0.8", lw=0, label=r"estimate (3), $\alpha T=2.0$–$2.14$")
    axd.semilogy(d, meas, "s", color="k", mfc="k", ms=2.8, mew=0.6, label="cavity filter, rfx ($Q$ 2500)")
    axd.set_xlim(-70, 110); axd.set_ylim(0.2, 60)
    axd.set_xlabel(r"Detuning $(f-f_{110})/\Delta f_{1/2}$")
    axd.set_ylabel(r"Sensitivity error $\epsilon_g$", labelpad=3.44)
    axd.legend(loc="upper center", fontsize=6.3)
    panel_label(ax, "a"); panel_label(axd, "b")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_floor.{ext}"))


if __name__ == "__main__":
    main()
