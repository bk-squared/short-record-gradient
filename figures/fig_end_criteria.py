"""Reproduction figure script."""
import csv, os
import numpy as np
import matplotlib.pyplot as plt
from ieee_style import (use_pubstyle, DCOL_W, panel_label, SOLVER_MARK, CRITERION_COLOR, SENSITIVITY_COLOR, RESPONSE_COLOR,
                        LEGEND_FS)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
F0, HW = 6.084571923519e9, 0.605394672e6


def rows(fname):
    return list(csv.DictReader(open(os.path.join(DATA, fname))))


def col(r, k):
    return np.array([float(x[k]) for x in r])


def main():
    use_pubstyle()
    cur = rows("energy_stop_cavity_s11_gradient.csv")
    st = rows("energy_stop_cavity_stops.csv")
    port = [x for x in rows("stop_summary.csv") if x["structure"] == "C"][0]
    stops = [(float(x["T_over_tau"]), float(x["S11_magnitude_error_db"]), float(x["gradient_relative_error"]),
              f"energy, $-${abs(int(float(x['threshold_db'])))} dB") for x in st]
    stops.append((float(port["T40_over_tau"]), float(port["feature_magnitude_error_db"]),
                  float(port["feature_gradient_relative_error"]), "port signal"))
    style = [(CRITERION_COLOR["energy"], "white"), (CRITERION_COLOR["energy"], CRITERION_COLOR["energy"]),
             (CRITERION_COLOR["signal"], "white")]

    fig, ax = plt.subplots(1, 3, figsize=(DCOL_W, DCOL_W * 0.28), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.3, 1, 1]})
    t = col(cur, "T_over_tau"); eS = col(cur, "S11_relative_error"); eG = col(cur, "gradient_relative_error")
    ax[0].semilogy(t, eG, "-", color=SENSITIVITY_COLOR, lw=1.2)
    ax[0].semilogy(t, eS, "-", color=RESPONSE_COLOR, lw=1.2)

    ax[0].text(4.6, 0.12, r"$\epsilon_g$ of $\partial S_{11}/\partial\ln\varepsilon_r$", color=SENSITIVITY_COLOR, fontsize=7)
    ax[0].text(5.0, 2.2e-3, r"$\epsilon_S$ of $S_{11}$", color=RESPONSE_COLOR, fontsize=7)
    m = SOLVER_MARK["rfx"]
    for (x, sdb, ge, lab), (c, face) in zip(stops, style):
        ax[0].plot([x, x], [np.interp(x, t, eS), np.interp(x, t, eG)], "-", color=c, lw=0.9)
        ax[0].plot(x, np.interp(x, t, eG), m, color=c, ms=4.0, mfc=face, mew=0.9, label=lab)
        ax[0].plot(x, np.interp(x, t, eS), m, color=c, ms=4.0, mfc=face, mew=0.9)
    ax[0].axhline(0.01, color="0.75", lw=0.6)
    ax[0].text(7.9, 0.0115, "1 %", ha="right", va="bottom", fontsize=7, color="0.4")
    ax[0].set_xlim(0, 8); ax[0].set_ylim(1e-5, 1.5)
    ax[0].set_xlabel(r"Simulation time $\alpha T$"); ax[0].set_ylabel(r"Relative error at $f_{110}$")
    ax[0].legend(loc="lower left", fontsize=LEGEND_FS)
    r = rows("stop_spectra_cavity_fine.csv")
    g = lambda k: col(r, k)
    x = (g("f_hz") - F0) / HW
    S, St = g("S_ref_re") + 1j * g("S_ref_im"), g("S_T40_re") + 1j * g("S_T40_im")
    dS, dSt = g("dS_ref_re") + 1j * g("dS_ref_im"), g("dS_T40_re") + 1j * g("dS_T40_im")
    n = np.max(np.abs(dS))
    ax[1].plot(x, 20 * np.log10(np.abs(S)), "k-", lw=1.0, label="converged")
    ax[1].plot(x, 20 * np.log10(np.abs(St)), "--", color=CRITERION_COLOR["signal"], lw=1.0, label="port signal")
    ax[2].plot(x, np.abs(dS) / n, "k-", lw=1.0)
    ax[2].plot(x, np.abs(dSt) / n, "--", color=CRITERION_COLOR["signal"], lw=1.0)
    for a in ax[1:]:
        a.set_xlim(-6, 6); a.set_xlabel(r"$(f-f_{110})/\Delta f_{1/2}$")
    ax[1].set_ylabel(r"$|S_{11}|$ (dB)"); ax[1].legend(loc="center left", fontsize=LEGEND_FS)
    ax[2].set_ylabel(r"$|\partial S_{11}/\partial\ln\varepsilon_r|$ (norm.)")
    for a, tag in zip(ax, "abc"):
        panel_label(a, tag)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_end_criteria.{ext}"))


if __name__ == "__main__":
    main()
