"""Simulation input or post-processing routine."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n4c_chebyshev as n4c

OUT = Path(__file__).resolve().parents[2] / "data" / "twopole_model" / "synthesis_designs.csv"
TIMES = (None,) + tuple(sorted({round(1.0 + 0.25 * i, 2) for i in range(29)} | {6.6}))


def design(alpha_t, g_reference):
    duration = np.inf if alpha_t is None else alpha_t / g_reference
    rows = [r for r in n4c.search(duration)["minima"] if r["readable"]]
    if len(rows) != 1:
        raise RuntimeError(f"alpha_T={alpha_t}: {len(rows)} readable designs")
    return rows[0]["m"], rows[0]["g"], duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    m0, g0, _ = design(None, 1.5)
    if abs(m0 - np.sqrt(11) / 2) > 1e-6 or abs(g0 - 1.5) > 1e-6:
        raise RuntimeError(f"untruncated design {m0}, {g0} is not sqrt(11)/2, 3/2")
    band = np.arange(-10000, 10001) * 1e-4
    with args.output.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["alpha_T", "duration", "m", "g", "kQe_change", "Qe_change", "delta_k_QL",
                    "return_loss_db", "reflection_zero"])
        for alpha_t in TIMES:
            m, g, duration = design(alpha_t, g0)
            worst = float(np.max(np.abs(n4c.s11(band, m, g)) ** 2))
            zero = float(np.sqrt(m * m - g * g)) if m > g else float("nan")
            w.writerow(["inf" if alpha_t is None else repr(alpha_t), "inf" if alpha_t is None else repr(duration),
                        repr(m), repr(g), repr((m / g) / (m0 / g0) - 1), repr(g0 / g - 1), repr((m - m0) / g0),
                        repr(float(-10 * np.log10(worst))), repr(zero)])
    print(args.output.read_text())


if __name__ == "__main__":
    main()
