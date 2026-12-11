"""Compute the four domain-energy stop rows for Table II."""
import csv, math, os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
E = list(csv.DictReader(open(os.path.join(D, "energy_stop_cavity_energy.csv"))))
t = np.array([float(r["T_over_tau"]) for r in E]); db = np.array([float(r["energy_db"]) for r in E])
G = list(csv.DictReader(open(os.path.join(D, "energy_stop_cavity_s11_gradient.csv"))))
T = np.array([float(r["T_over_tau"]) for r in G])
g = np.array([float(r["gradient_relative_error"]) for r in G]); sdb = np.array([float(r["S11_magnitude_error_db"]) for r in G])
li = lambda y, x: math.exp(np.interp(x, T, np.log(y)))
rows = []
for th in (-30, -40, -50, -60):
    x = t[np.where((db <= th) & (np.arange(len(db)) > 1))[0][0]]
    rows.append(dict(threshold_db=th, T_over_tau=x, S11_magnitude_error_db=li(sdb, x), gradient_relative_error=li(g, x),
                     estimate=(1 + x) * math.exp(-x)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "energy_stop_cavity_extra.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
