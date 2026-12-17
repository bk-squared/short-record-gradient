"""Compute C9 time and sample-count cuts without assigning verdicts."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import csv
import json
import math
from pathlib import Path

import numpy as np

def dft(t,y,freqs,T=None,sign=-1):
 t=np.asarray(t,float);y=np.asarray(y);freqs=np.atleast_1d(freqs)
 keep=np.ones(len(t),bool) if T is None else t<=T
 tt=t[keep];yy=y[keep];dt=float(np.median(np.diff(t)))
 result=np.zeros(len(freqs),complex)
 for start in range(0,len(tt),4096):
  result+=np.exp(sign*2j*np.pi*freqs[:,None]*tt[None,start:start+4096])@yy[start:start+4096]
 return dt*result

def load_record(root, label):
    """Load the four port arrays from a local record."""
    with np.load(root / label / "port_record.npz", allow_pickle=False) as data:
        return {key: data[key] for key in ("u_time", "i_time", "voltage", "current")}


def counts(record, time=None):
    """Count each channel on its own clock, inclusively at time."""
    return {channel: int(len(record[key]) if time is None else
                         np.count_nonzero(record[key] <= time))
            for channel, key in (("u", "u_time"), ("i", "i_time"))}


def scattering(record, frequency, time=None, keep=None):
    """Evaluate S on native clocks, refusing an unavailable index cut."""
    if keep is not None:
        available = counts(record)
        if any(available[key] < keep[key] for key in ("u", "i")):
            raise ValueError(f"Record shorter than requested counts: {available}, {keep}")
        record = {key: value[:keep["u" if key in ("u_time", "voltage") else "i"]]
                  for key, value in record.items()}
    voltage = dft(record["u_time"], record["voltage"], [frequency], time)[0]
    current = dft(record["i_time"], record["current"], [frequency], time)[0]
    return (voltage - 50 * current) / (voltage + 50 * current)


def gradient(plus, minus, frequency, h, time=None, keep=None):
    """Form the centered finite difference of the two scattering values."""
    return (scattering(plus, frequency, time, keep) -
            scattering(minus, frequency, time, keep)) / (2 * h)


def encoded(value):
    """Represent complex numbers as real and imaginary JSON pairs."""
    return [float(value.real), float(value.imag)] if np.iscomplexobj(value) else float(value)


def comparison(value, stored):
    """Report absolute relative difference with the stored value as denominator."""
    denominator = abs(stored)
    relative = float(abs(value - stored) / denominator) if denominator else None
    return {"value": encoded(value), "stored": encoded(stored),
            "relative_difference": relative}


def evaluate(plus, minus, frequency, h, reference, time, keep, alpha):
    """Compute both cuts against the full-record reference and analytic estimate."""
    x = alpha * time
    estimate = (1 + x) * math.exp(-x)
    result = {"time_s": time, "alpha_T": x, "estimate": estimate,
              "same_count_counts": dict(keep)}
    for name, bound, index_counts in (("time_cut", time, None),
                                       ("same_count", None, keep)):
        g = gradient(plus, minus, frequency, h, bound, index_counts)
        epsilon = float(abs(g - reference) / abs(reference))
        result[name] = {"g": encoded(g), "epsilon_g": epsilon,
                        "epsilon_g_over_estimate": epsilon / estimate}
    return result


def print_table(result):
    """Print cuts, counts, and comparators without applying thresholds."""
    reference = result["reference"]
    print("Reference g [re, im]:", reference["g"])
    print("Reference full counts:", json.dumps(reference["counts"], sort_keys=True))
    print("Reference comparator:", json.dumps(reference["comparator"], sort_keys=True))
    print("Counts are u/i; relative differences use the stored denominator.")
    print(f"{'row':25s} {'alpha*T':>10s} {'eps time':>13s} {'eps count':>13s} "
          f"{'ratio time':>13s} {'ratio count':>13s} {'stored':>13s} {'rel diff':>13s}  counts")
    for row in result["rows_a"] + result["rows_b"]:
        comp = row["comparator"]
        label = row.get("criterion", f"ladder {row.get('T_over_tau'):g}" if "T_over_tau" in row else "")
        count_text = " ".join(f"{key}={value['u']}/{value['i']}" for key, value in row["counts"].items())
        keep = row["same_count_counts"]
        print(f"{label:25s} {row['alpha_T']:10.6f} "
              f"{row['time_cut']['epsilon_g']:13.6e} {row['same_count']['epsilon_g']:13.6e} "
              f"{row['time_cut']['epsilon_g_over_estimate']:13.6e} "
              f"{row['same_count']['epsilon_g_over_estimate']:13.6e} "
              f"{comp['stored']:13.6e} {comp['relative_difference']:13.6e}  "
              f"{count_text} keep={keep['u']}/{keep['i']}")
    print("Stored comparator: epsilon_g for stops; epsilon_g/estimate for ladder rows.")


def main():
    """Read this folder's inputs and write C9 numbers plus a printed table."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("runs/native-case2"))
    parser.add_argument("--law", type=Path, default=Path("data/openems_law.csv"))
    args = parser.parse_args()
    root = args.records
    meta = json.loads((root / "meta.json").read_text())
    analysis = json.loads((root / "analysis.json").read_text())
    frequency, h, alpha = meta["frequency_hz"], meta["h"], meta["alpha0_per_s"]
    plus, minus = (load_record(root, label) for label in ("plus", "minus"))
    reference = gradient(plus, minus, frequency, h)
    result = {
        "frequency_hz": frequency, "h": h, "alpha0_per_s": alpha,
        "relative_difference_definition": "abs(value-stored)/abs(stored); null for zero stored",
        "reference": {"g": encoded(reference),
                      "counts": {"plus": counts(plus), "minus": counts(minus)},
                      "comparator": comparison(reference, complex(*meta["g_ref"]))},
        "rows_a": [], "rows_b": []}
    for token in ("0.001", "0.0001", "1e-05", "1e-06"):
        criterion = "EndCriteria " + token
        stop = next(row for row in analysis["stops"] if row["criterion"] == criterion)
        records = {label: load_record(root, f"end_{token}_{label}")
                   for label in ("nominal", "plus", "minus")}
        time = stop["time_s"]
        cut_counts = {label: counts(record, time) for label, record in records.items()}
        row = evaluate(records["plus"], records["minus"], frequency, h, reference,
                       time, cut_counts["nominal"], alpha)
        row.update(criterion=criterion, counts=cut_counts, same_count_source="nominal",
                   stored_estimate=stop["estimate"],
                   comparator=comparison(row["time_cut"]["epsilon_g"], stop["epsilon_g"]))
        result["rows_a"].append(row)
    with args.law.open(newline="") as stream:
        for stored in csv.DictReader(stream):
            if stored["structure"] != "cavity_q1000":
                continue
            time = float(stored["T_s"])
            cut_counts = {"plus": counts(plus, time), "minus": counts(minus, time)}
            row = evaluate(plus, minus, frequency, h, reference,
                           time, cut_counts["minus"], alpha)
            row.update(T_over_tau=float(stored["T_over_tau"]), counts=cut_counts,
                       same_count_source="minus",
                       comparator=comparison(row["time_cut"]["epsilon_g_over_estimate"],
                                             float(stored["ratio"])))
            result["rows_b"].append(row)
    (root / "case2_samecount.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print_table(result)


if __name__ == "__main__":
    main()
