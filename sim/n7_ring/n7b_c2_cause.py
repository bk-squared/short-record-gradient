'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from n7b_calibrate import dft
from n7b_meep import write


def minimum(frequencies, values):
    """Return the grid minimum and vertex of the three lowest samples' parabola."""
    indices = np.argsort(values, kind="stable")[:3]
    x = frequencies[indices]
    origin = float(frequencies[int(np.argmin(values))])
    a, b, c = np.polyfit(x-origin, values[indices], 2)
    if a <= 0:
        raise ValueError("Three lowest points do not define an upward parabola")
    return dict(grid=origin, refined=float(origin-b/(2*a)),
                fit_frequencies=x.tolist(), fit_values=values[indices].tolist())


def offset_table(frequencies, values, fcen, baseline):
    """Read both signed offsets and divide by the baseline at the same offset."""
    rows = []
    for offset in (-.02, -.015, -.01, -.005, .005, .01, .015, .02):
        f = fcen+offset
        base_f = .13+offset
        value = float(np.interp(f, frequencies, values))
        reference = float(np.interp(base_f, frequencies, baseline))
        rows.append(dict(offset=offset, frequency=f, drop_ratio=value,
                         baseline_frequency=base_f, baseline_drop_ratio=reference,
                         ratio_to_fc013=value/reference))
    return rows


def measure(path, frequencies):
    """Compute full-record ratios through the unchanged native DFT helper."""
    with np.load(path) as record:
        spectra = dft(record["t"], record["ez"], frequencies)
        metadata = json.loads(str(record["metadata_json"]))
        through = abs(spectra[:, 1]/spectra[:, 0])
        drop = abs(spectra[:, 2]/spectra[:, 0])
        band = (frequencies >= .11) & (frequencies <= .15)
        deviation = abs(through-1)
        result = dict(record=str(path), record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      fcen=metadata["source"]["frequency"], metadata=metadata,
                      through_ratio=through.tolist(), through_deviation=deviation.tolist(),
                      drop_ratio=drop.tolist(), minimum=minimum(frequencies, drop),
                      max_through_deviation=float(max(deviation[band])), max_drop_ratio=float(max(drop[band])),
                      max_through_frequency=float(frequencies[band][np.argmax(deviation[band])]),
                      max_drop_frequency=float(frequencies[band][np.argmax(drop[band])]))
    return result


def figure(out, frequencies, runs):
    """Draw all measured samples and the fixed c2 bars; retain PNG and PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.labelsize": 10,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8})
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 5.4), sharex=True, constrained_layout=True)
    for run, color, style in zip(runs, ("red", "black", "blue"), ("--", "-", ":")):
        for ax, key in zip(axes, ("drop_ratio", "through_deviation")):
            ax.plot(frequencies, run[key], color=color, ls=style, label=f"$f_c={run['fcen']:.2f}$")
            ax.axvline(run["fcen"], color=color, ls=style, lw=.65, alpha=.65)
            idx = int(np.argmax(np.asarray(run[key])[(frequencies >= .11) & (frequencies <= .15)]))+100
            ax.plot(frequencies[idx], run[key][idx], marker="x", color=color)
        axes[0].plot(run["minimum"]["grid"], min(run["drop_ratio"]), marker="o", ms=4, color=color)
    for ax, bar in zip(axes, (.001, .002)):
        ax.hlines(bar, .11, .15, colors="#757575", ls="-.", label="c2 bar (0.11–0.15)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(.10, .16)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.legend(loc="upper left", ncol=2)
    axes[0].set_ylabel(r"$|D_{drop}|/|D_{ref}|$")
    axes[1].set_ylabel(r"$||D_{through}/D_{ref}|-1|$")
    axes[1].set_xlabel("Frequency (Meep units)")
    for suffix in ("png", "pdf"):
        fig.savefig(out/f"c2-source-centres.{suffix}", dpi=400)
    plt.close(fig)


def main():
    """Write per-bin evidence after reproducing the stored baseline to 1e-12."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", nargs=3, type=Path, required=True)
    parser.add_argument("--baseline-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frequencies = np.arange(1000, 1601)/10000
    runs = [measure(path, frequencies) for path in args.records]
    assert [run["fcen"] for run in runs] == [.12, .13, .14]
    stored = json.loads(args.baseline_json.read_text())
    differences = {}
    for key in ("through_ratio", "drop_ratio"):
        differences[key] = float(np.max(abs(np.asarray(runs[1][key])[100:501]-stored[key])))
        assert differences[key] <= 1e-12, differences
    for key in ("max_through_deviation", "max_drop_ratio"):
        differences[key] = abs(runs[1][key]-stored[key])
        assert differences[key] <= 1e-12, differences
    for run in runs:
        run["offsets"] = offset_table(frequencies, run["drop_ratio"], run["fcen"], runs[1]["drop_ratio"])
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(frequencies=frequencies.tolist(), runs=runs, reproduction_absolute_differences=differences,
                  baseline_json=str(args.baseline_json),
                  formula="D(f)=dt sum_n E(t_n) exp(-2 pi i f t_n); all samples; maxima over 0.11–0.15",
                  conclusion='')
    write(args.out/"c2-cause.json", result)
    figure(args.out, frequencies, runs)
    print(json.dumps(dict(output=str(args.out), reproduction=differences,
                          summaries=[{k:r[k] for k in ("fcen", "minimum", "max_through_deviation", "max_drop_ratio", "offsets")} for r in runs])), flush=True)


if __name__ == "__main__":
    main()
