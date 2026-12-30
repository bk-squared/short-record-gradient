# Reference and frequency-band reductions

These modules use recorded responses and identified poles for independent checks, including the off-resonance comparison in Section IV-C.

Use NumPy and SciPy; B/B1 reductions additionally use JAX 0.10.2 and rfx `f5271ac350` with CPU float64. See [the analysis environment](../../environments/rfx.md).

The eleven stored-record reductions read the numeric inputs in `inputs/` and the published data. Check the text calculations with





```sh
python tables/text_values.py
```

Run from the repository root. It reads only data/ and writes standard output.

## Restored driver and numerical reductions

`run_all.py` is the original eleven-module driver with working-report output removed. It writes numerical JSON.
The committed reduced outputs are `data/numbers_recompute/checks.json` and `b1pf.json`; the latter retains
all frequency points and both complex responses for a separate full-band magnitude and phase comparison
without a solver.
The native checks share `sim/common/diagnose.py`. The record manifest is generated after cavity acquisition.




## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--inputs` | Native records and SHA256SUMS | Study 19 | Matching cavity solver | `runs/cavity` |
| `--scene-modules` | Cavity scene | Public scripts | Cavity | `sim/cavity_rfx` |
| `--cavity-summary` | Cavity comparison | Study 19 | Cavity | `runs/round18_results/cavity/summary.json` |
| `--rfx-checkout` | Cavity solver | External installation | Cavity | `software/rfx-cavity` |
| `--output` | Numeric report | This stage | Same solver | `runs/b1pf.json` |
| `--recompute-b1pf-revision-1` | Earlier extrapolation-source revision | Public rfx checkout | `f5271ac350` | `f5271ac350` |
| `--producer-checkout` | Public extrapolation checkout | External installation | See above | `software/rfx-extrapolation` |

## Comparison and limitations

Compare the full band with `data/numbers_recompute/b1pf.json`. Keep missing quantities explicit.



Processor model and measured total wall time: not recorded in the available original files.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `COL_W` | `3.4` | [`ieee_style.py:13`](ieee_style.py#L13) |
| `DCOL_W` | `7.16` | [`ieee_style.py:14`](ieee_style.py#L14) |
| `EXPECTED_TM110` | `0.005102652795673775` | [`recompute_b.py:21`](recompute_b.py#L21) |
| `EXPECTED_WITNESS` | `7.807839488425002e-05` | [`recompute_b.py:22`](recompute_b.py#L22) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### IV-C, off-resonance bins

The reduction reads the four reference pairs on their native clocks. Select counted bins with absolute offset at most two half widths and durations one through five for the 0.96–1.27 Meep range. The separate A1 calculation uses offsets five through twenty.

```sh
python tools/run_study.py --list 6
python tools/run_study.py 6
```

This stage uses rfx fdcbad7 on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (3, 5). The first command displays the expanded sequence without starting a solver.

Order of operations follows `d_offres_measure.py`.

The numerical outputs include `runs/round30d_results/per_pair.csv` and its reduced copy `numbers_recompute/per_pair.csv` under `runs/reduced/data/`.

### Corrections 9 and 10

A1 through A11 use compact numeric inputs, including the fitted box modes and frozen bin definitions. Preserve partial-coverage statuses. A5 lacks a domain-energy history. B1 uses the cavity records and the same checksum-pinned fit as the earlier differences.

```sh
python tools/run_study.py --list 31
python tools/run_study.py 31
```

This stage uses NumPy, SciPy and the plotting environment on CPU, rfx f5271a on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (6, 19). The first command displays the expanded sequence without starting a solver.

Order of operations follows `run_all.py` → `recompute_b1pf.py`.

The numerical outputs include `runs/b1pf.json`, `runs/numbers_recompute.json`.
