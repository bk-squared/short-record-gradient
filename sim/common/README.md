# Shared calculations

`theory.py` implements the analytical single-mode errors of Section II. `round5_common.py` supplies the duration list,
DFT and CSV/JSON readers used by the solver studies. Neither file is a solver entry point and neither writes a paper
result when invoked directly. Use NumPy and SciPy in the environment of the calling study.

The distributed-data check exercises the formulas and their consequences:

```sh
python tables/text_values.py
```

Run this from the repository root. It writes standard output only. Original standalone hardware and runtime:
not recorded, because these modules were imported by other calculations.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `RUNGS` | `(1, 1.5, 2, 3, 4, 5, 6, 7, 8)` | [`round5_common.py:17`](round5_common.py#L17) |

## Native cavity reductions

From the repository root run `python tools/run_study.py 18 19 31`. Study 18 loads `diagnose.py`
for the paired completion fits on CPU. Study 19 writes `runs/cavity/SHA256SUMS` from the regenerated
records with `record_manifest.py`. Study 31 checks this manifest before reading the full band.
Use Python 3.11 or later for file hashing. See the [environment guide](../../REPRODUCE.md) for the
separate cavity and extrapolation checkouts. The analysis uses JAX 0.10.2 and NumPy 2.4.6.
