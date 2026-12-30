# AD against finite differences and coefficient arithmetic

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `DT` | `9.532874347654823e-13` | [`n13_k1_cause.py:21`](n13_k1_cause.py#L21) |
| `EPS_0` | `8.8541878128e-12` | [`n13_k1_cause.py:22`](n13_k1_cause.py#L22) |
| `H` | `2e-06` | [`n13a_analyse.py:18`](n13a_analyse.py#L18) |
| `MULTIPLES` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)` | [`n13a_analyse.py:19`](n13a_analyse.py#L19) |
| `CUTS` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 16.0)` | [`n13a_analysis.py:22`](n13a_analysis.py#L22) |
| `EPS_0` | `8.8541878128e-12` | [`n13a_coeffs.py:23`](n13a_coeffs.py#L23) |
| `FREQUENCY` | `6084571923.519347` | [`n13a_coeffs.py:26`](n13a_coeffs.py#L26) |
| `ALPHA` | `3803806.910433805` | [`n13a_coeffs.py:27`](n13a_coeffs.py#L27) |
| `QD` | `8402.165` | [`n13a_coeffs.py:28`](n13a_coeffs.py#L28) |
| `END_S` | `4.20631236e-06` | [`n13a_runner.py:24`](n13a_runner.py#L24) |
| `CUTS` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 16.0)` | [`n13a_runner.py:25`](n13a_runner.py#L25) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Forward AD and Richardson differences on the cavity

Use CPU float64 for A and the coefficient twin for A32. Recheck nominal, amplitude probe and both signs at 29, 58 and 116 increments before Richardson extrapolation. The original float32 GPU coefficient test stopped before the difference comparison.

The comparator against the stored board-2 record exits 2, and the chain accepts that code. Arm A meets the frequency bar (1.1e-9) and the full-record S11 bar (8.4e-4). Its loaded Q is 5000.02 against 5025.29, 0.50 % apart, so it misses the 2.5e-4 Q bar. The stored record was computed in float32, and rounding the fill's Ca to float32 makes the loss per step 0.55 % smaller than in float64. The twin A32 carries the link. It meets the same three bars against board 2 (Q within 3.8e-5). The decay difference between A and A32 that their coefficients predict, 19381 s⁻¹, matches the identified difference, 19373 s⁻¹. The analysis reads the twin and only the comparator's full-record S11.

```sh
python tools/run_study.py --list 21
python tools/run_study.py 21
```

This stage uses rfx fdcbad7 on CPU, NumPy, SciPy and the plotting environment on CPU. Allow 8 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (depths). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n13a_runner.py` → `n13a_ca_readout.py` → `n13a_coeffs.py` → `n13a_analysis.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `supplementary/ad_and_differences/n13a_analysis_A.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 21 --out data` installs these files for the readers.
