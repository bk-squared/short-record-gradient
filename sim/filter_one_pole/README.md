# Single-pole filter optimization and detuning

## Numeric settings in the supplied inputs


These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `(FT, HW)` | `(6091415157.384745, 1220626.795775488)` | [`analyze.py:10`](analyze.py#L10) |
| `INSERT_MM` | `((8.0, 8.0, 2.0), (15.5, 15.5, 7.5))` | [`d_smoke.py:24`](d_smoke.py#L24) |
| `ND` | `16` | [`d_smoke.py:25`](d_smoke.py#L25) |
| `OUTPUT_MM` | `(18.0, 15.5, 0.0)` | [`d_smoke.py:26`](d_smoke.py#L26) |
| `QD` | `4201.0825` | [`d_smoke.py:27`](d_smoke.py#L27) |
| `TAU` | `1.3038788e-07` | [`onepole_scan.py:16`](onepole_scan.py#L16) |
| `LABELS` | `(1.0, 1.5, 2.0, 3.0, 4.6, 6.6, 16.0)` | [`onepole_scan.py:17`](onepole_scan.py#L17) |
| `rc` | `0` | [`r23_dl1_invoke.py:14`](r23_dl1_invoke.py#L14) |
| `ITS` | `[0, 7, 11, 13, 40]` | [`r24c_report.py:18`](r24c_report.py#L18) |

The commands select installed rfx `4c7bbf2` through `PYTHONPATH` pointing to
`software/rfx-design`. `REPRO_RFX_CHECKOUT` supplies that source tree to geometry helpers
imported after argument parsing; these entry points do not accept `--rfx-checkout`.

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### VII-A, objective optimization

Optimize the three duration policies, then evaluate the final designs against the long record.

```sh
python tools/run_study.py --list 8
python tools/run_study.py 8
```

This stage uses rfx 4c7bbf2 on GPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

The Section VII-A optimization uses `r23_dl1.py`. For Section IV-C, study 8 also runs
`r21_dl1.py --detuning` with the cavity GPU environment (rfx `fdcbad7`). This earlier arm A
sets the target to 1.02 times the initial frequency. It stops after logging design 40 and skips
the independent long-record gradient comparisons. From `runs/detuning/arm_A.csv` and
`runs/detuning/frozen.json`, `detuning_range.py` subtracts the target from the fitted frequency
and divides by the initial half-width at designs 0, 7, 11, 13 and 40. The signed extrema in
`runs/detuning/range.json` are `min_halfwidths` and `max_halfwidths`.

The numerical outputs include `runs/one-pole/arms.json`, `runs/one-pole/frozen.json`, `runs/one-pole/truth.csv`.

### Fig. 8(a), single-pole scan

The script forms the scan from the sixteen values in arm B and the frozen bins. It writes each design under the scan root. R39_ROOT defaults to runs/scan and RESOURCE_CHOICE defaults to GPU.

```sh
python tools/run_study.py --list 9
python tools/run_study.py 9
```

This stage uses rfx 4c7bbf2 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `onepole_scan.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `onepole_scan_round39.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 9 --out data` installs these files for the readers.
