# Stopping criteria in the three solvers

Fig. 6 compares 63 stopping times on six structures in three solvers, one at five port couplings. This folder records native stopping rules and reduces their
sensitivity errors. The independent single-pole rfx acquisition below is the shortest complete rfx chain in this folder.
Other structures require the additional inputs listed below.

Use rfx `4c7bbf2` for the single-pole filter, JAX 0.10.2 and NumPy 2.4.6, with float32 fields and a CUDA GPU;
use [the rfx environment](../../environments/rfx.md). The original single-pole allocation was one 24 GiB GPU,
6 CPU cores, 32 GiB RAM and 12 GiB scratch. GPU model and measured total wall time were not recorded in the retained
specification. The time limit was one hour. The run has 2,256,822 time steps plus a 48 ns pilot.

From the repository root, with rfx `4c7bbf2` installed from `software/rfx-design`:

```sh
export JOB_ID=local
export N1_ACQ_SHA=4c7bbf2fb07ca139ed470b1353164e48cfa6386d
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$PWD/software/rfx-design"
export REPRO_RFX_CHECKOUT=software/rfx-design
python sim/native_stops/n1_case1_rfx.py --out runs/native-case1
```

Then use the separate CPU identification environment (JAX 0.10.2 and NumPy 2.4.6):

```sh
export PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
python sim/native_stops/n1_analyse.py runs/native-case1
```

`JOB_ID` is a local identifier written only to output metadata. `N1_ACQ_SHA` must name the installed acquisition source.
The acquisition first checks the Q and frequency against the stored initial design, then writes `comparator.json`,
`meta.json` and `reference.npz`. The NPZ contains `t`, `y`, `dy`, `energy_t`, `energy` and `energy_same_time`.
All three `n1_analyse.py` reductions use public rfx `b56d5abaa7` from
`software/rfx-identification`, on CPU with float64, separately from acquisition.
The reduction writes `stops.csv`, `analysis.json` and diagnostic traces. Compare the seven `case1` rows of
`data/table2/combined.csv` with the resulting stop times and sensitivity errors, by criterion.
The source comparison requires Q within 1 % of 2492.1997 and frequency within half the stored modal half-width.
For the error ratios, use 0.02 absolute ratio as a rerun tolerance. Reproduce the inclusion filter `in_range`
when comparing with the plotted 63 stops.

| Argument | Meaning | File or folder expected | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--out` in an acquisition | New directory for native samples and metadata | Output folder | Acquisition step | Matching solver below | `runs/native-case1` |
| `--rfx-checkout` | Comparison/geometry source for openEMS and cavity-depth helpers; case1 uses the package/source exports above | Public source tree | External checkout | `fdcbad7` | `software/rfx-cavity` |
| `case_dir` of `n1_analyse.py` | Acquired samples, derivatives and stopping times of the solver's criteria | Folder with `reference.npz` and `meta.json` | First command | CPU identification `b56d5abaa7` | `runs/native-case1` |
| `--threads` in `n1_case2_openems.py` | openEMS CPU threads | Positive integer | User setting | openEMS 0.37.0, CSXCAD 0.7.0 | `8` |
| `--stored` in `n1_case3_meep.py` | Q 3000 reference and its law curve | Folder with `reference.json` and `law.csv` | `meep_2d/meep_round6.py --mode new` | Meep 1.34.0 | `runs/meep-new` |
| `--stored` / `--n8-analyse-input-1` in `n8_analyse.py` | Previously acquired cavity used for comparison | Directory with plan.json and reference.npz | `cavity_rfx/h_run.py` | CPU identification `b56d5abaa7` | `runs/cavity/board_2` |
| `--record-dir` | Wire-depth acquisition root | Folder with `reference.npz`, `meta.json` and grid metadata | `n8_run.py` | rfx `fdcbad7` | `runs/depth-0.5` |
| `--n8-run-scene-sha` | Revision of the included cavity acquisition implementation | Revision string; not a file | Original implementation inventory | No separately versioned public revision identified | No verified public value |

For an independent openEMS cavity acquisition:

```sh
export RFX_OPENEMS_COMMIT=2000574e8785667a4ad107ad32a304a5034d872a
export JOB_ID=local
python sim/native_stops/n1_case2_openems.py --out runs/native-case2 --threads 8 --rfx-checkout software/rfx-cavity
```

Then use the separate CPU identification environment (JAX 0.10.2 and NumPy 2.4.6):

```sh
export PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
python sim/native_stops/n1_analyse.py runs/native-case2
```

Use [openEMS 0.37.0 and CSXCAD 0.7.0](../../environments/openems.md). This chain uses a new 16-decay-time
reference. Its common-time comparison is separate from `case2_samecount.py`, which implements the equal-sample-count
values substituted into Fig. 6. Compare the latter with `data/table2/case2_samecount.json`.
For Meep, after [the cavity chain](../meep_2d/README.md):

```sh
export JOB_ID=local
python sim/native_stops/n1_case3_meep.py --out runs/native-case3 --stored runs/meep-new
```

Then use the separate CPU identification environment (JAX 0.10.2 and NumPy 2.4.6):

```sh
export PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
python sim/native_stops/n1_analyse.py runs/native-case3
```

The script checks Q within 1 %, the reference DFT within 1e-6, the floor within a factor 1.5, and stored error ratios
within 0.02. It then runs native field and DFT stopping rules with their three thresholds.

The collectors use the case folders, the patch in `runs/residue/openems` and all five port depths. Keep native logs for the modal-weight and same-count checks.






The single-pole parameters are set in `n1_case1_rfx.py`: 16 tied permittivities at 2.2, 0.5 mm mesh, forward tangent
seed theta/4, pilot duration 48 ns and final length 2,256,822 steps. `n1_analyse.py` applies energy thresholds
-30, -40, -50 and -60 dB, the port-signal rule and two DFT rules. The finite-difference cavity uses
h=1.719438986730111e-5 in `n1_case2_openems.py`; Meep uses h=3e-5 in `n1_case3_meep.py`.

## Modal weight and prepared comparisons

The acquisition layout is generated by the runner. Inputs to `w_recompute.py` are read-only. Its weight files and the case-5 fine windows feed `n1_combined.py`.














## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `H` | `1.719438986730111e-05` | [`n1_case2_openems.py:19`](n1_case2_openems.py#L19) |
| `F` | `6080761327.915797` | [`n1_case2_openems.py:21`](n1_case2_openems.py#L21) |
| `F` | `5734687795.482127` | [`n1_case3_meep.py:24`](n1_case3_meep.py#L24) |
| `ALPHA` | `6373638.429469145` | [`n1_case3_meep.py:25`](n1_case3_meep.py#L25) |
| `H` | `3e-05` | [`n1_case3_meep.py:26`](n1_case3_meep.py#L26) |

The small original board-1 analysis summary is supplied as `inputs/summary_1.json` for
`--n1-cases45-board-summary`. A regenerated summary from `h_analyse.py` may instead be supplied with its actual provenance.
`n8_analyse.py --stored` takes the acquired board directory (including its native reference), rather than an analysis JSON.
The acquisition writer is already supplied as `cavity_rfx/h_run.py`.

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. 6, case 1

Use the single-pole design GPU environment and switch to CPU float64 for identification. The dated verification covers this case only.

```sh
python tools/run_study.py --list native1
python tools/run_study.py native1
```

This stage uses rfx 4c7bbf2 on GPU, rfx b56d5a on CPU. Plan for a CUDA GPU with 24 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `n1_case1_rfx.py` → `n1_analyse.py`.

The numerical outputs include `runs/native-case1/analysis.json`, `runs/native-case1/identification.json`, `runs/native-case1/meta.json`, `runs/native-case1/stops.csv`.

### Fig. 6, case 2

Preserve all native logs, signed port clocks and end-criterion subdirectories for the same-count checks.

```sh
python tools/run_study.py --list native2
python tools/run_study.py native2
```

This stage uses openEMS 0.37.0 and CSXCAD 0.7.0 on CPU, rfx b56d5a on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `n1_case2_openems.py` → `n1_analyse.py`.

The numerical outputs include `runs/native-case2/analysis.json`, `runs/native-case2/identification.json`, `runs/native-case2/meta.json`, `runs/native-case2/stops.csv`.

### Fig. 6, case 3

First qualify the fixed-step Qd = 3000 reference. The native field and DFT criteria use that reference.

```sh
python tools/run_study.py --list native3
python tools/run_study.py native3
```

This stage uses Meep 1.34.0 on CPU, rfx b56d5a on CPU. The identification step peaked at 44.4 GiB of host memory in the original analysis; allow 64 GiB. Actual peaks vary with record length. Prerequisites run first in their own environments (3). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n1_case3_meep.py` → `n1_analyse.py`.

The numerical outputs include `runs/native-case3/analysis.json`, `runs/native-case3/identification.json`, `runs/native-case3/meta.json`, `runs/native-case3/stops.csv`.

### Fig. 6, port coupling

Vary port depth from 0.5 to 2.5 mm. A separate 1 mm acquisition with dielectric Q 4758.567 supplies case 4 and is analysed like the five depths; the stopping-time collector of Fig. 6 reads that analysis.

```sh
python tools/run_study.py --list depths
python tools/run_study.py depths
```

This stage uses rfx fdcbad7 on GPU, rfx b56d5a on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (1). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n8_run.py` → `n8_analyse.py`.

The numerical outputs include `runs/depths/d2.5/bins.json`, `runs/depths/d2.5/build.json`, `runs/depths/d2.5/ident.json`, `runs/depths/d2.5/identification.json`, `runs/depths/d2.5/pulse.json`, `runs/depths/d2.5/reference.json`.

### Fig. 6, 63 stopping times

Use the three native cases, the depth series and the residue study. Check the case-4 comparator before collecting the patch. The collector recomputes the modal weights, then compares equal-time and equal-count cuts.

```sh
python tools/run_study.py --list 14
python tools/run_study.py 14
```

This stage uses rfx fdcbad7 on CPU, rfx b56d5a on CPU, NumPy, SciPy and the plotting environment on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (native1, native2, native3, depths, 23). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n1_cases45.py` → `n1_case5_fine.py` → `w_recompute.py` → `n1_combined.py` → `case2_samecount.py` → `n1_case5_ripple.py` → `n1_case5_samecount.py` → `reduce_study.py`.

openEMS writes the field energy to its log, and tests its EndCriteria, at wall-clock intervals of about 4 s, not at fixed time steps. The native stops of case 2 and the energy stops of case 5 therefore fall on other time steps on a faster or slower machine, and their errors move with them; the poles do not (Q and D agree to 1e-5). A rerun on the lab cluster, at 150-164 million cell updates per second against 146 in the recorded run, moved the case-2 stops from alpha*T 2.24-5.09 to 2.45-5.24 and the case-5 stops from 3.82-7.35 to 3.12-7.96. Its error on the cavity stayed within 1.004-1.010 times Eq. (3), and its error on the patch was 1.039-1.057 times Eq. (8), the excitation-delay estimate, against 1.040-1.052 in the recorded run. On such a rerun `tools/regenerate.py --check` reports the case-2 and case-5 rows of `tables/stops_by_record.py` and the patch ratios of `tables/figure_values.py` as MISMATCH; the distributed logs reproduce the printed values.

The projected files under `runs/reduced/data/` are `table2/combined.csv`, `table2/case2_samecount.json`, `table2/samecount.json`. After a successful run in a disposable clone, `python tools/reduce_study.py 14 --out data` installs these files for the readers.
