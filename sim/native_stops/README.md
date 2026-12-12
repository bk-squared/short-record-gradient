# Stopping criteria in the three solvers

Fig. 6 compares 63 stopping times on ten structures. This folder records native stopping rules and reduces their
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
python sim/native_stops/n1_case1_rfx.py --out runs/native-case1 --rfx-checkout software/rfx-design
python sim/native_stops/n1_analyse.py runs/native-case1
```

`JOB_ID` is a local identifier written only to output metadata. `N1_ACQ_SHA` must name the installed acquisition source.
The acquisition first checks the Q and frequency against the stored initial design, then writes `comparator.json`,
`meta.json` and `reference.npz`. The NPZ contains `t`, `y`, `dy`, `energy_t`, `energy` and `energy_same_time`.
The reduction writes `stops.csv`, `analysis.json` and diagnostic traces. Compare the seven `case1` rows of
`data/table2/combined.csv` with the resulting stop times and sensitivity errors, by criterion.
The source comparison requires Q within 1 % of 2492.1997 and frequency within half the stored modal half-width.
For the error ratios, use 0.02 absolute ratio as a rerun tolerance. Reproduce the inclusion filter `in_range`
when comparing with the plotted 63 stops.

| Argument | Meaning | File or folder expected | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--out` in an acquisition | New directory for native samples and metadata | Output folder | Acquisition step | Matching solver below | `runs/native-case1` |
| `--rfx-checkout` | External rfx source and geometry helpers | Public source tree | External checkout | `4c7bbf2` for case1; `fdcbad7` for cavity depths | `software/rfx-design` |
| `case_dir` of `n1_analyse.py` | Acquired samples, derivatives and stopping times of the solver's criteria | Folder with `reference.npz` and `meta.json` | First command | Same acquisition | `runs/native-case1` |
| `--threads` in `n1_case2_openems.py` | openEMS CPU threads | Positive integer | User setting | openEMS 0.37.0, CSXCAD 0.7.0 | `8` |
| `--stored` in `n1_case3_meep.py` | Q 3000 reference and its law curve | Folder with `reference.json` and `law.csv` | `meep_2d/meep_round6.py --mode new` | Meep 1.34.0 | `runs/meep-new` |
| `--stored` / `--n8-analyse-input-1` in `n8_analyse.py` | Previously reduced cavity used for comparison | Analysis JSON | Cavity analysis; complete original input not distributed | Later identification source, public revision not established | `runs/cavity-analysis.json` |
| `--record-dir` | Wire-depth acquisition root | Folder with `reference.npz`, `meta.json` and grid metadata | `n8_run.py` | rfx `fdcbad7` | `runs/depth-0.5` |
| `--n8-run-scene-sha` | Revision of the included cavity acquisition implementation | Revision string; not a file | Original implementation inventory | No separately versioned public revision identified | No verified public value |

For an independent openEMS cavity acquisition:

```sh
export JOB_ID=local
python sim/native_stops/n1_case2_openems.py --out runs/native-case2 --threads 8 --rfx-checkout software/rfx-cavity --openems-checkout software/openEMS
python sim/native_stops/n1_analyse.py runs/native-case2
```

Use [openEMS 0.37.0 and CSXCAD 0.7.0](../../environments/openems.md). This chain uses a new 16-decay-time
reference. Its common-time comparison is separate from `case2_samecount.py`, which implements the equal-sample-count
values substituted into Fig. 6. Compare the latter with `data/table2/case2_samecount.json`.
For Meep, after [the cavity chain](../meep_2d/README.md):

```sh
export JOB_ID=local
python sim/native_stops/n1_case3_meep.py --out runs/native-case3 --stored runs/meep-new
python sim/native_stops/n1_analyse.py runs/native-case3
```

The script checks Q within 1 %, the reference DFT within 1e-6, the floor within a factor 1.5, and stored error ratios
within 0.02. It then runs native field and DFT stopping rules with their three thresholds.

The remaining collection paths are incomplete from a fresh clone. `n1_cases45.py` expects the patch records,
the original cavity analysis, and per-depth analyses. `n1_combined.py` combines those with cases 1–3 and
an external modal-weight calculation. The modal-weight column is not needed for the Fig. 6 scatter.
`n1_case5_fine.py`, `n1_case5_ripple.py` and `n1_case5_samecount.py` consume the regenerated patch records and
fine-time reduction; they do not acquire the patch. A complete fresh-input sequence for these collectors is not
established here. Their distributed outputs are checked without a solver by `tables/figure_values.py`.

The single-pole parameters are set in `n1_case1_rfx.py`: 16 tied permittivities at 2.2, 0.5 mm mesh, forward tangent
seed theta/4, pilot duration 48 ns and final length 2,256,822 steps. `n1_analyse.py` applies energy thresholds
-30, -40, -50 and -60 dB, the port-signal rule and two DFT rules. The finite-difference cavity uses
h=1.719438986730111e-5 in `n1_case2_openems.py`; Meep uses h=3e-5 in `n1_case3_meep.py`.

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
