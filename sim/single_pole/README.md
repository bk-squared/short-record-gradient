# Single-pole mesh and fitted-maximum studies

Section VII-A and VIII-C test the single-pole optimum on 0.5,0.25,1/6 mm meshes. Three- and five-design parabola fits locate its maximum within 0.016 modal half-width over the stated durations.

Use rfx `4c7bbf2` for acquisition and the separate later CPU identification source described in [the environment notes](../../environments/rfx.md). Use [the rfx environment](../../environments/rfx.md), JAX 0.10.2, NumPy 2.4.6 and SciPy. Acquisition uses float32 on a GPU; later identification uses a separate CPU float64 environment.

The stages are scene checks (`n10_scene.py`), preliminary pole and port checks (`n10_prelim.py`), an old/new readout comparison (`n10_comparator.py`, `n10_cpu.py`), placement and first design acquisition (`n10_stage1.py`), local refinement and parabola fits (`n10_stage2.py`), then pole/background decomposition (`n10_diagnosis.py`, `n10_pole_split.py`).
Optimization and re-identification are separate paths (`n10_arm.py`, `n10_arm_identify.py`, `n10_arm_measure.py`, `n10_arm_pd.py`, `n10_arm_b_reidentify.py`).
The original numerical initial-design input tree is supplied under `inputs/` (`frozen.json`, `arms.json`,
`onepole_scan_round39.csv`, `dl2_final_designs.csv`), and the three original placement files under `stage1_placement/`.
The separate old/new source archives, their full comparison manifests and raw records are not supplied.
No complete fresh-clone command chain for the fitted maxima or optimization can therefore be given here.
Do not replace those comparison inputs with the final-design CSV, which has a different purpose.

## Restored input locations

Use `--inputs sim/single_pole/inputs` in the preliminary and stage-one commands, and
`--placement sim/single_pole/stage1_placement/placement_0p5.json` (or `0p25`, `0p167`) in the corresponding fits.
These are the committed numerical calibration inputs, with only execution metadata removed.
`n10_stage1.py place` is the existing placement generator; inspect its required preliminary outputs before running it.
The original source-archive staging wrappers do not provide a public pair of old/new solver implementations.
The fitted-maximum tables and the source pair needed to regenerate them remain missing; final-design Q tables
cannot substitute for those fits.


## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--mesh` | Cell size label: 0p5,0p25,0p167 | User setting | Same scene | `0p25` |
| `--out` | New scene, simulation, fit or diagnostic output directory | Current stage | Current scripts | `runs/single-pole` |
| `--inputs` | Prepared study input tree and original comparison metadata | Preparation not distributed | Same study | `runs/single-inputs` |
| `--prelim`, `--basis-prelim` | Preliminary pole, mesh and port readout | `n10_prelim.py` | Same mesh | `runs/single-prelim` |
| `--comparator`, `--comparison` | Successful old/new readout comparison JSON | `n10_comparator.py` or `n10_cpu.py` | Matching two source trees | `runs/single-comparison.json` |
| `--placement` | Selected center, slope and design-coordinate placement JSON | `n10_stage1.py place` | Same mesh | `runs/single-placement.json` |
| `--stage1-table` | CSV of first-stage design acquisitions | `n10_stage1.py` | Same mesh | `runs/single-stage1.csv` |
| `--table` | CSV of local design acquisitions, can be repeated | First/refined `n10_stage2.py` execution | Same mesh and readout | `runs/single-stage2.csv` |
| `--fit` | Three- and five-point fitted maxima CSV | `n10_stage2.py` | Same design samples | `runs/single-fit.csv` |
| `--old-tree`, `--new-tree` | Separate public solver/readout source trees | External checkouts | Matching original comparison; exact pair not established here | `software/rfx-design`, `software/rfx-identification` |
| `record`, `--record` | Native raw time-series file | Acquisition stage | Matching scene and mesh | `runs/single-record.npy` |
| `--expected-sha256`, `--sha256` | Digest of the exact raw file | Acquisition file digest | Same file | SHA-256 of the supplied record |
| `--n10-identify-current-commit` | Later identification revision metadata | External checkout | Original later source must be verified | No verified value for every readout path |

## Comparison and limitations

No compact per-mesh fitted-maximum table was found in the committed source tree. `data/dl2_final_designs.csv` contains the earlier final-design evaluations and is not sufficient to recompute the 0.016 three-mesh fit claim. Those text rows remain solver-only. Compare fitted maxima to their own untruncated reference, preserving the three-/five-design fit choice.

The three meshes and 16-block geometry are set in `n10_scene.py`; `n10_stage2.py` sets nine local designs spaced by 0.25 half-width and fits three and five points. Complete path-argument documentation for all auxiliary readouts is still needed.

The retained fitting specification uses 2 CPU cores, 4 GiB RAM, 12 GiB scratch and a 15-minute limit. Acquisition hardware and total measured time are not recorded in that specification.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `TARGET_HZ` | `6091415157.384745` | [`n10_arm_measure.py:18`](n10_arm_measure.py#L18) |
| `FREQ_MAX` | `12000000000.0` | [`n10_identify.py:23`](n10_identify.py#L23) |
| `CHANNELS` | `4` | [`n10_identify.py:24`](n10_identify.py#L24) |
| `START_HZ` | `6084091396.610092` | [`n10_scene.py:17`](n10_scene.py#L17) |
| `ROUND23_HWHM_HZ` | `1220626.795775488` | [`n10_scene.py:18`](n10_scene.py#L18) |
| `T_TAU` | `(1.0, 1.5, 2.0, 3.0, 4.6, 6.6, 6.64)` | [`n10_stage1.py:18`](n10_stage1.py#L18) |
| `X_STAGE1` | `(-4.0, -2.0, 0.0, 2.0, 4.0)` | [`n10_stage1.py:19`](n10_stage1.py#L19) |
