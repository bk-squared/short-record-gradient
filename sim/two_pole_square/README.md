# Square dual-mode cavity optimization

Section VII-B and Fig. 8 compare the split of a square dual-mode filter optimized at several fixed simulation times. The shorter-time designs have a larger coupling; their centers remain within 0.008 modal half-width of the target.

Use rfx `4c7bbf2`. Use [the rfx environment](../../environments/rfx.md), JAX 0.10.2, NumPy 2.4.6 and SciPy. Acquisition uses float32 on a GPU; later identification uses a separate CPU float64 environment.

The order is: prepare and check the initial design; run each duration from that same design; evaluate each final design on a long response; then reduce pole splits and predictions.
The driver modules are `r28_tp2_start.py`, `r28_tp2_arm.py`, `r28_tp2_measure.py` and `r28_tp2_predictions.py`.
The first step reads the distributed `frozen_r27.json` beside the script. It is the original qualified numerical input,
with execution metadata removed. The original qualification calculation and its import closure are also supplied
as `r27_tp_qualification.py` and `r27_tp_qual_finish.py`.
The direct duration driver reads `R28_ROOT` (the prepared study root), `R28_OUT` (new output directory) and
`R28_ARM` (`A1`, `A1.5`, `A2`, `A3`, or `B`, where B is the 6.6-decay-time reference).
With those original inputs present it writes per-iteration CSV/JSON, gradient checkpoints and `final_design.json`.
`r28_tp2_mesh.py` repeats a final design at another mesh; it is not a start-design generator.

## Complete command sequence with the supplied qualification

Run in the GPU environment from the repository root:

```sh
export RFX_SOURCE_SHA=4c7bbf2fb07ca139ed470b1353164e48cfa6386d
export PYTHONPATH="$PWD/software/rfx-design"
export JAX_PLATFORMS=cuda,cpu
export JAX_ENABLE_X64=false
export R28_ROOT=runs/square
R28_OUT=runs/square/start python sim/two_pole_square/r28_tp2_start.py --rfx-checkout software/rfx-design
for arm in A1 A1.5 A2 A3 B; do
  R28_ARM="$arm" R28_OUT="runs/square/arm_$arm" python sim/two_pole_square/r28_tp2_arm.py --rfx-checkout software/rfx-design
  R28_ARM="$arm" R28_OUT="runs/square/arm_$arm" python sim/two_pole_square/r28_tp2_mesh.py --rfx-checkout software/rfx-design
done
python sim/two_pole_square/r28_tp2_predictions.py --results-root runs/square
```

The start and qualification-finish scripts have no argument parser. Their explicit JAX 0.10.2 and
GPU assertions are solver prerequisites; a stubbed solver cannot satisfy them.
The start calculation writes its gate before any optimizer runs. Each mesh calculation reads that arm's
`final_design.json`, then writes `mesh_500/final_truth.json` and the refined meshes. The prediction reduction reads
those outputs and writes `predictions.json` beside its script; it no longer requires submission metadata.
To regenerate the qualification independently:

```sh
export RFX_SOURCE_SHA=4c7bbf2fb07ca139ed470b1353164e48cfa6386d
export PYTHONPATH="$PWD/software/rfx-design"
export JAX_PLATFORMS=cuda,cpu
export JAX_ENABLE_X64=false
export R27_ROOT=runs/square-qualification
R27_OUT=runs/square-qualification/qualification python sim/two_pole_square/r27_tp_qualification.py --rfx-checkout software/rfx-design
R27_OUT=runs/square-qualification/qualification_finish python sim/two_pole_square/r27_tp_qual_finish.py --rfx-checkout software/rfx-design
```

The second command writes `frozen.json`. Compare its numerical fields and qualification conditions with the
supplied `frozen_r27.json`; a failed condition stops the chain. The frozen optimizer input is not silently replaced.


## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `R28_ROOT` | Prepared qualification, start and duration directories | Distributed qualification and supplied generator | rfx `4c7bbf2` | `runs/square` |
| `R28_OUT` | New directory for one fixed duration | Current duration driver | Current scripts | `runs/square/A1` |
| `R28_ARM` | Duration selection, not a file | User setting | Same driver | `A1` |
| `--rfx-checkout` | Public acquisition source and geometry helpers | External checkout | `4c7bbf2` | `software/rfx-design` |

## Comparison and limitations

The reduced result is `data/two_pole_square_loop.csv`; its source projection is `data/sources/square_predictions.csv`. Compare the split difference to the same 6.6-decay-time reference and compare the re-evaluated model prediction. Do not interpret that finite-reference difference as the shift from an untruncated optimum.

The optimizer uses two parameters, mean insert epsilon and its signed difference over 4 x 4 blocks. `r28_tp2_arm.py` sets 80 updates, a step limit of 0.15 linewidth and a log-transmission objective at three fixed frequencies. A successful process exit does not replace the pole-pair, reference-duration and step checks. The commands above supply the qualification and all numerical stages; native execution has not been verified in this pass.

Processor model and measured total wall time: not recorded in the available original files.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `INSERT_MM` | `((8.0, 8.0, 2.0), (16.0, 16.0, 7.5))` | [`r28_tp2_scene.py:22`](r28_tp2_scene.py#L22) |
| `BOX_M` | `(0.024, 0.024, 0.01)` | [`r28_tp2_scene.py:23`](r28_tp2_scene.py#L23) |
| `INPUT_M` | `(0.006, 0.012, 0.0)` | [`r28_tp2_scene.py:24`](r28_tp2_scene.py#L24) |
| `ND` | `16` | [`r28_tp2_scene.py:25`](r28_tp2_scene.py#L25) |
| `OUTPUT_MM` | `(12.0, 18.0, 0.0)` | [`r28_tp2_scene.py:26`](r28_tp2_scene.py#L26) |
| `QD` | `4201.0825` | [`r28_tp2_scene.py:27`](r28_tp2_scene.py#L27) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### VII-B, square optimization

The start gate fixes the two-pole design before the five arms run. Each endpoint uses three mesh sizes. Retain the 0.5 mm truth records for predictions.

```sh
python tools/run_study.py --list 11
python tools/run_study.py 11
```

This stage uses rfx 4c7bbf2 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `r28_tp2_start.py` → `r28_tp2_arm.py` → `r28_tp2_mesh.py` → `r28_tp2_predictions.py`.

The numerical outputs include `runs/square/arm_A3/mesh_500/final_truth.json`, `runs/square/arm_B/arm_B.csv`, `runs/square/arm_B/final_design.json`, `runs/square/arm_B/mesh_500/final_truth.json`, `runs/square/predictions.json`, `runs/square/start/start_gate.json`.
