# Square dual-mode cavity optimization

Section VII-B and Fig. 8 compare the split of a square dual-mode filter optimized at several fixed simulation times. The shorter-time designs have a larger coupling; their centers remain within 0.008 modal half-width of the target.

Use rfx `4c7bbf2`. Use [the rfx environment](../../environments/rfx.md), JAX 0.10.2, NumPy 2.4.6 and SciPy. Acquisition uses float32 on a GPU; later identification uses a separate CPU float64 environment.

The order is: prepare and check the initial design; run each duration from that same design; evaluate each final design on a long response; then reduce pole splits and predictions.
The driver modules are `r28_tp2_start.py`, `r28_tp2_arm.py`, `r28_tp2_measure.py` and `r28_tp2_predictions.py`.
The first step reads `frozen_r27.json` beside the script. That qualification file and its complete generator are not distributed,
so no full command is possible from a fresh clone. Do not substitute a hand-written success record.
The direct duration driver reads `R28_ROOT` (the prepared study root), `R28_OUT` (new output directory) and
`R28_ARM` (`A1`, `A1.5`, `A2`, `A3`, or `B`, where B is the 6.6-decay-time reference).
With those original inputs present it writes per-iteration CSV/JSON, gradient checkpoints and `final_design.json`.
`r28_tp2_mesh.py` repeats a final design at another mesh; it is not a start-design generator.

## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `R28_ROOT` | Prepared qualification, start and duration directories | Original qualification stage, missing here | rfx `4c7bbf2` | `runs/square` |
| `R28_OUT` | New directory for one fixed duration | Current duration driver | Current scripts | `runs/square/A1` |
| `R28_ARM` | Duration selection, not a file | User setting | Same driver | `A1` |
| `--rfx-checkout` | Public acquisition source and geometry helpers | External checkout | `4c7bbf2` | `software/rfx-design` |

## Comparison and limitations

The reduced result is `data/two_pole_square_loop.csv`; its source projection is `data/sources/square_predictions.csv`. Compare the split difference to the same 6.6-decay-time reference and compare the re-evaluated model prediction. Do not interpret that finite-reference difference as the shift from an untruncated optimum.

The optimizer uses two parameters, mean insert epsilon and its signed difference over 4 x 4 blocks. `r28_tp2_arm.py` sets 80 updates, a step limit of 0.15 linewidth and a log-transmission objective at three fixed frequencies. A successful process exit does not replace the pole-pair, reference-duration and step checks. Full command lines and the missing qualification preparation remain to be completed.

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
