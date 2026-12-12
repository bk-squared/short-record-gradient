# Single-pole filter optimization and detuning

Section VII-A compares two optimized designs whose resonances are 0.024 half-width apart despite objective-gradient
errors of 3–71 %. Fig. 8(a) scans the objective near the single-pole maximum; Fig. 4(b) reads five detuned designs.
Use rfx `4c7bbf2`, JAX 0.10.2, NumPy 2.4.6, SciPy and Matplotlib with float32 fields and a CUDA GPU.
See [the rfx environment](../../environments/rfx.md).
The original 80-update optimization used an NVIDIA H200. The recorded estimate was 12 GiB GPU memory,
4 CPU cores, 24 GiB host RAM and 20 GiB disk; measured total wall time was not recorded in the available files.

The optimization can perform its own reference acquisition. From the repository root:

```sh
export PYTHONPATH="$PWD/software/rfx-design"
export REPRO_RFX_CHECKOUT=software/rfx-design
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python sim/filter_one_pole/r23_dl1.py --out runs/one-pole
```

No scheduler variables are required by this direct entry point. It first checks that a checkpointed nonmultiple
step count returns the same samples as a direct run, acquires a long start-design reference, identifies the mode,
fixes the three target frequencies and step sizes, and runs the short and long optimization.
The attempted extrapolated optimization may reject its first gradient; that is a reported outcome, not a replacement
for the two direct-DFT comparisons. It also evaluates the final designs on refined meshes.

The command writes `qualification.json`, `qualification.npz`, `frozen.json`, the two iteration CSVs, per-iteration
reference JSON/NPZ files and final-design reference files. `r23_dl1_collect.py` collects an original packaged run
and expects its original directory layout, so it is not necessary for inspecting the direct outputs.
`r21_dl1.py` is an earlier optimization and is not the source of the 3–71 % comparison.

| Argument | Meaning and expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--out` | New directory of optimization iterates and reference records | Current command | Current companion scripts | `runs/one-pole` |
| `--qualification` | Optional reusable long start-design acquisition; `qualification.json` and `.npz` | Previous `r23_dl1.py` execution | Same mesh, rfx and parameters | `runs/one-pole` |
| `PYTHONPATH`, `REPRO_RFX_CHECKOUT` | Installed rfx and source of geometry helpers | External checkout | `4c7bbf2` | `software/rfx-design` |
| `--source` in `r24c_replay.py` | Completed optimization with per-iteration design files and fixed target frequencies | First command | Same source | `runs/one-pole` |
| `--source` in `r24c_measure.py` | Detuning replay samples and metadata | `r24c_replay.py` | Same source | `runs/detuning-records` |
| `--onepole-scan-input-1` | Local log directory, used only to name output metadata | Create before running scan | Not applicable | `runs/logs` |
| `--r24c-report-record-1` | Original detuning analysis directory | `r24c_measure.py`; original report layout required | Same source | `runs/detuning` |

The detuning sequence is:

```sh
export PYTHONPATH="$PWD/software/rfx-design"
export REPRO_RFX_CHECKOUT=software/rfx-design
python sim/filter_one_pole/r24c_replay.py --source runs/one-pole --out runs/detuning-records
python sim/filter_one_pole/r24c_measure.py --source runs/detuning-records --out runs/detuning
```

Compare the per-frequency rows with `data/detuning_per_bin.csv`. The original five selected iterations and bins
must be the same; a different optimizer path is a different comparison. The objective-gradient comparison is now
also distributed as `data/optimization/gradient_comparisons.csv`: retain iterations where `qualifies=True`,
meaning the reference norm exceeds ten percent of its initial value. The reference duration is 16 decay times.
Its minimum and maximum are checked in `tables/text_values.py`. The final designs correspond to
`data/dl2_final_designs.csv`. Compare their target detuning in modal half-widths, not absolute cross-mesh frequency.
Use the printed precision for those statements; a changed iteration path should be reported rather than overwritten.

`onepole_scan.py` additionally requires `R39_ROOT`, pointing to the original prepared scan root containing the
fixed reference design and bins. Its preparation is not distributed as a complete standalone step, so exact
regeneration of `data/onepole_scan_round39.csv` from a clean clone is incomplete. `d_smoke.py` checks scene setup;
it does not produce a paper comparison. Its `--dry-run` and reduced step tests are nonphysical setup checks.

`r23_dl1.py` sets 80 updates, initial/final Adam rates 0.002/0.0002, epsilon bounds 1–10,
16 design blocks, and the 0.5,0.25,1/6 mm mesh family. `r23_dl1_common.py` supplies the step sizes in half-widths.
The short duration is fixed at two start-design decay times; the longer comparison is 6.6 start-design decay times,
not a newly adjusted duration at each iterate. Later adaptive-duration studies are in `n6_stop_rule/` and `single_pole/`.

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
