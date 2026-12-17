# Cavity sensitivities on refined meshes

Section VIII-C compares TM110 on 0.5,0.25,0.125 mm cells and TM210/TM120 on 0.5,0.25 mm cells.
Their measured-to-estimated error ranges are 0.998–1.004 and 0.997–1.006, respectively.
The distributed summaries are `data/n9_three_mesh/fig_n9_three_mesh_tm110.json` and
`fig_n9_step3_two_mesh.json`. The smallest higher-mode mesh is not part of the reported comparison.

Acquisition uses rfx `fdcbad7`, JAX 0.10.2 and float32 on a GPU. Identification uses a separate CPU float64
rfx `b56d5abaa7`, NumPy 2.4.6 and SciPy. See [the rfx environments](../../environments/rfx.md).
The exact original GPU model and measured total wall time are not recorded in the available local job files.
The finest field and tangent arrays are substantially larger than the original 0.5 mm acquisition.

A local acquisition command, from the repository root, is:

```sh
export JOB_ID=local
export RFX_SOURCE_SHA=fdcbad700baeea99edefbf48a7af62006ca5c38e
export ACC_SOURCE_SHA=$(git rev-parse HEAD)
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python sim/n9_three_mesh/n9_run.py --dx-mm 0.5 --out runs/mesh-0.5 --n9-run-revision-1 "$ACC_SOURCE_SHA" --rfx-checkout software/rfx-cavity
```

`ACC_SOURCE_SHA` names the copied scene implementation: on a clean public clone it is the companion revision,
not an additional solver revision. Repeat with `--dx-mm 0.25` and `0.125` and distinct output folders.
The script records mesh metadata, reference samples and the ln-epsilon tangent. `--build-only` only builds the mesh;
`--smoke` shortens the response and does not produce the paper comparison.

`n9_analyse.py` then identifies poles in a separate interpreter selected by `N9_IDENT_PYTHONPATH`,
checks the reference and reduces the time sweep with the supplied channel floors. The higher-mode extra-probe analysis remains separate.


`diag_rank/` diagnoses the rank/noise limit. `noport/` removes port loading and reads field-update coefficients.
Those are distinct studies, not interchangeable ways to regenerate the summary.

| Argument | Expected artifact | Earlier writer | Required revision | Example relative path or value |
|---|---|---|---|---|
| `--out` | New acquisition or analysis directory | Current stage | Current scripts | `runs/mesh-0.5` |
| `--dx-mm` | Uniform cell size in mm | User setting | Same scene | `0.5` |
| `--n9-run-revision-1`, `--n9-analyse-revision-2`, `--noport-run-revision-1` | Companion scene revision, matching `ACC_SOURCE_SHA` | Clean public checkout | Current companion revision | Output of `git rev-parse HEAD` |
| `--n9-analyse-revision-1`, `--noport-run-revision-2` | CPU identification revision | Public rfx checkout | `b56d5abaa7` | `b56d5abaa7` |
| `--mesh-dir`, `--record-dir` | Mesh acquisition, raw reference/tangent and metadata | `n9_run.py` | rfx `fdcbad7` | `runs/mesh-0.5` |
| `--noise-dir`, `--n9-analyse-input-3` | Channel floors and rank tests | Supplied in `noise/` | Matching mesh | `sim/n9_three_mesh/noise/dx0p25` |
| `--fig-three-mesh-input-1`, `--fig-step3-two-mesh-input-1` | Root of original per-mesh analysis folders | `n9_analyse.py` | Same identification | `runs/mesh-analysis` |
| `--mesh-record-1`, `--mesh-record-2`, `--mesh-record-3` | Relative per-mesh analysis JSON names | `n9_analyse.py` | Same identification | `coarse/analysis.json`, `middle/analysis.json`, `fine/analysis.json` |
| `--centre2-step3-input-1`, `--centre2-step3-input-2` | Coarse and intermediate reference analyses | `n9_analyse.py` | Same identification | `runs/mesh-analysis/coarse.json`, `runs/mesh-analysis/middle.json` |
| `--centre2-step3-input-3`, `--centre2-step3-input-4`, `--centre2-step3-input-5` | Original labels of coarse, intermediate and fine extra-probe records | Acquisition metadata | Same source | Names in the corresponding metadata |
| `--centre2-step3-input-6` | Stored coarse-mode comparison | Original reference analysis | Same source | `runs/mesh-analysis/stored.json` |
| `--centre2-step3-input-7`, `--centre2-step3-input-8` | Existing intermediate analysis and fine mesh root | Original mesh analysis | Same source | `runs/mesh-analysis`, `runs/mesh-0.125` |
| `--centre2-step3-input-9`, `--centre2-step3-input-10` | Original and selected mesh acquisition roots | Acquisition | Same source | `runs/mesh-0.5`, `runs/mesh-0.125` |
| `--centre2-cause-input-1`, `--diag-rank-input-1`, `--real-noise-input-2` | Original analysis containing poles, rank and noise reference | Original analysis; full file not distributed | Same identification | `runs/mesh-analysis/stored.json` |

`N9_IDENT_PYTHONPATH` must select the separate `b56d5abaa7` checkout; `N9_PLAIN_PYTHONPATH` selects the acquisition
checkout for plain readout. A worker's `--worker-input` NPZ and `--worker-output` JSON are written by the parent analysis.
`--dt` is its sample interval in seconds and `--freq-max` its maximum excited frequency in hertz, read from acquisition metadata.
Original measured wall time for these worker calculations: not recorded.

The main cavity geometry and conductivity are set in `cavity_rfx/e4_scene.py` and `h_run.py`;
`n9_run.py` changes only the mesh and optional fourth probe. The figure-summary JSONs retain every sampled ratio,
so `tables/text_values.py` checks their ranges without any solver. A rerun must retain the same frequency-selection,
reference duration and floor rules; compare ratios at the printed three-decimal precision.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `FOUR` | `(0, 1, 2, 4)` | [`centre2_step3.py:33`](centre2_step3.py#L33) |
| `FIVE` | `(0, 1, 2, 4, 5)` | [`centre2_step3.py:34`](centre2_step3.py#L34) |
| `RUNGS` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0)` | [`centre2_step3.py:38`](centre2_step3.py#L38) |
| `IF_HZ` | `200000000.0` | [`n9_analyse.py:30`](n9_analyse.py#L30) |
| `BASEBAND_HZ` | `400000000.0` | [`n9_analyse.py:31`](n9_analyse.py#L31) |
| `WINDOWS` | `((2.0, 8.0), (3.0, 10.0))` | [`n9_analyse.py:32`](n9_analyse.py#L32) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. R2 and VIII-C

Compare the stored board first. Use the separate rfx b56d5a identification worker. Each new mesh uses two independent records and the two channel-floor files in its noise folder. The finest spacing uses scale four. The plotted TM110 comparison uses the three analysis files.

```sh
python tools/run_study.py --list 20
python tools/run_study.py 20
```

This stage uses rfx fdcbad7 on CPU, rfx fdcbad7 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 192 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (1). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n9_analyse.py` → `n9_run.py` → `fig_three_mesh.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `n9_three_mesh/fig_n9_three_mesh_tm110.json`. After a successful run in a disposable clone, `python tools/reduce_study.py 20 --out data` installs these files for the readers.

### VIII-C, TM210 and TM120

Freeze the higher-mode floors, validate the four-channel route and compare the two coarser meshes before acquiring the extra finest-mesh probe. Keep the noise-limited response outside the judged comparison.

```sh
python tools/run_study.py --list higher
python tools/run_study.py higher
```

This stage uses rfx b56d5a on CPU, rfx fdcbad7 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 192 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (20, 2). The first command displays the expanded sequence without starting a solver.

Order of operations follows `centre2_step3.py` → `fig_step3_two_mesh.py` → `n9_run.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `n9_three_mesh/fig_n9_step3_two_mesh.json`. After a successful run in a disposable clone, `python tools/reduce_study.py higher --out data` installs these files for the readers.
