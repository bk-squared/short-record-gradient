# Single-pole mesh and fitted-maximum studies

The seven comparison times serve as controls for [study 37](../one_pole_dense/README.md), which gives the largest shifts in Sections VII-A and VIII-B.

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

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Sections VII-A and VIII-B, optimum on three meshes

Use both design and partial-SVD checkouts from inputs/sources.json. The pilot comparison uses the same saved samples for each route. A window or Q failure can lengthen the pilot. Forward and readout steps use the placement from the six-record comparator, then fit the second placement. The finest mesh adds two points at each of 1, 1.5 and 2 decay times. Keep failed rows visible when comparing Fig. R3. The 0.25 mm mesh also runs both optimizer arms.

```sh
python tools/run_study.py --list 10
python tools/run_study.py 10
```

This stage uses rfx 4c7bbf2 on GPU, rfx 4c7bbf2 on CPU, NumPy, SciPy and the plotting environment on CPU. The partial-SVD route uses rfx 321ef5. Plan for a CUDA GPU with 48 GiB of device memory. Allow 96 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `n10_prelim.py` → `compare_sources.py` → `n10_comparator.py` → `n10_cpu.py` → `n10_stage1.py` → `n10_stage2.py` → `n10_diagnosis.py` → `n10_pole_split.py` → `n10_arm.py` → `reduce_study.py`.

A rerun from a clean clone on the lab cluster, on one RTX PRO 4000 GPU, agreed with the distributed files as follows. The readouts of the three meshes agree within 1.4e-9 relative, the fits within 3e-7 and the diagnoses within 5e-8; arm A agrees within 3.4e-10. Arm B's optimizer path agrees within 1e-10 at iterations 0 and 10 and then departs: from iteration 20 on, x differs by up to 1.3e-4 half-widths (2.0e-5 at the end point) and J_full by up to 2.4e-5 relative. The cause was not isolated; the departure grows along the path, as small arithmetic differences do when an optimizer carries them from step to step. Fig. R3 and every printed value are unchanged: `tools/regenerate.py --check` on the rerun's files reports no mismatch.

The projected files under `runs/reduced/data/` are `supplementary/single_pole_meshes/0p5/readout.csv`, `supplementary/single_pole_meshes/0p5/fit.json`, `supplementary/single_pole_meshes/0p5/fit.csv`, `supplementary/single_pole_meshes/0p5/diagnosis.csv`, `supplementary/single_pole_meshes/0p25/readout.csv`, `supplementary/single_pole_meshes/0p25/fit.json`, `supplementary/single_pole_meshes/0p25/fit.csv`, `supplementary/single_pole_meshes/0p25/diagnosis.csv`, `supplementary/single_pole_meshes/0p167/readout.csv`, `supplementary/single_pole_meshes/0p167/fit.json`, `supplementary/single_pole_meshes/0p167/fit.csv`, `supplementary/single_pole_meshes/0p167/diagnosis.csv`, `supplementary/single_pole_meshes/0p167/refit.json`, `supplementary/single_pole_meshes/0p167/refit.csv`, `supplementary/single_pole_meshes/A.csv`, `supplementary/single_pole_meshes/B.csv`, `supplementary/single_pole_meshes/0p167/refinement.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 10 --out data` installs these files for the readers.
