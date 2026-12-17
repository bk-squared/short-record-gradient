# Circular dual-mode cavity scans

## Numeric settings in the supplied inputs


These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `KS` | `(1.0, 1.5, 2.0, 3.0, 6.6)` | [`r29_common.py:16`](r29_common.py#L16) |
| `S_LINE` | `2.1852` | [`r29_common.py:18`](r29_common.py#L18) |
| `U_MID` | `0.016` | [`r29_common.py:19`](r29_common.py#L19) |
| `WINDOW_S` | `(2.4e-08, 4.8e-08)` | [`r29_common.py:20`](r29_common.py#L20) |
| `F_PAIR` | `9400000000.0` | [`r29_common.py:21`](r29_common.py#L21) |
| `PAIR_HALF_WIDTH` | `50000000.0` | [`r29_common.py:22`](r29_common.py#L22) |
| `Z0` | `50.0` | [`r29_openems.py:24`](r29_openems.py#L24) |
| `C0` | `299792458.0` | [`r29_openems_scene.py:9`](r29_openems_scene.py#L9) |
| `EPS0` | `8.8541878128e-12` | [`r29_openems_scene.py:10`](r29_openems_scene.py#L10) |
| `EPS_FILL` | `2.2` | [`r29_openems_scene.py:11`](r29_openems_scene.py#L11) |
| `QD` | `4201.0825` | [`r29_openems_scene.py:12`](r29_openems_scene.py#L12) |
| `F_LOSS` | `9500000000.0` | [`r29_openems_scene.py:13`](r29_openems_scene.py#L13) |
| `BOX_MM` | `(24.0, 24.0, 10.0)` | [`r29_openems_scene.py:15`](r29_openems_scene.py#L15) |
| `DX_MM` | `0.5` | [`r29_openems_scene.py:16`](r29_openems_scene.py#L16) |
| `INSERT_MM` | `((8.0, 8.0, 2.0), (16.0, 16.0, 7.5))` | [`r29_openems_scene.py:17`](r29_openems_scene.py#L17) |
| `END_CRITERIA` | `1e-30` | [`r29_openems_scene.py:23`](r29_openems_scene.py#L23) |
| `C0` | `299792458.0` | [`r32_common.py:18`](r32_common.py#L18) |
| `EPS0` | `8.8541878128e-12` | [`r32_common.py:18`](r32_common.py#L18) |
| `EPS_FILL` | `2.2` | [`r32_common.py:19`](r32_common.py#L19) |
| `QD` | `4201.0825` | [`r32_common.py:19`](r32_common.py#L19) |
| `R_MM` | `12.0` | [`r32_common.py:20`](r32_common.py#L20) |
| `CENTRE_MM` | `(12.0, 12.0)` | [`r32_common.py:20`](r32_common.py#L20) |
| `H_MM` | `8.0` | [`r32_common.py:20`](r32_common.py#L20) |
| `DX_MM` | `0.5` | [`r32_common.py:20`](r32_common.py#L20) |
| `DOMAIN_MM` | `(24.0, 24.0, 8.0)` | [`r32_common.py:21`](r32_common.py#L21) |
| `INSERT_MM` | `((8.0, 8.0, 2.0), (16.0, 16.0, 6.0))` | [`r32_common.py:24`](r32_common.py#L24) |
| `FREQ_MAX` | `15000000000.0` | [`r32_common.py:29`](r32_common.py#L29) |
| `BAND_REL` | `0.03` | [`r32_common.py:30`](r32_common.py#L30) |
| `(U_QG2, U_QC, U_QL)` | `(0.0, 0.02, (0.008, 0.032))` | [`r32_common.py:31`](r32_common.py#L31) |
| `U_RANGE` | `(0.0, 0.1)` | [`r32_common.py:32`](r32_common.py#L32) |
| `(DA_LO, DA_HI, DA_MID, N_SCAN)` | `(0.7, 3.2, 1.5, 18)` | [`r32_common.py:33`](r32_common.py#L33) |
| `S_DFDS` | `(2.2, 2.21)` | [`r32_common.py:34`](r32_common.py#L34) |
| `ALPHA_PAIR` | `11300000.0` | [`r32_common.py:77`](r32_common.py#L77) |
| `FLOOR_REL` | `0.001` | [`r32_common.py:79`](r32_common.py#L79) |
| `Z0` | `50.0` | [`r32_meep.py:33`](r32_meep.py#L33) |
| `A_M` | `0.001` | [`r32_meep_scene.py:22`](r32_meep_scene.py#L22) |
| `SHAPE` | `(48, 48, 16)` | [`r32_meep_scene.py:25`](r32_meep_scene.py#L25) |
| `END_CRITERIA` | `1e-30` | [`r32_openems_scene.py:11`](r32_openems_scene.py#L11) |
| `Z0` | `50.0` | [`r32_rfx.py:25`](r32_rfx.py#L25) |
| `MM` | `0.001` | [`r32_rfx_scene.py:14`](r32_rfx_scene.py#L14) |
| `Z0` | `50.0` | [`round38_reread.py:15`](round38_reread.py#L15) |
| `KS` | `[1.0, 1.5, 2.0, 3.0, 6.6]` | [`round38_reread.py:15`](round38_reread.py#L15) |
| `KNEW` | `4.6` | [`round38_reread.py:15`](round38_reread.py#L15) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. 8, circular scan

Hold the qualified lines fixed. The rfx scan reads its line from `qualification_rfx.json`. The openEMS scan reads its line from `qualification_openems_qc.json`: the openEMS qualification whose QC and QL pass, with the resonance pair taken as the two strongest long-lived poles within 3 % of the reference frequency (`PAIR_RULE` in `r32_common.py`). `qualification_openems.json` is the first openEMS qualification; it stopped at QG2, where more than two poles were found, and holds no line. Acquire all 18 Meep records. The scan stores each point in form C; `r32_meep_scan_forms.py` rebuilds form C from the saved currents and voltages, requires it to reproduce the stored point within 1e-9, and also analyses form A, the uncorrected record, for the ratio of the two forms. The extra 4.6 decay-time sample comes from the native records before spline interpolation.

The Meep gates (`r32_meep.py --mode m_gates`) begin with the official Meep binary-grating adjoint tutorial as check M0. That tutorial is an external GPL example and is not distributed here, so by default M0 reads the receipt of the original tutorial run, `sim/meep_2d/inputs/tutorial.json`, as study 3 does. To run the tutorial yourself, add `--tutorial <file>` with the Meep example named in the [Meep cavity guide](../meep_2d/README.md#tutorial-and-adjoint-input-generators).

```sh
python tools/run_study.py --list 13
python tools/run_study.py 13
```

This stage uses rfx 4c7bbf2 on GPU, openEMS 0.37.0 and CSXCAD 0.7.0 on CPU, Meep 1.34.0 on CPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `r32_rfx.py` → `r32_openems.py` → `r32_meep.py` → `r32_meep_scan_forms.py` → `r32_tables.py` → `round38_reread.py` → `round38_optimum.py` → `reduce_study.py`.

A rerun from a clean clone on the lab cluster (rfx on one RTX PRO 4000 GPU, openEMS and Meep on CPU) reproduced every stored point's S21 from its own record, within 1.8e-15 relative for rfx and 8.6e-15 for openEMS, and exactly for Meep. Its tables agree with the distributed ones within 1.1e-10 relative (`two_pole_circ_scan.csv`) and 3.9e-8 (`two_pole_circ_optimum.csv`); `tools/regenerate.py --check` compares these two by value and prints the difference.

The projected files under `runs/reduced/data/` are `two_pole_circ_scan.csv`, `two_pole_circ_optimum.csv`, `two_pole_circ_optimum_4p6tau.json`. After a successful run in a disposable clone, `python tools/reduce_study.py 13 --out data` installs these files for the readers.
