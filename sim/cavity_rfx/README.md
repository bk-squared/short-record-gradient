# PEC cavity and forward-mode sensitivities

Figs. 4 and 7 and Tables I and III use the wire-coupled PEC cavity. The two loaded Q values are about 2607 and 5025.
This folder contains the acquisition, port reconstruction, pole identification and finite-duration analysis.
Use rfx `fdcbad7`, JAX 0.10.2, NumPy 2.4.6 and SciPy; see [the rfx environment](../../environments/rfx.md).
Fields and tangents use float32; host fitting and DFT reduction use NumPy arithmetic. A CUDA GPU is required
by the full acquisition. Hardware model and total wall time of the full original run were not recorded in the
available local job files. Stored per-record times are present in the H-table JSONs, but are not end-to-end times.

From the repository root, after installing rfx from `software/rfx-cavity`:

```sh
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python sim/cavity_rfx/h_run.py --boards 2 --out runs/cavity --product-max-tau 0.5 --rfx-checkout software/rfx-cavity
python sim/cavity_rfx/h_analyse.py --boards 2 --source runs/cavity --out runs/cavity-analysis --rfx-checkout software/rfx-cavity
```

The first command selects the weakly coupled cavity, identifies its mode on a 48 ns pilot, fixes the frequency grid,
measures the repeat-run floor, acquires a 16-decay-time reference and the finite-duration responses, and attempts
extrapolation through half a decay time. It already invokes an analysis within its own output root.
The second command explicitly re-reads those records and writes a separate analysis. Neither requires scheduler variables.
To acquire both cavities, change `--boards 2` to `--boards 1 2` in both commands.

The first step writes `h_run.json`, `board_2/plan.json`, `bins_hz.txt`, `bins.json`, `floor.json`,
`reference.npz`, `reference.json`, and per-duration `record_*.npz` / `product_*.json` outputs.
The reduction writes `board_2/h_tables.json` and `board_2_collected.json` under its output root.
The former corresponds to `data/H_board2_h_tables.json`. Compare the direct-DFT error at global frequency index 60,
not the minimum ratio over frequencies. The independently identified resonance lies at that index.
The figures reconstruct the acquisition grid from `data/cavity_bins_{1,2}.json` and select by frequency distance.
For the cavity error-to-estimate ratios, compare to 0.02 absolute ratio in the one-to-eight-decay-time range;
check that the repeat-run floor and reference difference remain below the reported truncation errors.

The historical board-1 correction is represented by the supplied analysis/status code, described below.
The D1 CSV generator and its small numerical inputs are now supplied and checked byte for byte. The corrected pencil comparison of Section VI-D
is [the extrapolation study](../extrapolation/README.md), not the predecessor CSV.

The `e1_*`, `e2_*` and `e4_*` modules provide scene construction, plain and completed DFTs and tangent reconstruction;
`h_smoke.py` profiles scene construction. A CPU smoke run shortens the pulse and record and is not a paper comparison.
`g1_other_modes.py` reads both cavity references and the dielectric-Q cavity acquisitions to reduce TM210/TM120;
its additional path arguments are described below. `t_stage2.py` reads previously acquired records and their references.

| Argument | Meaning | Expected artifact | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--rfx-checkout` | External source used by scene helpers | Public rfx checkout | External checkout | `fdcbad7` | `software/rfx-cavity` |
| `--out` | Acquisition or analysis destination | New directory | Current command | Current companion scripts | `runs/cavity` |
| `--source` | Read-only acquisition directory | `h_run.json` and `board_1` / `board_2` folders | `h_run.py` | Same acquisition | `runs/cavity` |
| `--boards` | Cavity cases; 1 is Q 2607, 2 is Q 5025 | One or both integers | User setting | rfx `fdcbad7` | `1 2` |
| `--product-max-tau` | Maximum duration for the solver's extrapolation path, in decay times | Number above zero and at most 0.5 | User setting | Current companion scripts | `0.5` |
| `--cpu-smoke` | Short nonphysical plumbing test | Flag | User setting | Same source | Omit for paper results |
| `--worker`, `--steps` | Internal child acquisition case and step count | Case number and integer | Parent acquisition | Same source | Do not set in the parent command |
| `--product-not-run` | Explicit missing extrapolation result with step count and reason | Two strings per occurrence | Existing acquisition status | Same source | Omit when all planned outputs exist |

The geometry is set in `e4_scene.py`: 24 x 23 x 10 mm, 0.5 mm cells, fill epsilon_r=2.2,
loss specified at 9.5 GHz, 50 ohm wire port at (6,7.5,0) mm and three field probes.
`h_run.py` selects wire lengths 1.0 and 0.5 mm, dielectric-Q inputs 4758.567 and 8402.165,
and the union of 5–25 ns and 0.1, 0.2, 0.5 decay times for completion.
The loaded Q and realized dielectric loss are measured outputs, not those dielectric-Q input values.

## D1 numerical reduction

The original per-simulation-time pole, residue and sensitivity JSONs are in `data/d1_inputs/`.
They are numerical reductions, not time-domain samples. On a copy of that directory:

```sh
cp -R data/d1_inputs runs/d1
python sim/cavity_rfx/d1_summarize.py --inputs runs/d1
cmp runs/d1/gradients_and_witness.csv data/d1_tm110_gradients.csv
```

Create `runs/` first. The five CSV calculations are the original reduction; report and working-note output was removed.
`tools/regenerate.py --check` performs this reduction in a temporary directory and checks every byte.
The board-1 analysis correction is already in `h_analyse.py`: `product_status` preserves explicitly unavailable
product results, `declaration_tables` writes all five tables, and `--source` separates acquisition and analysis.
For the historical board-1 input, the `--product-not-run` option takes the step count and the exact saved status string
as required by the script; a fresh acquisition must use its actual status. The original missing product calculation
was a memory refusal, not a fabricated numerical result.
The remaining historical D1 native replay loads a checksum-pinned diagnosis file containing private machine paths;
it cannot be sanitized while retaining that checksum. Raw response arrays are excluded.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `F_MAX_DECIMATION_HZ` | `4000000000.0` | [`e1_completion.py:22`](e1_completion.py#L22) |
| `SV_REL_RANK` | `1e-06` | [`e1_completion.py:23`](e1_completion.py#L23) |
| `UNIT_CIRCLE_TOL` | `1e-06` | [`e1_completion.py:24`](e1_completion.py#L24) |
| `PERIODS_DEFAULT` | `250.0` | [`e1_run.py:31`](e1_run.py#L31) |
| `(F_LO_HZ, F_STEP_HZ, N_FREQS)` | `(1500000000.0, 10000000.0, 201)` | [`e1_run.py:32`](e1_run.py#L32) |
| `W0_ACC_REL_BAR` | `1e-05` | [`e1_run.py:33`](e1_run.py#L33) |
| `W0_S11_BAR` | `1e-05` | [`e1_run.py:34`](e1_run.py#L34) |
| `PORT_IMPEDANCE_OHM` | `50.0` | [`e1_scene.py:22`](e1_scene.py#L22) |
| `TUTORIAL_NUM_PERIODS_EXPECTED` | `125` | [`e1_scene.py:23`](e1_scene.py#L23) |
| `FREQ_MAX_EXPECTED_HZ` | `4000000000.0` | [`e1_scene.py:24`](e1_scene.py#L24) |
| `DX_EXPECTED_M` | `0.002` | [`e1_scene.py:25`](e1_scene.py#L25) |
| `MM` | `0.001` | [`e1_scene.py:27`](e1_scene.py#L27) |
| `H_REL` | `0.0001` | [`e2_gradient.py:22`](e2_gradient.py#L22) |
| `H_DIVISOR` | `4.0` | [`e2_gradient.py:24`](e2_gradient.py#L24) |
| `W0P_BAR` | `1e-05` | [`e2_run.py:32`](e2_run.py#L32) |
| `NYQUIST_GUARD` | `0.9` | [`e3_completion_jax.py:28`](e3_completion_jax.py#L28) |
| `INERT_LAMBDA` | `0.5` | [`e3_completion_jax.py:31`](e3_completion_jax.py#L31) |
| `DFT_BLOCK` | `1024` | [`e3_completion_jax.py:33`](e3_completion_jax.py#L33) |
| `K_PAD` | `8` | [`e4_method.py:27`](e4_method.py#L27) |
| `TAU_S_RESIDUE_FRACTION` | `0.001` | [`e4_method.py:30`](e4_method.py#L30) |
| `LADDER_TAU_S` | `(0.1, 0.2, 0.5, 1.0, 2.0)` | [`e4_method.py:32`](e4_method.py#L32) |
| `LADDER_FLOOR_S` | `3e-09` | [`e4_method.py:33`](e4_method.py#L33) |
| `W0_ACC_REL_BAR` | `1e-05` | [`e4_run.py:34`](e4_run.py#L34) |
| `W0_S11_BAR` | `1e-05` | [`e4_run.py:35`](e4_run.py#L35) |
| `W0P_BAR` | `1e-05` | [`e4_run.py:36`](e4_run.py#L36) |
| `MM` | `0.001` | [`e4_scene.py:30`](e4_scene.py#L30) |
| `EPS_R_FILL` | `2.2` | [`e4_scene.py:35`](e4_scene.py#L35) |
| `F_LOSS_HZ` | `9500000000.0` | [`e4_scene.py:36`](e4_scene.py#L36) |
| `Q_D_BOARDS` | `(300.0, 1000.0, 3000.0)` | [`e4_scene.py:37`](e4_scene.py#L37) |
| `RECORD_TAU_D` | `8.0` | [`e4_scene.py:38`](e4_scene.py#L38) |
| `PORT_IMPEDANCE_OHM` | `50.0` | [`e4_scene.py:41`](e4_scene.py#L41) |
| `(F_LO_HZ, F_STEP_HZ, N_FREQS)` | `(5500000000.0, 20000000.0, 251)` | [`e4_scene.py:42`](e4_scene.py#L42) |
| `BAND_HZ` | `(5500000000.0, 10500000000.0)` | [`e4_scene.py:43`](e4_scene.py#L43) |
| `TM_MODES` | `((1, 1), (2, 1), (1, 2))` | [`e4_scene.py:44`](e4_scene.py#L44) |
| `FREQ_MAX_HZ` | `12000000000.0` | [`e4_scene.py:47`](e4_scene.py#L47) |
| `PULSE_F0_HZ` | `8000000000.0` | [`e4_scene.py:48`](e4_scene.py#L48) |
| `PULSE_CUTOFF` | `4.5` | [`e4_scene.py:50`](e4_scene.py#L50) |
| `QEXT2` | `70543.0` | [`h_run.py:31`](h_run.py#L31) |
| `F2` | `6084571660.081446` | [`h_run.py:32`](h_run.py#L32) |
| `COMPLETED_ABSOLUTE_NS` | `(5, 7.5, 10, 12.5, 15, 20, 25)` | [`h_run.py:36`](h_run.py#L36) |
| `COMPLETED_RELATIVE_TAU` | `(0.1, 0.2, 0.5)` | [`h_run.py:37`](h_run.py#L37) |
| `BAND` | `(5000000000.0, 10500000000.0)` | [`h_smoke.py:36`](h_smoke.py#L36) |
| `TARGET_BAND` | `(5500000000.0, 7000000000.0)` | [`h_smoke.py:37`](h_smoke.py#L37) |
| `APPLICABLE_EG` | `0.0001` | [`rg_common.py:24`](rg_common.py#L24) |
| `SOURCE_OFF_TOL` | `1e-06` | [`rg_common.py:25`](rg_common.py#L25) |
| `(RHO_LO, RHO_HI, RG_A_FRAC)` | `(0.5, 10.0, 0.8)` | [`rg_common.py:26`](rg_common.py#L26) |
| `(RG_B_EG, RG_B_BAR, RG_B_FRAC)` | `(0.001, 0.01, 0.8)` | [`rg_common.py:27`](rg_common.py#L27) |
| `K_PAD` | `8` | [`rg_common.py:28`](rg_common.py#L28) |
| `RUNGS` | `(1, 1.5, 2, 3, 4, 5, 6, 7, 8)` | [`t_stage2.py:16`](t_stage2.py#L16) |
