# Differentiated extrapolation, coupling and robustness

Section VI-C varies the identification settings and adds noise. Section VI-D compares the derivative through the
matrix pencil with the derivative of a fitted exponential model at five wire depths. The corrected pencil results are
`data/coupling/n11_cells.csv`, rows with `route=pencil`; the input reduction is `data/sources/n11_numeric.json`.
`data/round36_pencilad/arm_a.csv` is superseded and is not the result to compare with Section VI-D.

Use JAX and jaxlib 0.10.2, NumPy 2.4.6 and SciPy in [the rfx analysis environment](../../environments/rfx.md).
Acquisition uses float32 rfx `fdcbad7`; the later pole analysis uses a separate CPU float64 identification build.
The later identification is public rfx `b56d5abaa7`; the earlier extrapolation implementation uses `f5271ac350`. The pencil source also loads a checksum-pinned `diagnose.py` that contains private machine paths.
It cannot be rewritten while preserving its checksum, so that historical route remains unavailable.
The analysis commands below describe the numerical stages and expected inputs, not an end-to-end validated chain.
The distributed numerical checks are complete without these dependencies:

```sh
python tables/coupling_five_wires.py
python tables/pencil_values.py
python tables/text_values.py
```

Run from the repository root. These commands write standard output only. The pencil check compares all six corrected
cells with the numerical transcription (including 0.326 % at 25 ns) and fails on a discrepancy.

The numerical stages are: acquire cavity samples and tangents; identify the long-reference pole and DFT; vary the
identification setting on each retained prefix; compare the fitted and pencil derivatives; independently perturb the
samples along the saved tangent; and reduce the per-depth cells. The following sample acquisition is available:

```sh
python sim/cavity_rfx/h_run.py --boards 1 2 --out runs/cavity --product-max-tau 0.5 --rfx-checkout software/rfx-cavity
```

For the robustness analysis, `n3_arms.py --phase comparator` runs the nominal comparison;
`--phase arms` runs one-setting changes and noise seeds; `--phase reference` re-identifies the long reference.
The input is the prepared robustness directory, not the H-table JSON. Use `runs/cavity/board_2` from the acquisition above: it contains `plan.json`, `reference.npz`,
`record_275777.npz` and `bins_hz.txt`. These are written by `h_run.py`; there is no additional synthetic manifest.
The stored comparator is now supplied beside `n3_arms.py`. `direct_reference.npz` is written by that analysis.
The additional supervised process requires measured memory receipts; it is distinct from the direct sweep.
`n3_rung.py` performs individual settings and lengths and additionally requires the original memory-planning and
comparison JSONs. `n3_reference.py` performs the reference identification in a separate process.
`n11_study.py` performs a comparison, acquires a depth case, or evaluates perturbed responses.
`n11_readings.py` reduces those outputs to cells. No missing-input placeholder should be treated as a successful run.

## Direct robustness chain

In the CPU float64 environment, with public rfx `f5271ac350` on PYTHONPATH:

```sh
export JOB_ID=local
export PYTHONPATH="$PWD/software/rfx-extrapolation"
export N9_IDENT_PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
python sim/extrapolation/n3_arms.py --n3-arms-rfx-sha f5271ac350 --n3-reference-ident-sha b56d5abaa7 --data runs/cavity/board_2 --out runs/robustness --phase comparator
python sim/extrapolation/n3_arms.py --n3-arms-rfx-sha f5271ac350 --n3-reference-ident-sha b56d5abaa7 --data runs/cavity/board_2 --out runs/robustness --phase arms
python sim/extrapolation/n3_arms.py --n3-arms-rfx-sha f5271ac350 --n3-reference-ident-sha b56d5abaa7 --data runs/cavity/board_2 --out runs/robustness --phase reference
```

The parent `n3_arms.py` comparator and varied-setting stages use the earlier `f5271ac350`
extrapolation implementation. The reference stage launches a separate worker selected by
`N9_IDENT_PYTHONPATH`: public rfx `b56d5abaa7`, CPU float64. The explicit
`--n3-reference-ident-sha` records that worker revision and is forwarded to it.

The comparator must pass before varied settings are run. The direct runner creates its own reference DFT.
`n3_analyse.py` reduces the supervised per-simulation-time results; it needs `--comparison-node` to name the
machine whose cross-machine comparison is required, and its `--stored`, `--per-rung`, `--nodes`, `--out` paths.
`n3_long_prediction.py` is the original memory planner; its five relocated path-prefix arguments and
`--n3-memory-probe-record` identify actual measured receipts, not estimated successful runs.
`n3_memory_probe.py` supplies the original measurement stage. It accepts `--data` (the board-2 acquisition),
`--results` (the direct robustness outputs), `--steps 27578` or `55156`, `--out` (one measurement directory),
and `--analysis-revision` (the clean companion revision). It runs on Linux, reads N9_IDENT_PYTHONPATH,
MEMORY_LIMIT and the original execution-label environment key, and retains actual RSS measurements.
Its analytical `--estimate` mode does not require native data paths.
No full historical supervised sequence is claimed without the original guarded receipts and native samples.


## Pole pairing

The nominal reduced pencil eigenvalues are first filtered for finite, nonzero and admissible values.
`n11_rn.nominal_indices` maps their logarithms to the independently identified nominal poles by a
minimum-total-distance one-to-one assignment (`linear_sum_assignment`), and requires the retained counts to agree.
The finite-difference check does not reuse eigenvalue-array indices after a new eigendecomposition.
Each retained nominal eigenvalue has an open disk whose radius is limited by the distances to the other nominal
eigenvalues; `n11_rn.match_disks` requires exactly one finite nonzero perturbed eigenvalue in each disk.
It also requires the real part of the perturbed-to-nominal eigenvalue ratio to exceed 0.5. No candidate or more than
one candidate causes the comparison to be marked not formed. An ambiguous pairing is never resolved by array order.

The full re-identification comparison in `n11_routes.perturbed_step` additionally checks the retained pole count.
When it changes between nominal, plus and minus records, that central difference is undefined for the derivative
comparison. This is distinct from the nearest-partner lists in `pf_primal_diag.py`, which are diagnostics, allow
reuse and do not establish a differentiable pairing. Keep the nominal model order and selected poles fixed when
evaluating the derivative. The fitted-model derivative with probes does not differentiate an eigenvalue call.

## Inputs to the analysis

Every path below is relative to the working directory of its command. A missing preparation step is stated explicitly.
The two predecessor folders must remain present because these scripts import their functions.

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--rfx-checkout` | rfx cavity source and scene helpers | External checkout | `fdcbad7` | `software/rfx-cavity` |
| `--data` of `n3_arms.py` | Acquired board-2 samples, plan and frequency grid | `h_run.py`; reference DFT written by `n3_arms.py` | Original acquisition plus later identification | `runs/robustness-inputs` |
| `--out` | New per-setting or per-depth results | Current analysis stage | Current companion scripts | `runs/extrapolation` |
| `--n3-arms-rfx-sha` | Revision of the pole-fitting rfx source | External checkout | `f5271ac350` | `f5271ac350` |
| `--n3-reference-ident-sha`, `--n3-rung-ident-sha` | Revision of the independent identification source | External checkout | `b56d5abaa7` | `b56d5abaa7` |
| `--n3-rung-input-1` | Local log directory | Create before launching | Not applicable | `runs/logs` |
| `--n3-rung-input-2` | Prepared robustness data | Missing preparation step | Same as `--data` | `runs/robustness-inputs` |
| `--n3-rung-input-3` | Stored per-length nominal comparison | Original comparison analysis | Same identification source | `runs/reference-analysis.json` |
| `--n3-rung-input-4` | Output root | Current per-length command | Current scripts | `runs/robustness` |
| `--n3-rung-input-5` | Successful nominal comparison JSON | `n3_rung.py gate` with complete inputs | Same source | `runs/robustness-comparison.json` |
| `--n3-rung-input-6` | Per-setting memory and duration plan | Supplied `n3_long_prediction.py` using actual memory measurements | Same source | `runs/robustness-plan.json` |
| `--n11-study-input-1`, `--n11-comparator-input-1`, `--pf-primal-diag-input-1` | Original nominal comparison metadata and NPZs | Original analysis; complete input not distributed | Same later identification | `runs/reference-analysis` |
| `--n11-study-input-2`, `--n11-comparator-input-3` | Reduced robustness results with per-prefix settings | Robustness analysis | Same later identification | `runs/robustness-results` |
| `--n11-study-input-3` | Matched-pole finite-difference reference results | `n11_rn.py` | Same pencil source | `runs/pencil-reference` |
| `--n11-comparator-input-2` | Wire-depth acquisition and analysis root | `native_stops/n8_run.py`, `n8_analyse.py` | rfx `fdcbad7` plus later identification | `runs/depths` |
| `--n11-comparator-input-4`, `--n11-fd-check-input-1`, `--n11-rn-input-1`, `--pf-primal-diag-input-2` | Destination for comparisons and diagnostics | Current command | Current scripts | `runs/pencil-check` |
| `--record-dir` in `n11_readings.py` | One named record and its results, repeated for depths | `n11_study.py record` | Same source | `d0.5=runs/depth-0.5` |
| `--pe-dir` | Results of the perturbed-response calculation | `n11_study.py pe` | Same source | `runs/perturbed` |
| `--n8-root` | Analysed wire-depth references | `n8_analyse.py` | Same source | `runs/depths` |
| `--inputs` of the pencil checks | Original input manifest, raw records and comparison metadata | Preparation not distributed | Same source | `runs/pencil-inputs` |
| `--round36`, `--round35` | Earlier numerical CSVs used only for comparison | Distributed data | Superseded implementation | `data/round36_pencilad/arm_a.csv`, `data/round35_extrapfd/arm_x.csv` |
| `--root` | Root of acquired cavity and depth directories | Acquisition stages | Same source | `runs` |
| `--rn-reference` | Matched-pole reference calculation | `n11_rn.py` | Same source | `runs/pencil-reference` |
| `--stored` | Original nominal comparison metadata | Original analysis, not the public cell CSV | Preparation not distributed | `runs/reference-analysis` |
| `--n3-results` | Robustness results | Robustness analysis | Same source | `runs/robustness-results` |

For a local process the diagnostic scripts read `JOB_ID=local`, `COMPUTE_NODE=local` and
`N11_HISTORY_HOME` (the root of imported predecessor inputs). `n11_rn.py` also requires
`N11_RN_FORM=amended`; its alternative `as_written_sfun` evaluates the earlier formula.
`N11_RN_STEP_DIVISORS` controls the perturbation sequence; use the original input's values rather than guessing.
The supervised robustness runner also reads `MEMORY_CLASS` and `MEMORY_LIMIT` and checks for a 192 GiB memory
allocation. Those variables describe actual resources; changing their strings cannot make a smaller machine valid.
A complete local command for that supervised path cannot yet be given without its original measured planning receipts.

The default settings in `n3_arms.py` are five channels, relative singular-value threshold 1e-6,
pencil parameter 0.33, four samples per highest-frequency period and window start at T/2.
The noise study adds white noise to each channel, scaled by its RMS in the fitting window; the saved tangent
is noise-free. Five seeds are used at each SNR. `data/extrapolation/settings.csv` retains the per-setting,
per-prefix numerical results and `levels.csv` the noise summaries. Read the `rungs` JSON column for the exact
sample times, error, model order and acceptance outcome. The `pole_accuracy` JSON column also retains the nearest-pole
frequency discrepancy in modal half-widths (`df`) and relative decay-rate discrepancy (`da`);
`window_error_comparison` retains window-check error divided by true sensitivity error. Their reduction to text is in `tables/text_values.py`.
The compact summary does not retain every original per-pole frequency/decay comparison or the below-noise-threshold sweep.

Original hardware and wall time: the direct pencil check records Python 3.11.2, JAX/jaxlib 0.10.2 and NumPy 2.4.6
on CPU, but its processor model and total time were not recorded. The larger robustness identifications requested
192 GiB host RAM; their end-to-end wall time is not recorded here. A solver rerun must be followed by the numerical
and pole-count checks, not just a successful process exit. Compare the corrected cell percentages at their printed
precision and compare `e_lin` using the same retained-count condition.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `TIE_RATIO` | `1.1` | [`n11_readings.py:22`](n11_readings.py#L22) |
| `STEPS` | `(5246, 7868, 10491, 13113, 15736, 20981, 26226, 27578, 55156)` | [`n11_study.py:29`](n11_study.py#L29) |
| `BASEBAND_HZ` | `400000000.0` | [`n3_reference.py:20`](n3_reference.py#L20) |
| `LONG_STEPS` | `137889` | [`n3_rung.py:29`](n3_rung.py#L29) |
| `GATE_STEPS` | `27578` | [`n3_rung.py:30`](n3_rung.py#L30) |
| `STEPS` | `5246` | [`pf_primal_diag.py:21`](pf_primal_diag.py#L21) |
