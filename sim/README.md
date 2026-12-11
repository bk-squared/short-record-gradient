# Simulation inputs

Run a solver entry point from its own directory. Install the matching solver first.
The supplied frozen figure/table data do not substitute for raw time records in a post-processing entry point.
Provide output directories explicitly; those directories hold regenerated records, not the frozen data.

| Folder | What it runs | Solver | Entry points and expected inputs |
|---|---|---|---|
| `common/` | Shared analytic estimates and CSV/JSON helpers. | none | Imported by post-processing scripts. |
| `cavity_rfx/` | Acquire the PEC cavity and analyse finite-record and extrapolated derivatives. | rfx fdcbad7 plus the included cavity implementation | h_run.py, h_analyse.py; board identifier, run lengths and an output directory. Post-processing expects regenerated voltage/current/field records. |
| `meep_2d/` | Acquire and complete the two-dimensional cavity monitor field. | Meep 1.34.0 | xm_round4.py, lm_round5.py, meep_round6.py, collect_round6.py; dielectric Q, finite-difference step, output records. |
| `patch_notch_rfx/` | Acquire patch and notch responses and the derivative law. | rfx 7ae9716 | g8_run.py, collect_g8.py; public rfx patch tutorial and notch cross-validation geometry, output records. |
| `openems/` | Acquire openEMS cavity and tutorial-patch references and central differences. | openEMS 0.37.0 / CSXCAD 0.7.0 | o2_openems.py --kind comparator, then --kind patch/1000/300 with --gate and --out; separately supplied openEMS and rfx checkouts. |
| `filter_one_pole/` | Run one-pole design loops, detuning replays and objective scans. | rfx 4c7bbf2 | r21_dl1.py, r23_dl1.py, onepole_scan.py; frozen qualification/design inputs and output paths; raw records are regenerated first. |
| `end_criteria/` | Measure domain-energy, port-signal and DFT stop criteria. | rfx fdcbad7; Meep 1.34.0 for the installed port-signal stop function | energy_stop.py, s11_gradient_curve.py, s11_analyse.py, s12_port_signal_stop.py, s13_fine.py, dft_stop.py; regenerated reference records, spectra and record directories. |
| `native_stops/` | Run native stop rules and same-count finite differences. | rfx fdcbad7 / 4c7bbf2; Meep 1.34.0; openEMS 0.37.0 | n1_case1_rfx.py, n1_case2_openems.py, n1_case3_meep.py, n1_cases45.py, n1_analyse.py, n1_combined.py; n8_run.py and n8_analyse.py for wire depths; case2_samecount.py and n1_case5_samecount.py for equal sample counts. |
| `extrapolation/` | Compare frozen, pencil and perturbed-response derivatives. | rfx fdcbad7 plus the included cavity implementation | n11_study.py, n11_routes.py, n11_reference.py, n11_readings.py; regenerated reference records, nine tested lengths, wire depth and channel selection. |
| `table1/` | Recompute cavity reference-length floors. | rfx fdcbad7 plus the included cavity implementation | recompute_b.py; regenerated raw H-board records and cavity references. |
| `meep_fd_adjoint/` | Compare finite-record adjoint and finite-difference derivatives. | Meep 1.34.0 | meep_fdadjoint.py; cavity and monitor parameters and an output directory. |
| `single_pole/` | Run the refined one-pole filter meshes and optimization loops. | rfx 4c7bbf2 | n10_scene.py, n10_arm.py, n10_stage2.py; qualification, mesh, design and reference records. |
| `two_pole_square/` | Run square two-pole design loops and formula predictions. | rfx 4c7bbf2 | r28_tp2_scene.py, r28_tp2_solve.py, r28_tp2_arm.py, r28_tp2_predictions.py; frozen qualification/bins, arm, mesh and output directories. |
| `two_pole_circular/` | Run circular two-pole scans with three solvers. | rfx 4c7bbf2; Meep 1.34.0; openEMS 0.37.0 | r32_rfx.py, r32_openems.py, r32_meep.py, r32_meep_scan_forms.py; cylinder raster, qualification, scan line and output paths; r32_tables.py and round38_optimum.py process regenerated records. |
| `twopole_model/` | Evaluate equal-pole closed-form shift and weight models. | NumPy / SciPy | n4b_mechanism.py, n4c_chebyshev.py, synthesis_designs.py (writes `data/twopole_model/synthesis_designs.csv`); closed-form parameters; no time-domain solver. |
| `twopole_square/` | Compare optimizer starts and step limits. | rfx 4c7bbf2 | n5_arm.py, n5_continue.py, n5_ends.py; qualification and regenerated loop checkpoints. |

## External source checkouts

The patch builder reads `python/Tutorials/Simple_Patch_Antenna.py` from `--openems-checkout` at commit `2000574e`.
It reads the build block at runtime and applies the original constructor and epsilon substitutions; the tutorial is not included.
The openEMS reference adapter also needs `--rfx-checkout` for the public cross-validation helper.
rfx scripts that load examples or tests require the matching rfx source checkout on their module search path.

## Public source and record inputs

Pass `--rfx-checkout` with a local checkout of the matching Section III (Runs and data) rfx version to scripts that load its examples or tests; this explicit location is shared with their child interpreters.
The checkout must contain `examples/tutorials/patch_antenna_demo.py`, `rfx/harminv.py`, and `tests/crossval/_openems_tutorial_gate.py` for the relevant entry point.
Generated record directories use a `record_root` field in location JSON files.
Scheduler metadata, when supplied, uses `JOB_ID`, `RESUME_MARK`, `CHECKPOINT_MARK`, `COMPUTE_NODE` and `--scheduler-json`; no scheduler service is invoked by these scripts.

For Table I, run `table1/recompute_b.py --inputs <boards> --scene-modules <this-repository>/sim/cavity_rfx --cavity-summary <summary.json> --rfx-checkout <public-rfx-checkout>`.
The local scene folder must contain the distributed `h_analyse.py`, `h_run.py`, `h_smoke.py`, `e4_scene.py`, `e4_run.py`, `e4_method.py`, `e2_run.py`, `e2_gradient.py`, `e1_scene.py`, `e1_run.py`, `e1_completion.py`, `e3_completion_jax.py` and `rg_common.py` modules.
The numerical DFT/comparison helpers are the included `end_criteria/s11_analyse.py` and `end_criteria/comparator.py` modules.
The board input folder contains `board_1/` and `board_2/` regenerated records, `plan.json`, `bins_hz.txt`, `reference.npz` and `SHA256SUMS`; the summary JSON supplies `reference.slowest_tau_s`.
No private source checkout or source archive is needed.

## Collectors and optional numerical diagnostics

The one-pole collectors are `filter_one_pole/analyze.py`, `collect.py` and `r23_dl1_collect.py`; `r23_dl1_invoke.py` starts the distributed solver entry point, and `r24c_measure.py`, `r24c_replay.py` and `r24c_report.py` perform the detuning replay and numeric reduction.
The optional one-pole diagnostics are `single_pole/n10_arm_measure.py`, `n10_forward_jit_check.py`, `n10_pole_split.py` and `n10_reidentify_figure_data.py`.
The openEMS numeric collector is `openems/o2_collect.py`.
The square two-pole auxiliary entry points are `two_pole_square/r28_tp2_mesh.py` and `r28_tp2_start.py`.
The circular Meep collector is `two_pole_circular/r32_meep_scan_read.py`.
The notch raw-record acquisition entry point is `end_criteria/s11_capture.py`.
Unused prose-report and source-packaging utilities are not distributed.

## Relocated input paths

Each input path below is a command-line argument without a machine-location default.
Supply these arguments to each separately launched entry point or worker that uses them.

| Script | Required relocated path arguments |
|---|---|
| `cavity_rfx/g1_other_modes.py` | `--g1-other-modes-input-1`, `--g1-other-modes-record-1`, `--g1-other-modes-record-2`, `--g1-other-modes-record-3` |
| `end_criteria/s11_analyse.py` | `--s11-analyse-input-1`, `--s11-analyse-record-1`, `--s11-analyse-record-2` |
| `end_criteria/s12_port_signal_stop.py` | `--s12-port-signal-stop-record-1` |
| `extrapolation/n11_comparator.py` | `--n11-comparator-input-1`, `--n11-comparator-input-2`, `--n11-comparator-input-3`, `--n11-comparator-input-4` |
| `extrapolation/n11_fd_check.py` | `--n11-fd-check-input-1` |
| `extrapolation/n11_rn.py` | `--n11-rn-input-1` |
| `extrapolation/n11_study.py` | `--n11-study-input-1`, `--n11-study-input-2`, `--n11-study-input-3` |
| `extrapolation/n3_arms.py` | `--n3-arms-rfx-sha` |
| `extrapolation/n3_reference.py` | `--n3-reference-ident-sha` |
| `extrapolation/n3_rung.py` | `--n3-rung-input-1`, `--n3-rung-input-2`, `--n3-rung-input-3`, `--n3-rung-input-4`, `--n3-rung-input-5`, `--n3-rung-input-6`, `--n3-rung-ident-sha` |
| `extrapolation/pf_primal_diag.py` | `--pf-primal-diag-input-1`, `--pf-primal-diag-input-2` |
| `filter_one_pole/onepole_scan.py` | `--onepole-scan-input-1` |
| `filter_one_pole/r24c_report.py` | `--r24c-report-record-1` |
| `meep_2d/collect_round6.py` | `--collect-round6-record-1`, `--collect-round6-record-2` |
| `native_stops/n1_cases45.py` | `--n1-cases45-board-summary` |
| `native_stops/n1_combined.py` | `--n1-combined-cases45`, `--n1-combined-fine`, `--n1-combined-w-root` |
| `native_stops/n8_analyse.py` | `--n8-analyse-input-1` |
| `native_stops/n8_run.py` | `--n8-run-scene-sha` |
| `single_pole/n10_arm.py` | `--n10-arm-input-1` |
| `single_pole/n10_arm_identify.py` | `--n10-arm-identify-input-1`, `--n10-arm-identify-input-2` |
| `single_pole/n10_identify.py` | `--n10-identify-input-1`, `--n10-identify-input-2`, `--n10-identify-input-3`, `--n10-identify-current-commit` |
| `single_pole/n10_qext.py` | `--n10-qext-input-1`, `--n10-qext-record-1`, `--n10-qext-record-2`, `--n10-qext-record-3`, `--n10-qext-record-4`, `--n10-qext-record-5`, `--n10-qext-record-6` |
| `table1/mm_round17.py` | `--mm-round17-record-1`, `--mm-round17-record-2`, `--mm-round17-record-3`, `--mm-round17-record-4` |
| `table1/mm_round18.py` | `--mm-round18-record-1`, `--mm-round18-record-2`, `--mm-round18-record-3` |
| `two_pole_circular/round38_reread.py` | `--round38-reread-input-1` |
| `twopole_square/n5_ends.py` | `--n5-ends-input-1`, `--n5-ends-input-2` |
