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

| `n2_residue_term/` | Patch residue factors and tutorial record cuts | rfx 7ae9716; openEMS 0.37.0 | n2_rfx_patch.py, n2_openems_patch.py, n2_analyse.py, n2_stopstep.py; raw patch records, source waveform and public solver checkout inputs |
| `n6_stop_rule/` | Replay a pole-based stop and use it in the optimizer | rfx with the explicitly supplied identification revision | n6_replay.py, n6_measure.py, n6_partb.py, n6_partb_worker.py; eight raw records, optimizer qualification and previous checkpoint |
| `n7_ring/` | Ring comb, replica truncation and composite response | Meep 1.34.0; rfx identification | n7_meep.py, n7_analyse.py, n7b_meep.py, n7b_calibrate.py; native Meep records and an output root |
| `n12_alpha_from_record/` | Identify decay on each truncated record | rfx identification; NumPy / SciPy | n12_alpha.py, n12_records.py, n12_meep_recompute.py, fig_n12.py; six native records, frozen selections and comparator inputs |
| `n13_ad_differences/` | Compare AD to same-run differences and coefficient arithmetic | rfx fdcbad7; JAX | n13a_runner.py, n13a_analysis.py, n13a_coeffs.py, n13_k1_sweep.py; cavity scene modules, identification, records and explicit input manifests |
| `n13_differences/` | Finite-difference step stability on saved solver records | Meep 1.34.0; openEMS 0.37.0; rfx | n13_runs.py, n13_rows.py; raw solver records, figure-data and evidence configuration; --n13-rows-record-root holds regenerated reference metadata |
| `round36_pencilad/` | Earlier implementation of the derivative through the matrix pencil. Its pairing of poles is wrong in six cells; the corrected study is `extrapolation/`, which loads functions from this file | rfx revision supplied explicitly; JAX / SciPy | extrap_pencil_ad.py; raw records, diagnosis module and the result folder of `round35_extrapfd/` |
| `round35_extrapfd/` | Derivative from perturbed responses, used by the earlier implementation above and by `extrapolation/` as a comparison | rfx revision supplied explicitly; JAX | extrap_fd.py; --extrap-fd-record-root contains the external diagnosis module, raw input manifest and reference gradients |
| `numbers_recompute/` | Stored-number reductions and band checks | NumPy; rfx / JAX for B/B1 | a1.py–a11.py expose run(); common.py requires --common-record-root and --common-figure-data. recompute_b.py, recompute_b1pf.py and fig_b1pf_band.py take raw records and a solver source archive/checkout |
| `n9_three_mesh/` | Cavity acquisition, three-mesh TM110 and higher-mode analysis | rfx fdcbad7; explicit identification revision | n9_run.py, n9_analyse.py, centre2_step3.py, fig_three_mesh.py, fig_step3_two_mesh.py; native raw records and explicitly supplied mesh result directories |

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

## Additional relocated inputs

Input paths and pinned non-solver revision identifiers below have no machine-location default. Give imported helpers their arguments in the same invocation; worker processes need the same relocated inputs. Raw time records and external diagnosis inputs are regenerated or supplied separately.

| Script | Arguments |
|---|---|
| `n2_residue_term/n2_cause_check.py` | `--n2-cause-check-stored-reference`, `--n2-cause-check-input-2` |
| `n2_residue_term/n2_route_d.py` | `--n2-route-d-input-1`, `--n2-route-d-input-2`, `--n2-route-d-input-3` |
| `n2_residue_term/n2_stopstep.py` | `--n2-stopstep-input-1`, `--n2-stopstep-input-2` |
| `n6_stop_rule/n6_partb.py` | `--n6-partb-input-1` |
| `n6_stop_rule/n6_rule.py` | `--n6-rule-revision-1` |
| `n7_ring/n7_meep.py` | `--n7-meep-input-1`, `--n7-meep-input-2` |
| `n7_ring/n7b_meep.py` | `--n7b-meep-input-1`, `--n7b-meep-input-2` |
| `n13_ad_differences/n13_k1_diag.py` | `--n13-k1-diag-input-1` |
| `n13_ad_differences/n13_k1_sweep.py` | `--n13-k1-sweep-input-1` |
| `n13_ad_differences/n13a_coeffs.py` | `--n13a-coeffs-revision-1` |
| `n13_ad_differences/n13a_run.py` | `--n13a-run-revision-1`, `--n13a-run-input-2` |
| `n13_differences/n13_rows.py` | `--n13-rows-record-root` |
| `n13_differences/n13_runs.py` | `--n13-runs-input-1`, `--n13-runs-input-2`, `--n13-runs-input-3`, `--n13-runs-input-4`, `--n13-runs-input-5`, `--n13-runs-input-6` |
| `round36_pencilad/extrap_pencil_ad.py` | `--extrap-pencil-ad-output-root`, `--extrap-pencil-ad-rfx-checkout`, `--extrap-pencil-ad-predecessor-results` |
| `numbers_recompute/common.py` | `--common-record-root`, `--common-figure-data` |
| `numbers_recompute/recompute_b.py` | `--recompute-b-revision-1`, `--recompute-b-input-2`, `--recompute-b-revision-3` |
| `numbers_recompute/recompute_b1pf.py` | `--recompute-b1pf-revision-1`, `--recompute-b1pf-input-2` |
| `n9_three_mesh/centre2_step3.py` | `--centre2-step3-input-1`, `--centre2-step3-input-2`, `--centre2-step3-input-3`, `--centre2-step3-input-4`, `--centre2-step3-input-5`, `--centre2-step3-input-6`, `--centre2-step3-input-7`, `--centre2-step3-input-8`, `--centre2-step3-input-9`, `--centre2-step3-input-10` |
| `n9_three_mesh/diag_rank/centre2_cause.py` | `--centre2-cause-input-1` |
| `n9_three_mesh/diag_rank/diag_rank.py` | `--diag-rank-input-1` |
| `n9_three_mesh/diag_rank/real_noise.py` | `--real-noise-input-1`, `--real-noise-input-2` |
| `n9_three_mesh/n9_analyse.py` | `--n9-analyse-revision-1`, `--n9-analyse-revision-2`, `--n9-analyse-input-3` |
| `n9_three_mesh/n9_run.py` | `--n9-run-revision-1` |
| `n9_three_mesh/noport/noport_run.py` | `--noport-run-revision-1`, `--noport-run-revision-2` |
| `round35_extrapfd/extrap_fd.py` | `--extrap-fd-output-root`, `--extrap-fd-rfx-checkout`, `--extrap-fd-record-root`, `--extrap-fd-revision-4` |
| `numbers_recompute/fig_b1pf_band.py` | `--fig-b1pf-band-input-1` |
| `n9_three_mesh/fig_step3_two_mesh.py` | `--fig-step3-two-mesh-input-1`, `--mesh-record-1`, `--mesh-record-2` |
| `n9_three_mesh/fig_three_mesh.py` | `--fig-three-mesh-input-1`, `--mesh-record-1`, `--mesh-record-2`, `--mesh-record-3` |
