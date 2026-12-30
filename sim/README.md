# Simulation inputs

Use the [environment setup and execution guide](../REPRODUCE.md) from the repository root.
Each command runs all prerequisites. To inspect the expanded commands first, add `--list`.
The output column shows one principal product. The dated rows refer to historical clean-clone reruns.
Shared functions are in [common](common/README.md). The [energy setup](end_criteria/r21_support/README.md)
and [rank diagnostics](n9_three_mesh/diag_rank/README.md) support the individual studies.

| Study | Paper item | Entry command | Output | Rerun from a clean clone |
|---|---|---|---|---|
| [1 · cavity_rfx](cavity_rfx/README.md) | Fig. 4 and Tables I, III | `python tools/run_study.py 1` | `runs/reduced/data/H_board1_h_tables.json` | yes (2026-12-15) |
| [2 · cavity_rfx](cavity_rfx/README.md) | Fig. 4 and Table I, higher modes, and added cavities for IV-A | `python tools/run_study.py 2` | `runs/reduced/data/cavity_other_modes.csv` | yes (2026-12-30) |
| [3 · meep_2d](meep_2d/README.md) | Fig. 4, Meep cavity | `python tools/run_study.py 3` | `runs/reduced/data/meep_law_round5.csv` | yes (2026-12-14) |
| [4 · meep_fd_adjoint](meep_fd_adjoint/README.md) | Meep adjoint, Qd = 1000 | `python tools/run_study.py 4` | `runs/meep-adjoint/board_q1000.json` | yes (2026-12-14) |
| [5 · openems](openems/README.md) | Fig. 4, openEMS | `python tools/run_study.py 5` | `runs/reduced/data/openems_law.csv` | yes (2026-12-14) |
| [6 · numbers_recompute](numbers_recompute/README.md) | IV-C, off-resonance bins | `python tools/run_study.py 6` | `runs/round30d_results/per_pair.csv` | yes (2026-12-14) |
| [7 · patch_notch_rfx](patch_notch_rfx/README.md) | Fig. 4, patch and notch | `python tools/run_study.py 7` | `runs/reduced/data/patch_law.csv` | yes (2026-12-14) |
| [8 · filter_one_pole](filter_one_pole/README.md) | VII-A, objective optimization | `python tools/run_study.py 8` | `runs/one-pole/arms.json` | yes (2026-12-15) |
| [9 · filter_one_pole](filter_one_pole/README.md) | Fig. 8(a), single-pole scan | `python tools/run_study.py 9` | `runs/reduced/data/onepole_scan_round39.csv` | yes (2026-12-14) |
| [10 · single_pole](single_pole/README.md) | VII-A, VIII-B and response letter Fig. R3 | `python tools/run_study.py 10` | `runs/reduced/data/letter/r3/` | yes (2026-12-16) |
| [11 · two_pole_square](two_pole_square/README.md) | VII-B, square optimization | `python tools/run_study.py 11` | `runs/square/predictions.json` | yes (2026-12-15) |
| [12 · twopole_square](twopole_square/README.md) | Fig. R1, starts and step sizes | `python tools/run_study.py 12` | `runs/reduced/data/letter/r1/` | yes (2026-12-15) |
| [13 · two_pole_circular](two_pole_circular/README.md) | Fig. 8, circular scan | `python tools/run_study.py 13` | `runs/reduced/data/two_pole_circ_scan.csv` | yes (2026-12-17) |
| [23 · n2_residue_term](n2_residue_term/README.md) | IV-B and reply 1.2 | `python tools/run_study.py 23` | `runs/reduced/data/n2_residue_term/meep_rows.json` | yes (2026-12-14) |
| [native1 · native_stops](native_stops/README.md) | Fig. 6, case 1 | `python tools/run_study.py native1` | `runs/native-case1/identification.json` | yes (2026-12-14) |
| [native2 · native_stops](native_stops/README.md) | Fig. 6, case 2 | `python tools/run_study.py native2` | `runs/native-case2/identification.json` | yes (2026-12-14) |
| [native3 · native_stops](native_stops/README.md) | Fig. 6, case 3 | `python tools/run_study.py native3` | `runs/native-case3/identification.json` | yes (2026-12-15) |
| [depths · native_stops](native_stops/README.md) | Fig. 6, port coupling | `python tools/run_study.py depths` | `runs/depths/` | yes (2026-12-15) |
| [14 · native_stops](native_stops/README.md) | Fig. 6, 63 stopping times | `python tools/run_study.py 14` | `runs/reduced/data/table2/combined.csv` | yes (2026-12-15) |
| [15 · end_criteria](end_criteria/README.md) | Table II and Fig. 5 | `python tools/run_study.py 15` | `runs/reduced/data/stop_summary.csv` | yes (2026-12-15) |
| [16 · extrapolation](extrapolation/README.md) | VI-C, settings and noise | `python tools/run_study.py 16` | `runs/robustness/summary.json` | yes (2026-12-17) |
| [17 · extrapolation](extrapolation/README.md) | VI-D and response letter Tables R1 and R3 | `python tools/run_study.py 17` | `runs/reduced/data/coupling/n11_cells.csv` | yes (2026-12-17) |
| [18 · cavity_rfx](cavity_rfx/README.md) | Fig. 7, cavity extrapolation | `python tools/run_study.py 18` | `runs/reduced/data/d1_tm110_gradients.csv` | yes (2026-12-15) |
| [19 · table1](table1/README.md) | Table I, reference floors | `python tools/run_study.py 19` | `runs/reduced/data/table1/cavity_tm110_floor.json` | yes (2026-12-15) |
| [20 · n9_three_mesh](n9_three_mesh/README.md) | Fig. R2 and VIII-B | `python tools/run_study.py 20` | `runs/mesh-analysis/` | yes (2026-12-15) |
| [higher · n9_three_mesh](n9_three_mesh/README.md) | VIII-B, TM210 and TM120 | `python tools/run_study.py higher` | `runs/reduced/data/n9_three_mesh/fig_n9_step3_two_mesh.json` | yes (2026-12-15) |
| [21 · n13_ad_differences](n13_ad_differences/README.md) | Response letter Fig. R4, cavity | `python tools/run_study.py 21` | `runs/reduced/data/letter/r4/n13a_analysis_A.csv` | yes (2026-12-16) |
| [24 · n12_alpha_from_record](n12_alpha_from_record/README.md) | II and V, decay from record | `python tools/run_study.py 24` | `runs/alpha-analysis/alpha.json` | yes (2026-12-17) |
| [ring · n7_ring](n7_ring/README.md) | Appendix B, ring tutorial | `python tools/run_study.py ring` | `runs/reduced/data/n7_ring/curves.csv` | yes (2026-12-14) |
| [22 · n13_differences](n13_differences/README.md) | III-C, finite-difference steps | `python tools/run_study.py 22` | `runs/rows/` | yes (2026-12-17) |
| [25 · n6_stop_rule](n6_stop_rule/README.md) | V-C, eight records | `python tools/run_study.py 25` | `runs/reduced/data/n6_stop_rule/` | yes (2026-12-15) |
| [26 · n6_stop_rule](n6_stop_rule/README.md) | V-C and reply 2.3 | `python tools/run_study.py 26` | `runs/rule-read/a5_read.json` | yes (2026-12-15) |
| [27 · ring_comb](ring_comb/README.md) | Reply 2.4, comb sum | `python tools/run_study.py 27` | `runs/comb/a4_result.json` | yes (2026-12-14) |
| [28 · cavity_sum](cavity_sum/README.md) | Reply 1.12, 28-pole sum | `python tools/run_study.py 28` | `runs/cavity-sum/a4c_result.json` | yes (2026-12-15) |
| [29 · near_degenerate](near_degenerate/README.md) | Reply 1.12, PEC boxes (rfx and openEMS) | `python tools/run_study.py 29` | `runs/reduced/data/near_degenerate_modes.csv`, `runs/reduced/data/near_degenerate_stage1.csv` | yes (2026-12-16) |
| [30 · twopole_model](twopole_model/README.md) | Fig. 9, two-pole synthesis | `python tools/run_study.py 30` | `runs/reduced/data/twopole_model/synthesis_designs.csv` | yes (2026-12-14) |
| [31 · numbers_recompute](numbers_recompute/README.md) | Corrections 9 and 10 | `python tools/run_study.py 31` | `runs/b1pf.json` | yes (2026-12-15) |
| [32 · noport](n9_three_mesh/noport/README.md) | VIII-B, no-port control | `python tools/run_study.py 32` | `runs/no-port-analysis-0.25/summary.json` | yes (2026-12-14) |
| [33 · coupled_resonator_filters](coupled_resonator_filters/README.md) | V-C, coupled-resonator filters | `python tools/run_study.py 33` | `runs/reduced/data/coupled_resonator_filters/errors.csv` | yes (2026-12-25) |
| [34 · extrapolation](extrapolation/README.md) | VI-D, restored second term | `python tools/run_study.py 34` | `runs/reduced/data/extrapolation/restored_term.csv` | yes (2026-12-25) |
| [35 · openems](openems/README.md) | Additional openEMS port comparison | `python tools/run_study.py 35` | `runs/reduced/data/extrapolation/openems_port.csv` | yes (2026-12-25) |
| [36 · error_every_step](error_every_step/README.md) | IV-A, sensitivity error at every time step | `python tools/run_study.py 36` | `runs/reduced/data/error_every_step/` | yes (2026-12-30) |
| [37 · one_pole_dense](one_pole_dense/README.md) | VII-A and VIII-B, single-pole optimum on three meshes | `python tools/run_study.py 37` | `runs/reduced/data/one_pole_dense/` | yes (2026-12-30) |
| [38 · extrapolation_dense](extrapolation_dense/README.md) | VI-B to VI-E and Table III, late-time extrapolation | `python tools/run_study.py 38` | `runs/reduced/data/extrapolation_dense/` | in part (2026-12-30), see the guide |
| [39 · patch_methods](patch_methods/README.md) | IV-D, three differentiation methods on the patch | `python tools/run_study.py 39` | `runs/patch_methods/d_compact.json` | yes (2026-12-30) |
| [R1 · letter](../figures/letter/README.md) | Letter Fig. R1 | `python tools/run_study.py R1` | `figures/out/R1.pdf` | yes (2026-12-14) |
| [R3 · letter](../figures/letter/README.md) | Letter Fig. R3 | `python tools/run_study.py R3` | `figures/out/R3.pdf` | yes (2026-12-14) |
| [R4 · letter](../figures/letter/README.md) | Letter Fig. R4 | `python tools/run_study.py R4` | `figures/out/R4.pdf` | yes (2026-12-14) |
| [fd · round35_extrapfd](round35_extrapfd/README.md) | VI-D, earlier differences | `python tools/run_study.py fd` | `runs/extrap-fd/arm_x.csv` | yes (2026-12-15) |
| [pencil · round36_pencilad](round36_pencilad/README.md) | VI-D, earlier pencil comparison | `python tools/run_study.py pencil` | `runs/pencil/arm_a.csv` | ran (2026-12-15), no paper value |
