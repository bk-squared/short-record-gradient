# Simulation studies

Each folder holds the inputs, the scripts, and a guide. After the [environment setup](../REPRODUCE.md#2-run-the-simulations), run a study
from the repository root with `python tools/run_study.py <study>`. The command also runs the studies it depends on, and `--list`
shows the commands without running them. The [reproduction guide](../REPRODUCE.md#3-studies) gives the time and memory of each study.

Shared functions are in [common](common/README.md). The [energy setup](end_criteria/r21_support/README.md) and the
[rank diagnostics](n9_three_mesh/diag_rank/README.md) support the individual studies.

## Test cases and reference data (Section III)

| Study | Calculation | Paper |
|---|---|---|
| [19](table1/README.md) | Error floors of the reference simulations | Table I |
| [22](n13_differences/README.md) | Step size of the central differences | III-C |

## Comparison with simulation (Section IV)

| Study | Calculation | Paper |
|---|---|---|
| [1](cavity_rfx/README.md) | rfx cavities, TM110 | Fig. 4, Tables I and III |
| [2](cavity_rfx/README.md) | rfx cavities, TM210 and TM120, and a slower neighboring mode | Fig. 4, Table I |
| [3](meep_2d/README.md) | 2-D cavities in Meep | Fig. 4, Tables I and III |
| [5](openems/README.md) | Cavity and patch in openEMS | Fig. 4, Table I |
| [7](patch_notch_rfx/README.md) | Patch and notch filter in rfx | Fig. 4, Tables I and III |
| [36](error_every_step/README.md) | Error at every time step | IV-A |
| [23](n2_residue_term/README.md) | Excitation delay and the residue term | IV-B |
| [6](numbers_recompute/README.md) | Off-resonance comparison | IV-C |
| [39](patch_methods/README.md) | Forward AD, discrete adjoint, and central differences on the patch | IV-D |
| [4](meep_fd_adjoint/README.md) | Frequency-domain adjoint in Meep | IV-D, Appendix A |

## Stopping criteria and simulation time (Section V)

| Study | Calculation | Paper |
|---|---|---|
| [15](end_criteria/README.md) | Common criteria on the cavity | Fig. 5, Table II |
| [native1](native_stops/README.md) | Criteria as implemented in the solvers, case 1 | Fig. 6 |
| [native2](native_stops/README.md) | Criteria as implemented in the solvers, case 2 | Fig. 6 |
| [native3](native_stops/README.md) | Criteria as implemented in the solvers, case 3 | Fig. 6 |
| [depths](native_stops/README.md) | Five port couplings | Fig. 6 |
| [14](native_stops/README.md) | Errors at the 63 stopping times | Fig. 6 |
| [24](n12_alpha_from_record/README.md) | Decay rate identified from a record | V-C |
| [25](n6_stop_rule/README.md) | Simulation time from the identified pole, eight records | V-C |
| [26](n6_stop_rule/README.md) | Simulation time from the identified pole, in a design loop | V-C |
| [33](coupled_resonator_filters/README.md) | Coupled-resonator filters of order 2 to 10 | V-C |

## Late-time extrapolation (Section VI)

| Study | Calculation | Paper |
|---|---|---|
| [18](cavity_rfx/README.md) | Cavity with and without extrapolation | Fig. 7 |
| [17](extrapolation/README.md) | Port signals alone and with field probes | Fig. 7, VI-D |
| [16](extrapolation/README.md) | Settings and noise | VI-C |
| [34](extrapolation/README.md) | Second term of the variable-projection Jacobian | VI-D |
| [38](extrapolation_dense/README.md) | Closely spaced simulation times | Table III, VI-B to VI-E |

## Optimum under truncation (Section VII)

| Study | Calculation | Paper |
|---|---|---|
| [9](filter_one_pole/README.md) | Single pole, scan of the objective | Fig. 8(a) |
| [8](filter_one_pole/README.md) | Single pole, optimization | Figs. 4(b) and 8(c) |
| [10](single_pole/README.md) | Single pole on three meshes | VII-A, VIII-B |
| [37](one_pole_dense/README.md) | Single pole, closely spaced simulation times on three meshes | VII-A, VIII-B |
| [13](two_pole_circular/README.md) | Two poles, circular cavity in three solvers | Fig. 8(b) and (c) |
| [11](two_pole_square/README.md) | Two poles, square cavity, optimization | Fig. 8(c) |
| [12](twopole_square/README.md) | Two poles, other initial designs and step sizes | VII-B |
| [30](twopole_model/README.md) | Two-pole Chebyshev synthesis | Fig. 9 |

## Mesh and ring resonator (Section VIII-B, Appendix B)

| Study | Calculation | Paper |
|---|---|---|
| [20](n9_three_mesh/README.md) | TM110 on three meshes | VIII-B |
| [higher](n9_three_mesh/README.md) | TM210 and TM120 on two meshes | VIII-B |
| [32](n9_three_mesh/noport/README.md) | Cavity without a port on three meshes | VIII-B |
| [ring](n7_ring/README.md) | Ring resonator | Appendix B |

## Supplementary comparisons

| Study | Calculation |
|---|---|
| [21](n13_ad_differences/README.md) | Forward AD and Richardson differences in double precision |
| [27](ring_comb/README.md) | Ring resonator between two resonances, sum over the comb |
| [28](cavity_sum/README.md) | Cavity between two resonances, sum over 28 poles |
| [29](near_degenerate/README.md) | Boxes with two close modes, rfx and openEMS |
| [31](numbers_recompute/README.md) | Checks of the reference and full-band errors from stored records |
| [35](openems/README.md) | Extrapolation from the port signals in openEMS |
| [fd](round35_extrapfd/README.md) | Extrapolation of perturbed records |
| [pencil](round36_pencilad/README.md) | Matrix-pencil derivative, first implementation |
| [S1](../figures/supplementary/README.md) | Plot of study 12 |
| [S2](../figures/supplementary/README.md) | Plot of study 10 |
| [S3](../figures/supplementary/README.md) | Plot of study 21 |
