# Reproduction guide

1. [Figures and tables from the distributed data](#1-figures-and-tables-from-the-distributed-data), without a solver
2. [Simulations](#2-run-the-simulations), with the solvers
3. [Studies](#3-studies), with their time and memory
4. [Data files of each figure and table](#figures-and-tables)

## 1. Figures and tables from the distributed data

Run from the repository root:

```sh
uv run --no-project --with scienceplots --with numpy --with matplotlib --with scipy python tools/regenerate.py --check
```

The command draws the Python figures into `figures/out/`, computes the tables, recomputes the derived files in `data/`,
and evaluates the values quoted in the text. It stops with a nonzero exit code if a result differs from the distributed one.
Derived files are compared byte by byte, and those that depend on the platform's floating-point library to a relative difference of 1e-6.
Package versions are in [environments/plotting.txt](environments/plotting.txt).

The two geometry drawings are compiled with LaTeX (`standalone`, `tikz`, `times`, and `amsmath`):

```sh
mkdir -p figures/out
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=figures/out figures/tikz/fig_structures.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=figures/out figures/tikz/fig_filter.tex
```

[`tables/text_values.csv`](tables/text_values.csv) lists the values quoted in the text. Column `kind` gives the source of each:

| Kind | Source |
|---|---|
| i | Computed from the distributed data |
| ii | Computed from a closed-form expression |
| iii | Input of a simulation, or result that requires running the study named in the row |

The command prints the values of kind iii, which it does not verify.

## 2. Run the simulations

The steps below need Linux on x86-64 with git, curl, bzip2 and python3 with pip, and for the GPU studies
an NVIDIA GPU with a driver for CUDA 12.

```sh
git clone https://github.com/bk-squared/short-record-gradient
cd short-record-gradient
bash environments/setup.sh
source software/env.sh
"$ANALYSIS_PYTHON" tools/run_study.py 9
```

`environments/setup.sh` clones the public [rfx](https://github.com/bk-squared/rfx) revisions of
`environments/rfx-revisions.tsv` and the openEMS tutorial checkout into `software/`, builds the Python
environments there (analysis, rfx on CPU, rfx on GPU, Meep), and writes the interpreter variables of the
next section to `software/env.sh`. `bash environments/setup.sh analysis cpu` prepares only the named parts.
It does not install a GPU driver or openEMS. openEMS 0.37.0 and CSXCAD 0.7.0 with their Python bindings are
in the public image `ghcr.io/bk-squared/rfx-openems@sha256:ea8df42dbf1bdcbc93479cfe0618c33695dc5266363b4873d392d10f813264ff`,
built from `docker/openems-lane/Dockerfile` of rfx; inside it, install the tools first:

```sh
apt-get update && apt-get install -y --no-install-recommends git curl bzip2 ca-certificates python3-pip
```

The [environment notes](environments/README.md) give the versions. JAX and jaxlib are 0.10.2 with NumPy 2.4.6 for rfx;
Meep 1.34.0 uses NumPy 1.26.4.

### Interpreter selection

The runner uses the current Python unless the corresponding variable names an installed Python executable.

- `CAVITY_GPU_PYTHON` and `CAVITY_PYTHON` use `software/rfx-cavity` at `fdcbad7`.
- `DESIGN_GPU_PYTHON` and `DESIGN_PYTHON` use `software/rfx-design` at `4c7bbf2`.
- `PATCH_GPU_PYTHON` and `PATCH_PYTHON` use `software/rfx-patch` at `7ae9716`.
- `MEEP_PYTHON` and `OPENEMS_PYTHON` select the native packages. Keep the tutorial sources in `software/openEMS`.
- `ANALYSIS_PYTHON` uses the plotting environment.
- `EXTRAPOLATION_PYTHON` uses `software/rfx-extrapolation` at `f5271ac350`.
  Studies fd and pencil use the same revision.
- The three-mesh filter comparison also needs `software/rfx-partial` at `321ef5`.

To use installations of your own, set these variables yourself instead of sourcing `software/env.sh`.
The identification checkout is `software/rfx-identification` at `b56d5abaa7`.
The GPU driver can call the identification executable as a worker during optimization.
Set `IDENTIFICATION_PYTHON` to a CPU environment compatible with `b56d5abaa7`.

### Order and output

```sh
python -I tools/check_chains.py
python tools/run_study.py --list 14
python tools/run_study.py 14
```

The native-stopping reductions use rfx `b56d5abaa7` on CPU with float64 after acquisition:
`4c7bbf2` acquires the single-pole filter but lacks the reduction's `rfx.ringdown._pencil` module.
The reference of study 16 likewise uses `b56d5abaa7`, and its extrapolation `f5271ac350`.
Keep the acquisition and identification interpreters separate.

Use one invocation with multiple study IDs to share prerequisites. The runner uses `tools/chains.json`,
sets the source revisions and device settings for each subprocess, then checks its declared products.
Use `--only` when the prerequisite products are already present. Use `--resume` to continue a stopped study: a step whose outputs all exist is skipped. Start a new run in a clean work directory.

Steps of one study that do not depend on each other can run at the same time, which shortens the long studies.
`python tools/run_step.py <id>` lists the numbered steps of a study with the earlier steps each one needs, and
`python tools/run_step.py <id> <n>` runs one step. Run them in one work directory, or copy what they write under
`runs/` into one, and finish with `python tools/run_study.py <id> --resume`, which runs the steps that remain.
Start each acquisition in an empty output directory.

The `runs/reduced/data/` tree mirrors the published reader paths. The runner preserves the distributed files.
For a fresh-data comparison use a disposable clone. After the study succeeds, run
`python tools/reduce_study.py 14 --out data` with the corresponding ID from `projections` to replace those files.
The other studies write their results directly under `runs/`, which is not under version control.

## 3. Studies

Run any study with `python tools/run_study.py <study>`; add `--list` to see its commands and outputs first.
The link in the first column leads to its guide. The studies were run with these commands from a clean clone in December 2026,
study 38 in part, as its guide describes. Time and peak memory are from these runs with the prerequisites already present,
and include the setup of the environment. Where a study was split into several jobs, the time is their sum.
A rerun need not be bit-identical: the last digits, and in a few studies a stopping time or an optimizer path, can differ.
The guides give the differences observed.

### Test cases and reference data (Section III)

| Study | Calculation | Paper | GPU | Memory (GiB) | Time (min) |
|---|---|---|---|---:|---:|
| [19](sim/table1/README.md) | Error floors of the reference simulations | Table I | no | 1.7 | 8 |
| [22](sim/n13_differences/README.md) | Step size of the central differences | III-C | no | 5.9 | 38 |

### Comparison with simulation (Section IV)

| Study | Calculation | Paper | GPU | Memory (GiB) | Time (min) |
|---|---|---|---|---:|---:|
| [1](sim/cavity_rfx/README.md) | rfx cavities, TM110 | Fig. 4, Tables I and III | yes | 9.2 | 82 |
| [2](sim/cavity_rfx/README.md) | rfx cavities, TM210 and TM120, and a slower neighboring mode | Fig. 4, Table I | yes | < 10 | 9 |
| [3](sim/meep_2d/README.md) | 2-D cavities in Meep | Fig. 4, Tables I and III | no | 1.2 | 46 |
| [5](sim/openems/README.md) | Cavity and patch in openEMS | Fig. 4, Table I | no | 1.5 | 18 |
| [7](sim/patch_notch_rfx/README.md) | Patch and notch filter in rfx | Fig. 4, Tables I and III | yes | 2.7 | 51 |
| [36](sim/error_every_step/README.md) | Error at every time step | IV-A | no | ≥ 1.1 | < 10 |
| [23](sim/n2_residue_term/README.md) | Excitation delay and the residue term | IV-B | yes | 2.5 | 27 |
| [6](sim/numbers_recompute/README.md) | Off-resonance comparison | IV-C | no | 1.1 | 2 |
| [39](sim/patch_methods/README.md) | Forward AD, discrete adjoint, and central differences on the patch | IV-D | no | — | 1 |
| [4](sim/meep_fd_adjoint/README.md) | Frequency-domain adjoint in Meep | IV-D, Appendix A | no | 2.0 | 7 |

### Stopping criteria and simulation time (Section V)

| Study | Calculation | Paper | GPU | Memory (GiB) | Time (min) |
|---|---|---|---|---:|---:|
| [15](sim/end_criteria/README.md) | Common criteria on the cavity | Fig. 5, Table II | yes | 2.0 | 26 |
| [native1](sim/native_stops/README.md) | Criteria as implemented in the solvers, case 1 | Fig. 6 | yes | 6.3 | 12 |
| [native2](sim/native_stops/README.md) | Criteria as implemented in the solvers, case 2 | Fig. 6 | no | 5.9 | 40 |
| [native3](sim/native_stops/README.md) | Criteria as implemented in the solvers, case 3 | Fig. 6 | no | 51.4 | 347 |
| [depths](sim/native_stops/README.md) | Five port couplings | Fig. 6 | yes | 8.8 | 38 |
| [14](sim/native_stops/README.md) | Errors at the 63 stopping times | Fig. 6 | no | 9.0 | 29 |
| [24](sim/n12_alpha_from_record/README.md) | Decay rate identified from a record | V-C | no | 38.9 | 867 |
| [25](sim/n6_stop_rule/README.md) | Simulation time from the identified pole, eight records | V-C | no | 1.6 | 15 |
| [26](sim/n6_stop_rule/README.md) | Simulation time from the identified pole, in a design loop | V-C | yes | 12.8 | 1,112 |
| [33](sim/coupled_resonator_filters/README.md) | Coupled-resonator filters of order 2 to 10 | V-C | no | < 2 | 1 |

### Late-time extrapolation (Section VI)

| Study | Calculation | Paper | GPU | Memory (GiB) | Time (min) |
|---|---|---|---|---:|---:|
| [18](sim/cavity_rfx/README.md) | Cavity with and without extrapolation | Fig. 7 | no | 19.2 | 23 |
| [17](sim/extrapolation/README.md) | Port signals alone and with field probes | Fig. 7, VI-D | no | ≥ 32.2 | 359 |
| [16](sim/extrapolation/README.md) | Settings and noise | VI-C | no | 189.0 | 2,874 |
| [34](sim/extrapolation/README.md) | Second term of the variable-projection Jacobian | VI-D | no | < 2 | 1 |
| [38](sim/extrapolation_dense/README.md) | Closely spaced simulation times | Table III, VI-B to VI-E | yes | > 8 | 130 |

### Optimum under truncation (Section VII)

| Study | Calculation | Paper | GPU | Memory (GiB) | Time (min) |
|---|---|---|---|---:|---:|
| [9](sim/filter_one_pole/README.md) | Single pole, scan of the objective | Fig. 8(a) | yes | 2.0 | 41 |
| [8](sim/filter_one_pole/README.md) | Single pole, optimization | Figs. 4(b) and 8(c) | yes | 5.3 | 662 |
| [10](sim/single_pole/README.md) | Single pole on three meshes | VII-A, VIII-B | yes | 24.4 | 2,323 |
| [37](sim/one_pole_dense/README.md) | Single pole, closely spaced simulation times on three meshes | VII-A, VIII-B | yes | < 10 | 350 |
| [13](sim/two_pole_circular/README.md) | Two poles, circular cavity in three solvers | Fig. 8(b) and (c) | yes | 6.6 | 2,354 |
| [11](sim/two_pole_square/README.md) | Two poles, square cavity, optimization | Fig. 8(c) | yes | ≥ 5.6 | 1,900 |
| [12](sim/twopole_square/README.md) | Two poles, other initial designs and step sizes | VII-B | yes | 2.9 | 781 |
| [30](sim/twopole_model/README.md) | Two-pole Chebyshev synthesis | Fig. 9 | no | 0.4 | 24 |

### Mesh and ring resonator (Section VIII-B, Appendix B)

| Study | Calculation | Paper | GPU | Memory (GiB) | Time (min) |
|---|---|---|---|---:|---:|
| [20](sim/n9_three_mesh/README.md) | TM110 on three meshes | VIII-B | yes | 25.0 | 810 |
| [higher](sim/n9_three_mesh/README.md) | TM210 and TM120 on two meshes | VIII-B | yes | 21.4 | 596 |
| [32](sim/n9_three_mesh/noport/README.md) | Cavity without a port on three meshes | VIII-B | yes | 1.5 | 9 |
| [ring](sim/n7_ring/README.md) | Ring resonator | Appendix B | no | 6.4 | 19 |

### Supplementary comparisons

| Study | Calculation | GPU | Memory (GiB) | Time (min) |
|---|---|---|---:|---:|
| [21](sim/n13_ad_differences/README.md) | Forward AD and Richardson differences in double precision | no | 2.8 | 655 |
| [27](sim/ring_comb/README.md) | Ring resonator between two resonances, sum over the comb | no | 4.5 | 7 |
| [28](sim/cavity_sum/README.md) | Cavity between two resonances, sum over 28 poles | no | 1.6 | 2 |
| [29](sim/near_degenerate/README.md) | Boxes with two close modes, rfx and openEMS | no | ≥ 2.7 | 5,466 |
| [31](sim/numbers_recompute/README.md) | Checks of the reference and full-band errors from stored records | no | 2.1 | 7 |
| [35](sim/openems/README.md) | Extrapolation from the port signals in openEMS | no | < 2 | 2 |
| [fd](sim/round35_extrapfd/README.md) | Extrapolation of perturbed records | no | 3.8 | 20 |
| [pencil](sim/round36_pencilad/README.md) | Matrix-pencil derivative, first implementation | no | 2.5 | 9 |
| [S1](figures/supplementary/README.md) | Plot of study 12 | no | 0.3 | 1 |
| [S2](figures/supplementary/README.md) | Plot of study 10 | no | 0.1 | 1 |
| [S3](figures/supplementary/README.md) | Plot of study 21 | no | 0.2 | 1 |

## Figures and tables

File names are relative to `data/`. Braces list alternatives that share a directory or a suffix.
All items are drawn or computed from these files without a solver.

| Item | Script | Data files | Studies |
|---|---|---|---|
| Fig. 1 | [fig_concept.py](figures/fig_concept.py) | Closed form in the script | — |
| Fig. 2 | [fig_structures.tex](figures/tikz/fig_structures.tex) | Dimensions in the drawing | 1, 3, 7 for geometry |
| Fig. 3 | [fig_filter.tex](figures/tikz/fig_filter.tex) and [fig_circ_cavity.py](figures/fig_circ_cavity.py) | Dimensions in (a), `two_pole_circ_wall_mask.npy` for (b) | 8 and 13 for geometry |
| Fig. 4 | [fig_floor.py](figures/fig_floor.py) | `H_board{1,2}_h_tables.json`, `cavity_bins_{1,2}.json`, `cavity_other_modes.csv`, `meep_law_round5.csv`, `meep_law_round6_q3000.csv`, `{patch,notch,openems}_law.csv`, `detuning_per_bin.csv` | 1, 2, 3, 5, 7, 8 |
| Fig. 5 | [fig_end_criteria.py](figures/fig_end_criteria.py) | `energy_stop_cavity_{s11_gradient,stops}.csv`, `stop_summary.csv`, `stop_spectra_cavity_fine.csv` | 15 |
| Fig. 6 | [fig_stops.py](figures/fig_stops.py) | `table2/{combined.csv,case2_samecount.json,samecount.json}` | 14 |
| Fig. 7 | [fig_extrapolation.py](figures/fig_extrapolation.py) | `H_board2_h_tables.json`, `cavity_bins_2.json`, `d1_tm110_gradients.csv`, `coupling/n11_cells.csv` | 1, 17, 18 |
| Fig. 8 | [fig_optimum_pair.py](figures/fig_optimum_pair.py) | `onepole_scan_round39.csv`, `two_pole_circ_{scan,optimum}.csv`, `two_pole_circ_optimum_4p6tau.json`, `two_pole_square_loop.csv`, `dl2_final_designs.csv` | 8, 9, 11, 13 |
| Fig. 9 | [fig_synthesis.py](figures/fig_synthesis.py) | `twopole_model/synthesis_designs.csv` | 30 |
| Table I | [table1_solvers.py](tables/table1_solvers.py) | `table1/cavity_tm110_floor.json`, `cavity_other_modes.csv`, `meep_law_round5.csv`, `meep_law_round6_q3000.csv`, `{patch,notch,openems}_law.csv` | 2, 3, 5, 7, 19 |
| Table II | [table2_stops.py](tables/table2_stops.py) | `energy_stop_cavity_{stops,extra}.csv`, `stop_summary.csv`, `dft_stop_cavity.json` | 15 |
| Table III | [table3_cost.py](tables/table3_cost.py) | `table1/cavity_tm110_floor.json`, `extrapolation_dense/{cavity_q2607,cavity_q5025,cavity_fine,patch,meep}.csv`, `table3/patch_completion.csv` | 3, 7, 19, 38 |

Fig. 7 marks a subset of the evaluated times; [study 38](sim/extrapolation_dense/README.md) gives the others, which Section VI and
Table III use. In the patch row of Table III, the time requires the sensitivity within 1% and |S11| within 0.05 dB.

These scripts give further detail on the comparisons in the paper:

| Script | Content |
|---|---|
| [run_parameters.py](tables/run_parameters.py) | Mesh, time step, and duration of the runs |
| [stops_by_record.py](tables/stops_by_record.py) | Stopping times of Fig. 6 by record |
| [energy_stops_extra.py](tables/energy_stops_extra.py) | Rows of the energy criterion in Table II |
| [coupling_five_wires.py](tables/coupling_five_wires.py) | Extrapolation at five port couplings, selected times |
| [pencil_values.py](tables/pencil_values.py) | Derivative of the matrix pencil on the cavity |

In file and field names, `board1` and `board2` (`H1` and `H2`) are the rfx cavities with a loaded Q of 2607 and 5025.
