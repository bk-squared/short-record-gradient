# Reproduce the comparisons

## 1. Check the distributed data without a solver

From the repository root, run:

```sh
uv run --no-project --with scienceplots --with numpy --with matplotlib --with scipy python tools/regenerate.py --check
```

This command calculates the tables, checks the figure-associated quantities and the text-value recipes, renders
all Python figures, and regenerates the small derived CSV/JSON/raster products for byte comparison with `data/`.
Two tables are recomputed in floating point, `data/twopole_model/synthesis_designs.csv` and `data/d1_tm110_gradients.csv`;
where their bytes differ between platforms they are compared by value, within a relative difference of 1e-6, which the check prints.
The two tables of study 13, `data/two_pole_circ_scan.csv` and `data/two_pole_circ_optimum.csv`, are compared the same way, so that after a rerun of that study installs its own tables the check prints how far they are from the distributed source tables.
It exits nonzero on any unexpected mismatch. It needs Python, the packages above and writable temporary/cache directories;
it does not import an FDTD solver. Recorded analysis versions are in [environments/plotting.txt](environments/plotting.txt).
The geometry drawings require the separate LaTeX commands in [README.md](README.md).

`tables/text_values.csv` is the numerical index for text quantities not covered by the existing table/figure checks.
Each row names a data field and reduction, a formula, or a simulation folder. Its `expression` column is the exact
calculation executed by `tables/text_values.py`. Kind (i) means distributed data, (ii) closed form, and (iii) rerun.
Repeated scientific quantities in different sections have separate rows. A pair of printed range endpoints has two rows.
Inputs such as mesh size or a solver tolerance are listed as simulation settings, not tested by comparing the same constant with itself.
The check lists the remaining quantities that need a solver.
A successful check establishes the subset computed from the distributed data; the listed solver quantities are not verified by it.

The six corrected matrix-pencil cells are checked by `tables/pencil_values.py` against their numerical transcription.
The calculation reads `data/coupling/n11_cells.csv` with `route=pencil`. The predecessor CSV is not used for this comparison.

## 2. Run an acquisition and its reductions

The steps below need Linux on x86-64 with git, curl, bzip2 and python3 with pip, and for the GPU studies
an NVIDIA GPU with a driver for CUDA 12. Nothing else is assumed of the machine.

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
  Both earlier comparisons use `f5271ac350` with CPU float64.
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
The robustness reference worker likewise uses `b56d5abaa7`, separately from its earlier
`f5271ac350` extrapolation parent. Keep the acquisition and identification interpreters separate.


Use one invocation with multiple study IDs to share prerequisites. The runner uses `tools/chains.json`,
sets the source revisions and device settings for each subprocess, then checks its declared products.
Use `--only` when the prerequisite products are already present. Use `--resume` to continue a stopped study: a step whose outputs all exist is skipped. Start a new run in a clean work directory.

Steps of one study that do not depend on each other can run at the same time, which shortens the long studies.
`python tools/run_step.py <id>` lists the numbered steps of a study with the earlier steps each one needs, and
`python tools/run_step.py <id> <n>` runs one step. Run them in one work directory, or copy what they write under
`runs/` into one, and finish with `python tools/run_study.py <id> --resume`, which runs the steps that remain.
Some acquisitions refuse to overwrite prior results. Solver durations and memory depend on the mesh and record length.

The `runs/reduced/data/` tree mirrors the published reader paths. The runner preserves the distributed files.
For a fresh-data comparison use a disposable clone. After the study succeeds, run
`python tools/reduce_study.py 14 --out data` with the corresponding ID from `projections` to replace those files.
Review the changes before running figure or table readers. Preserve the original comparisons for later acquisitions.
The other studies report their numerical results directly under `runs/`. Files there may contain machine-specific provenance.
Keep native records and run logs outside version control.

The table lists one principal output per study. Each linked guide lists the other outputs and the calculation order.
A dated entry means that the study was run on that date from a clean copy of this repository with the commands of this section,
in an environment that held nothing of ours beforehand, and that its results agree with the values the paper prints. Agreement is not bit-identical: where a rerun differs in a last digit, a stopping time, a single stored cell or an optimizer's path, the study's guide gives the rerun's values and what is known of the cause, as for 10 (one optimizer arm's path), 14 (openEMS samples its energy by wall clock), 17 (round-off in the identified cells) and 18 (float32 rows of a stored table). The pencil entry is a superseded implementation from which no paper value comes; its guide lists the cells that differ. The graph check verifies declared dependencies only.
The PEC-box entry starts from reduced measurements. Its original acquisitions remain unavailable.

| Study | Paper item | Entry command | Output | Rerun from a clean clone |
|---|---|---|---|---|
| [1 · cavity_rfx](sim/cavity_rfx/README.md) | Fig. 4 and Tables I, III | `python tools/run_study.py 1` | `runs/reduced/data/H_board1_h_tables.json` | yes (2026-12-15) |
| [2 · cavity_rfx](sim/cavity_rfx/README.md) | Fig. 4 and Table I, higher modes | `python tools/run_study.py 2` | `runs/reduced/data/cavity_other_modes.csv` | yes (2026-12-15) |
| [3 · meep_2d](sim/meep_2d/README.md) | Fig. 4, Meep cavity | `python tools/run_study.py 3` | `runs/reduced/data/meep_law_round5.csv` | yes (2026-12-14) |
| [4 · meep_fd_adjoint](sim/meep_fd_adjoint/README.md) | Meep adjoint, Qd = 1000 | `python tools/run_study.py 4` | `runs/meep-adjoint/board_q1000.json` | yes (2026-12-14) |
| [5 · openems](sim/openems/README.md) | Fig. 4, openEMS | `python tools/run_study.py 5` | `runs/reduced/data/openems_law.csv` | yes (2026-12-14) |
| [6 · numbers_recompute](sim/numbers_recompute/README.md) | IV-C, off-resonance bins | `python tools/run_study.py 6` | `runs/round30d_results/per_pair.csv` | yes (2026-12-14) |
| [7 · patch_notch_rfx](sim/patch_notch_rfx/README.md) | Fig. 4, patch and notch | `python tools/run_study.py 7` | `runs/reduced/data/patch_law.csv` | yes (2026-12-14) |
| [8 · filter_one_pole](sim/filter_one_pole/README.md) | VII-A, objective optimization | `python tools/run_study.py 8` | `runs/one-pole/arms.json` | yes (2026-12-15) |
| [9 · filter_one_pole](sim/filter_one_pole/README.md) | Fig. 8(a), single-pole scan | `python tools/run_study.py 9` | `runs/reduced/data/onepole_scan_round39.csv` | yes (2026-12-14) |
| [10 · single_pole](sim/single_pole/README.md) | VII-A, VIII-C, Fig. R3 and Table R2 | `python tools/run_study.py 10` | `runs/reduced/data/letter/r3/` | yes (2026-12-16) |
| [11 · two_pole_square](sim/two_pole_square/README.md) | VII-B, square optimization | `python tools/run_study.py 11` | `runs/square/predictions.json` | yes (2026-12-15) |
| [12 · twopole_square](sim/twopole_square/README.md) | Fig. R1, starts and step sizes | `python tools/run_study.py 12` | `runs/reduced/data/letter/r1/` | yes (2026-12-15) |
| [13 · two_pole_circular](sim/two_pole_circular/README.md) | Fig. 8, circular scan | `python tools/run_study.py 13` | `runs/reduced/data/two_pole_circ_scan.csv` | yes (2026-12-17) |
| [23 · n2_residue_term](sim/n2_residue_term/README.md) | IV-B and reply 1.2 | `python tools/run_study.py 23` | `runs/reduced/data/n2_residue_term/meep_rows.json` | yes (2026-12-14) |
| [native1 · native_stops](sim/native_stops/README.md) | Fig. 6, case 1 | `python tools/run_study.py native1` | `runs/native-case1/identification.json` | yes (2026-12-14) |
| [native2 · native_stops](sim/native_stops/README.md) | Fig. 6, case 2 | `python tools/run_study.py native2` | `runs/native-case2/identification.json` | yes (2026-12-14) |
| [native3 · native_stops](sim/native_stops/README.md) | Fig. 6, case 3 | `python tools/run_study.py native3` | `runs/native-case3/identification.json` | yes (2026-12-15) |
| [depths · native_stops](sim/native_stops/README.md) | Fig. 6, port coupling | `python tools/run_study.py depths` | `runs/depths/` | yes (2026-12-15) |
| [14 · native_stops](sim/native_stops/README.md) | Fig. 6, 63 stopping times | `python tools/run_study.py 14` | `runs/reduced/data/table2/combined.csv` | yes (2026-12-15) |
| [15 · end_criteria](sim/end_criteria/README.md) | Table II and Fig. 5 | `python tools/run_study.py 15` | `runs/reduced/data/stop_summary.csv` | yes (2026-12-15) |
| [16 · extrapolation](sim/extrapolation/README.md) | VI-C, settings and noise | `python tools/run_study.py 16` | `runs/robustness/summary.json` | yes (2026-12-17) |
| [17 · extrapolation](sim/extrapolation/README.md) | VI-D, Table R1 and reply R4 | `python tools/run_study.py 17` | `runs/reduced/data/coupling/n11_cells.csv` | yes (2026-12-17) |
| [18 · cavity_rfx](sim/cavity_rfx/README.md) | Table III, cavity and other structures | `python tools/run_study.py 18` | `runs/reduced/data/d1_tm110_gradients.csv` | yes (2026-12-15) |
| [19 · table1](sim/table1/README.md) | Table I, reference floors | `python tools/run_study.py 19` | `runs/reduced/data/table1/cavity_tm110_floor.json` | yes (2026-12-15) |
| [20 · n9_three_mesh](sim/n9_three_mesh/README.md) | Fig. R2 and VIII-C | `python tools/run_study.py 20` | `runs/mesh-analysis/` | yes (2026-12-15) |
| [higher · n9_three_mesh](sim/n9_three_mesh/README.md) | VIII-C, TM210 and TM120 | `python tools/run_study.py higher` | `runs/reduced/data/n9_three_mesh/fig_n9_step3_two_mesh.json` | yes (2026-12-15) |
| [21 · n13_ad_differences](sim/n13_ad_differences/README.md) | Fig. R4 and IV-D | `python tools/run_study.py 21` | `runs/reduced/data/letter/r4/n13a_analysis_A.csv` | yes (2026-12-16) |
| [24 · n12_alpha_from_record](sim/n12_alpha_from_record/README.md) | II and V, decay from record | `python tools/run_study.py 24` | `runs/alpha-analysis/alpha.json` | yes (2026-12-17) |
| [ring · n7_ring](sim/n7_ring/README.md) | VIII-D, ring tutorial | `python tools/run_study.py ring` | `runs/reduced/data/n7_ring/curves.csv` | yes (2026-12-14) |
| [22 · n13_differences](sim/n13_differences/README.md) | III-C and Table R3 | `python tools/run_study.py 22` | `runs/rows/` | yes (2026-12-17) |
| [25 · n6_stop_rule](sim/n6_stop_rule/README.md) | V-C, eight records | `python tools/run_study.py 25` | `runs/reduced/data/n6_stop_rule/` | yes (2026-12-15) |
| [26 · n6_stop_rule](sim/n6_stop_rule/README.md) | V-C and reply 2.3 | `python tools/run_study.py 26` | `runs/rule-read/a5_read.json` | yes (2026-12-15) |
| [27 · ring_comb](sim/ring_comb/README.md) | Reply 2.4, comb sum | `python tools/run_study.py 27` | `runs/comb/a4_result.json` | yes (2026-12-14) |
| [28 · cavity_sum](sim/cavity_sum/README.md) | Reply 1.12, 28-pole sum | `python tools/run_study.py 28` | `runs/cavity-sum/a4c_result.json` | yes (2026-12-15) |
| [29 · near_degenerate](sim/near_degenerate/README.md) | Reply 1.12, PEC boxes (rfx and openEMS) | `python tools/run_study.py 29` | `runs/reduced/data/near_degenerate_modes.csv`, `runs/reduced/data/near_degenerate_stage1.csv` | yes (2026-12-16) |
| [30 · twopole_model](sim/twopole_model/README.md) | Fig. 9, two-pole synthesis | `python tools/run_study.py 30` | `runs/reduced/data/twopole_model/synthesis_designs.csv` | yes (2026-12-14) |
| [31 · numbers_recompute](sim/numbers_recompute/README.md) | Corrections 9 and 10 | `python tools/run_study.py 31` | `runs/b1pf.json` | yes (2026-12-15) |
| [32 · noport](sim/n9_three_mesh/noport/README.md) | VIII-C, no-port control | `python tools/run_study.py 32` | `runs/no-port-analysis-0.25/summary.json` | yes (2026-12-14) |
| [R1 · letter](sim/../figures/letter/README.md) | Letter Fig. R1 | `python tools/run_study.py R1` | `figures/out/R1.pdf` | yes (2026-12-14) |
| [R3 · letter](sim/../figures/letter/README.md) | Letter Fig. R3 | `python tools/run_study.py R3` | `figures/out/R3.pdf` | yes (2026-12-14) |
| [R4 · letter](sim/../figures/letter/README.md) | Letter Fig. R4 | `python tools/run_study.py R4` | `figures/out/R4.pdf` | yes (2026-12-14) |
| [fd · round35_extrapfd](sim/round35_extrapfd/README.md) | VI-D, earlier differences | `python tools/run_study.py fd` | `runs/extrap-fd/arm_x.csv` | yes (2026-12-15) |
| [pencil · round36_pencilad](sim/round36_pencilad/README.md) | VI-D, earlier pencil comparison | `python tools/run_study.py pencil` | `runs/pencil/arm_a.csv` | ran (2026-12-15), no paper value |

### Measured cost

Measured on the clean-clone reruns of 2026-12-14 to 17, each study with its prerequisite studies already run. Each time
includes `environments/setup.sh` for the parts the study uses. A study run as several cluster jobs (its steps split, or
continued from the kept steps of a job that stopped) shows the number of jobs, the sum of their times, each with its own
setup, and the largest of their peaks; those jobs partly ran side by side and include the stopped attempts, so the sum is an
upper bound for one uninterrupted run. "At least" marks a peak where one of the jobs recorded none. For studies 22 and 24
the job recorded no peak, and the value is the cluster's sampled working set. Every study has been rerun to its end.

| Study | GPU | Peak host memory (GiB) | Time (min) | Jobs |
|---|---|---|---|---|
| 1 | yes | 9.2 | 82 | 1 |
| 2 | yes | 1.6 | 12 | 2 |
| 3 | no | 1.2 | 46 | 1 |
| 4 | no | 2.0 | 7 | 1 |
| 5 | no | 1.5 | 18 | 1 |
| 6 | no | 1.1 | 2 | 1 |
| 7 | yes | 2.7 | 51 | 1 |
| 8 | yes | 5.3 | 662 | 1 |
| 9 | yes | 2.0 | 41 | 1 |
| 10 | yes | 24.4 | 2323 | 2 |
| 11 | yes | at least 5.6 | 1900 | 13 |
| 12 | yes | 2.9 | 781 | 11 |
| 13 | yes | 6.6 | 2354 | 9 |
| 23 | yes | 2.5 | 27 | 1 |
| native1 | yes | 6.3 | 12 | 1 |
| native2 | no | 5.9 | 40 | 1 |
| native3 | no | 51.4 | 347 | 1 |
| depths | yes | 8.8 | 38 | 3 |
| 14 | no | 9.0 | 29 | 4 |
| 15 | yes | 2.0 | 26 | 2 |
| 16 | no | 189.0 | 2874 | 8 |
| 17 | no | at least 32.2 | 359 | 2 |
| 18 | no | 19.2 | 23 | 1 |
| 19 | no | 1.7 | 8 | 3 |
| 20 | yes | 25.0 | 810 | 8 |
| higher | yes | 21.4 | 596 | 3 |
| 21 | no | 2.8 | 655 | 1 |
| 24 | no | 38.9 | 867 | 1 |
| ring | no | 6.4 | 19 | 1 |
| 22 | no | 5.9 | 38 | 1 |
| 25 | no | 1.6 | 15 | 5 |
| 26 | yes | 12.8 | 1112 | 4 |
| 27 | no | 4.5 | 7 | 1 |
| 28 | no | 1.6 | 2 | 1 |
| 29 | no | at least 2.7 | 5466 | 13 |
| 30 | no | 0.4 | 24 | 1 |
| 31 | no | 2.1 | 7 | 2 |
| 32 | yes | 1.5 | 9 | 2 |
| R1 | no | 0.3 | 1 | 1 |
| R3 | no | 0.1 | 1 | 1 |
| R4 | no | 0.2 | 1 | 1 |
| fd | no | 3.8 | 20 | 1 |
| pencil | no | 2.5 | 9 | 1 |
