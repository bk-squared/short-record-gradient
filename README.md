# Delayed Convergence of S-Parameter Sensitivities to Design Parameters in FDTD Simulations

Data, scripts, and simulation inputs of the paper by B. Kim, IEEE Transactions on Microwave Theory and Techniques
([arXiv:2610.28496](https://arxiv.org/abs/2610.28496)).

When a design parameter shifts a resonance, the sensitivity of an S-parameter converges later than the S-parameter itself.
This repository holds the data behind every figure and table of the paper, the scripts that draw them,
and the simulations in [rfx](https://github.com/bk-squared/rfx), [Meep](https://github.com/NanoComp/meep), and
[openEMS](https://openems.de) that produced the data.

## Quick start

The figures and tables need only Python. No solver is required.

```sh
git clone https://github.com/bk-squared/short-record-gradient
cd short-record-gradient
uv run --no-project --with scienceplots --with numpy --with matplotlib --with scipy python tools/regenerate.py --check
```

The command draws the figures into `figures/out/`, computes the tables, and compares both, and the values quoted in the text,
with the distributed data.

## Figures and tables

| Item | Content | Script | Studies |
|---|---|---|---|
| Fig. 1 | Single damped mode | [fig_concept.py](figures/fig_concept.py) | — |
| Fig. 2 | Test structures | [fig_structures.tex](figures/tikz/fig_structures.tex) | 1, 3, 7 |
| Fig. 3 | Design structures | [fig_filter.tex](figures/tikz/fig_filter.tex) and [fig_circ_cavity.py](figures/fig_circ_cavity.py) | 8 and 13 |
| Fig. 4 | Sensitivity error and estimate | [fig_floor.py](figures/fig_floor.py) | 1, 2, 3, 5, 7, 8 |
| Fig. 5 | Cavity stopping times | [fig_end_criteria.py](figures/fig_end_criteria.py) | 15 |
| Fig. 6 | Errors at 63 stops | [fig_stops.py](figures/fig_stops.py) | 14 |
| Fig. 7 | Late-time extrapolation | [fig_extrapolation.py](figures/fig_extrapolation.py) | 1, 17, 18 |
| Fig. 8 | Optimum under truncation | [fig_optimum_pair.py](figures/fig_optimum_pair.py) | 8, 9, 11, 13 |
| Fig. 9 | Two-pole Chebyshev synthesis | [fig_synthesis.py](figures/fig_synthesis.py) | 30 |
| Table I | Test cases | [table1_solvers.py](tables/table1_solvers.py) | 2, 3, 5, 7, 19 |
| Table II | Errors at the stopping time | [table2_stops.py](tables/table2_stops.py) | 15 |
| Table III | Simulation time with extrapolation | [table3_cost.py](tables/table3_cost.py) | 3, 7, 19, 38 |

The numbers in the last column are the [simulation studies](sim/README.md) behind each item. The
[reproduction guide](REPRODUCE.md#figures-and-tables) lists the data files. The values quoted in the text are in
[`tables/text_values.csv`](tables/text_values.csv), each with its data file and formula.

## Simulations

After the [environment setup](REPRODUCE.md#2-run-the-simulations), one command runs a study with everything it depends on:

```sh
python tools/run_study.py 9
```

The [reproduction guide](REPRODUCE.md) describes the setup and gives the time and memory of each study.

## Contents

| Folder | Content |
|---|---|
| [`data/`](data) | Numerical data of the figures, tables, and text |
| [`figures/`](figures) | Figure scripts, with [supplementary plots](figures/supplementary/README.md) |
| [`tables/`](tables) | Table scripts and the values quoted in the text |
| [`sim/`](sim/README.md) | Simulation inputs, one folder per study |
| [`environments/`](environments/README.md) | Software versions and setup |
| [`tools/`](tools) | Commands that run the studies and check the data |

Time-domain records are not included because of their size; the studies regenerate them.
[`MANIFEST.csv`](MANIFEST.csv) lists the size and checksum of every file, and [`CHANGES.md`](CHANGES.md) the changes since its first release.

## License

MIT, copyright 2026 B. Kim. The solvers and their tutorials are distributed by their own projects under their own licenses.
