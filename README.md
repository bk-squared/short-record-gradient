# Delayed Convergence of S-Parameter Sensitivities to Design Parameters in FDTD Simulations

**Start with [the reproduction guide](REPRODUCE.md).** It gives the single command for the distributed data,
solver setup, ordered [study commands](sim/README.md) and clean-clone rerun dates.
The [letter figures](figures/letter/README.md) use only the numerical tables under `data/letter/`.

Numerical data and scripts for the IEEE Transactions on Microwave Theory and Techniques paper by B. Kim,
[arXiv:2610.28496](https://arxiv.org/abs/2610.28496).
Large time-domain responses are not distributed. Figures and tables can be regenerated from the reduced data without a solver.

| Paper item | Script | Distributed data, relative to `data/` | Simulation inputs |
|---|---|---|---|
| Fig. 1 | `figures/fig_concept.py` | closed form | none |
| Fig. 2 | `figures/tikz/fig_structures.tex` | scene dimensions in the drawing | `sim/cavity_rfx/e4_scene.py`, `sim/meep_2d/xm_meep.py`, `sim/patch_notch_rfx/g8_e1_scene.py`; notch geometry in the public rfx cross-validation test |
| Fig. 3(a) | `figures/tikz/fig_filter.tex` | scene dimensions in the drawing | `sim/filter_one_pole/` |
| Fig. 3(b) | `figures/fig_circ_cavity.py` | `two_pole_circ_wall_mask.npy` | `sim/two_pole_circular/r32_rfx_scene.py` |
| Fig. 4 | `figures/fig_floor.py` | `H_board{1,2}_h_tables.json`, `cavity_other_modes.csv`, `meep_law_round5.csv`, `meep_law_round6_q3000.csv`, `patch_law.csv`, `notch_law.csv`, `openems_law.csv`, `detuning_per_bin.csv` | `sim/cavity_rfx/`, `sim/meep_2d/`, `sim/patch_notch_rfx/`, `sim/openems/`, `sim/filter_one_pole/` |
| Fig. 5 | `figures/fig_end_criteria.py` | `energy_stop_cavity_s11_gradient.csv`, `energy_stop_cavity_stops.csv`, `stop_summary.csv`, `stop_spectra_cavity_fine.csv` | `sim/end_criteria/` |
| Fig. 6 | `figures/fig_stops.py` | `table2/{combined.csv,case2_samecount.json,samecount.json}` | `sim/native_stops/` |
| Fig. 7 | `figures/fig_extrapolation.py` | `H_board2_h_tables.json`, `d1_tm110_gradients.csv`, `coupling/n11_cells.csv` | `sim/cavity_rfx/`, `sim/extrapolation/` |
| Fig. 8 | `figures/fig_optimum_pair.py` | `onepole_scan_round39.csv`, `two_pole_circ_scan.csv`, `two_pole_circ_optimum.csv`, `two_pole_circ_optimum_4p6tau.json`, `two_pole_square_loop.csv`, `dl2_final_designs.csv` | `sim/filter_one_pole/`, `sim/two_pole_circular/`, `sim/two_pole_square/` |
| Fig. 9 | `figures/fig_synthesis.py` | `twopole_model/synthesis_designs.csv` | `sim/twopole_model/synthesis_designs.py` |
| Table I, with the pole shift of each step, the simulation times counted and the reference of each case | `tables/table1_solvers.py` | `table1/cavity_tm110_floor.json` and Fig. 4 inputs | `sim/table1/` and Fig. 4 simulation inputs |
| Table II | `tables/table2_stops.py` | `energy_stop_cavity_{stops,extra,energy,s11_gradient}.csv`, `stop_summary.csv`, `dft_stop_cavity.json` | `sim/end_criteria/` |
| Table III | `tables/table3_cost.py` | `table1/cavity_tm110_floor.json`, `d1_tm110_gradients.csv`, `coupling/n11_cells.csv`, `table3/*completion*.csv` | `sim/cavity_rfx/`, `sim/extrapolation/`, `sim/meep_2d/`, `sim/patch_notch_rfx/` |
| Run-parameter table (not printed) | `tables/run_parameters.py` | `run_parameters.csv` | run settings as stated in the paper and the response letter, collected in one table; not extracted from the simulation inputs |
| Extra table: stops by record; not printed | `tables/stops_by_record.py` | `table2/{combined.csv,case2_samecount.json,samecount.json}` | `sim/native_stops/` |
| Extra energy-stop table | `tables/energy_stops_extra.py` | `energy_stop_cavity_{stops,extra,energy}.csv` | `sim/end_criteria/` |
| Extra port-coupling table (Section VI-D; not printed) | `tables/coupling_five_wires.py` | `coupling/n11_cells.csv`, `table2/combined.csv` | `sim/extrapolation/`, `sim/native_stops/n8_run.py` |

## Check the distributed data

From the repository root:

```sh
uv run --with scienceplots --with numpy --with matplotlib --with scipy python tools/regenerate.py --check
```

The command renders all Python figures, checks table and text quantities at their printed precision,
and compares regenerated data projections byte for byte. It lists text quantities that require a solver rerun.
The additional six-cell pencil check uses `data/coupling/n11_cells.csv`, never the superseded predecessor CSV.

See [software environments](environments/README.md) for recorded versions and [simulation folders](sim/README.md)
for their instructions. `tables/text_values.csv` gives each text quantity, printed value, data field and reduction,
closed-form formula or required simulation folder. `tables/text_values.py` executes its numerical recipes.
It excludes values already checked by table and figure-value scripts. Non-strict inequalities are compared after rounding the computed value to the printed decimal place;
strict inequalities use the unrounded value. This checks the stated precision, not additional significant digits.
Algebraic coefficients, equation indices, mode subscripts, section/figure numbers, bibliographic years and identifiers
are not experimental text quantities. Experimental input settings are listed as requiring the relevant simulation.

Each Python figure writes PDF and PNG files under `figures/out/`. The two geometry drawings require LaTeX:

```sh
mkdir -p figures/out
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=figures/out figures/tikz/fig_structures.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=figures/out figures/tikz/fig_filter.tex
```

Install the TeX packages `standalone`, `tikz`, `times` and `amsmath`. The Python check does not compile these drawings.

## Files and checksums

In file and field names, `board1` and `board2` (`H1`, `H2`) are the two rfx cavities of Table I, with loaded Q of 2607 and 5025.
`data/sources/` supplies the input projections for derived figure/table CSVs. `tools/regenerate.py --check`
never rewrites distributed data. Its optional source-sanitation checks require separately supplied original files;
they are not needed to reproduce plots or calculate numerical quantities from the distribution.
`tools/transformations.json` and `tools/study_projections.json` describe those transformations.
`MANIFEST.csv` lists the byte size and SHA-256 of every distributed file except itself.
Generated plots, Python caches and simulation outputs are excluded from the distribution.

The code and numerical data are MIT licensed, copyright 2026 B. Kim. External solvers and tutorial sources
remain in their own installations under their own licenses.
