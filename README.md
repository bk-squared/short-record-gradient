# Delayed Convergence of S-Parameter Sensitivities to Design Parameters in FDTD Simulations

**Start with [the reproduction guide](REPRODUCE.md).** It gives the single command for the distributed data,
solver setup, ordered [study commands](sim/README.md) and clean-clone rerun dates.
The [letter figures](figures/letter/README.md) use only the numerical tables under `data/letter/`.

Numerical data and scripts for the IEEE Transactions on Microwave Theory and Techniques paper by B. Kim,
[arXiv:2610.28496](https://arxiv.org/abs/2610.28496).
Large time-domain responses are not distributed. Figures and tables can be regenerated from the reduced data without a solver.

See [Figures and tables](REPRODUCE.md#figures-and-tables) for the scripts, data files and studies
behind Figs. 1–9 and Tables I–III. [Changes](CHANGES.md) lists the numerical corrections and new studies.

## Additional tables and text checks

| Comparison | Script | Distributed data, relative to `data/` | Simulation inputs |
|---|---|---|---|
| Run-parameter table (not printed) | `tables/run_parameters.py` | `run_parameters.csv`, `error_every_step/`, `one_pole_dense/` | run settings as stated in the paper and the response letter, collected in one table; not extracted from the simulation inputs |
| Stops by record (not printed) | `tables/stops_by_record.py` | `table2/{combined.csv,case2_samecount.json,samecount.json}` | `sim/native_stops/` |
| Extra energy-stop table | `tables/energy_stops_extra.py` | `energy_stop_cavity_{stops,extra,energy}.csv` | `sim/end_criteria/` |
| Five port couplings at selected times (not printed) | `tables/coupling_five_wires.py` | `coupling/n11_cells.csv`, `table2/combined.csv` | `sim/extrapolation/`, `sim/native_stops/n8_run.py` |
| Sections III-A, III-D and IV-A, sensitivity error at every time step | `tables/text_values.py` | `error_every_step/` | [Cavities](sim/cavity_rfx/README.md), [study 36](sim/error_every_step/README.md) |
| Sections VII-A and VIII-B, single-pole optimum | `tables/text_values.py` | `one_pole_dense/` | [study 37](sim/one_pole_dense/README.md) |
| Section V-C, coupled-resonator filters | `tables/text_values.py` | `coupled_resonator_filters/errors.csv` | `sim/coupled_resonator_filters/` |
| Restored second term at six times | `sim/extrapolation/n11_restored_term.py` | `extrapolation/restored_term.csv` | [Study 34](sim/extrapolation/README.md) |
| Additional openEMS port comparison | `sim/openems/port_extrapolation.py` | `extrapolation/openems_port.csv` | [Study 35](sim/openems/README.md) |

[Study 38](sim/extrapolation_dense/README.md) supplies additional simulation times for Section VI in
`data/extrapolation_dense/`. [Study 39](sim/patch_methods/README.md) compares forward AD, the discrete
adjoint and central differences on the patch at the same times. Its output requires the patch records of study 23.

## Check the distributed data

Run from the repository root.

```sh
uv run --no-project --with scienceplots --with numpy --with matplotlib --with scipy python tools/regenerate.py --check
```

The command renders all Python figures, checks table and text quantities at their printed precision,
and compares regenerated data with the distribution using the tolerances in the reproduction guide. It lists text quantities that require a solver rerun.
The additional six-cell pencil check uses `data/coupling/n11_cells.csv`, never the superseded predecessor CSV.

See [software environments](environments/README.md) for recorded versions and [simulation folders](sim/README.md)
for their instructions. `tables/text_values.csv` gives each text quantity, printed value, data field and reduction,
closed-form formula or required simulation folder. `tables/text_values.py` executes its numerical recipes.
The table and figure scripts also check the quantities they display. A plain value is compared at its printed precision.
The checker compares an inequality against the unrounded value.

The magnitude error at the −50 dB energy stop is 0.082513 dB, printed as 0.08 dB.
Algebraic coefficients, equation indices, mode subscripts, section/figure numbers, bibliographic years and identifiers
are not experimental text quantities. Experimental input settings are listed as requiring the relevant simulation.

Each Python figure writes PDF and PNG files under `figures/out/`. Compile the two geometry drawings separately with LaTeX.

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
