# Reproduce the comparisons

## 1. Check the distributed data without a solver

From the repository root, run:

```sh
uv run --with scienceplots --with numpy --with matplotlib --with scipy python tools/regenerate.py --check
```

This command calculates the tables, checks the figure-associated quantities and the text-value recipes, renders
all Python figures, and regenerates the small derived CSV/JSON/raster products for byte comparison with `data/`.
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

## 2. Regenerate a result with a solver

Install the [separate solver environments](environments/README.md) first. Run commands from this repository's root
unless a folder explicitly says otherwise. Use new `runs/` output folders and preserve the distributed `data/` files.
All resource limits below are original requests or recorded per-calculation timings, not guaranteed runtimes on another machine.
“Not recorded” means no measured cost was available in the retained files. No solver rerun is part of the data check.

| Paper item | Folder | Solver | Rough cost and input status | Instructions |
|---|---|---|---|---|
| Fig. 4 cavity; Fig. 7; Tables I, III | `sim/cavity_rfx/` | rfx `fdcbad7`, JAX 0.10.2 | GPU; 12/16-decay-time references and duration sweep; full original cost not recorded; exact board-1 and Fig. 7 generator gaps | [Cavity](sim/cavity_rfx/README.md) |
| Fig. 4 Meep; Tables I, III | `sim/meep_2d/` | Meep 1.34.0 | 8 CPU cores/32 GiB in original completion allocation; tutorial/reference metadata missing | [2-D cavity](sim/meep_2d/README.md) |
| Fig. 4 patch/notch; Table III patch | `sim/patch_notch_rfx/` | rfx `7ae9716`, JAX 0.10.2 | GPU references and duration sweeps; total time not recorded | [Patch and notch](sim/patch_notch_rfx/README.md) |
| Fig. 4 openEMS; Section VI-E | `sim/openems/` | openEMS 0.37.0, CSXCAD 0.7.0 | 8 CPU cores/32 GiB; original two-hour limit per calculation, wall time not recorded; tutorial then cavity or patch | [openEMS](sim/openems/README.md) |
| Fig. 5 and Table II | `sim/end_criteria/` | rfx `fdcbad7` | GPU energy/tangent acquisition; exact spectra collection inputs incomplete | [Stopping criteria](sim/end_criteria/README.md) |
| Fig. 5 setup support | `sim/end_criteria/r21_support/` | rfx `fdcbad7` | Imported geometry/profile helper, no independent paper result | [Setup helper](sim/end_criteria/r21_support/README.md) |
| Fig. 6 stopping times of each solver's criteria | `sim/native_stops/` | rfx, Meep, openEMS | Independent rfx chain: 24 GiB GPU, 6 CPU, 32 GiB RAM, 2.26 million steps; other case preparation incomplete | [Stopping criteria in three solvers](sim/native_stops/README.md) |
| Section VI-C/D corrected pencil and robustness | `sim/extrapolation/` | rfx identification, JAX/SciPy | CPU float64; large identifications requested 192 GiB; direct preparation restored; historical pinned diagnosis remains excluded | [Extrapolation](sim/extrapolation/README.md) |
| Section VI-D predecessor only | `sim/round35_extrapfd/` | rfx `f5271ac350`, JAX | CPU; cost not recorded; superseded dependency, pinned diagnosis contains private paths | [Earlier differences](sim/round35_extrapfd/README.md) |
| Section VI-D predecessor only | `sim/round36_pencilad/` | rfx `f5271ac350`, JAX | CPU; cost not recorded; superseded six cells, not the paper result | [Earlier pencil derivative](sim/round36_pencilad/README.md) |
| Table I reference floors | `sim/table1/` | rfx/NumPy/SciPy | Large native references; small reference inputs restored; native arrays required | [Reference floors](sim/table1/README.md) |
| Section IV-D and Appendix | `sim/meep_fd_adjoint/` | Meep 1.34.0 with adjoint interface | 8 CPU/16 GiB; q1000 one-duration entry 15.38 s, total not recorded; independent q1000 chain | [Adjoint comparison](sim/meep_fd_adjoint/README.md) |
| Fig. 8(a), Section IV-C/VII-A | `sim/filter_one_pole/` | rfx `4c7bbf2`, JAX | Original optimization H200; 80 updates and long references; scan preparation incomplete | [Single-pole optimization](sim/filter_one_pole/README.md) |
| Sections VII-A/VIII-C fitted maxima | `sim/single_pole/` | rfx and separate CPU identification | Three meshes; original local-fit allocation 2 CPU/4 GiB; initial and placement inputs restored; historical source-pair manifest absent | [Refined single-pole meshes](sim/single_pole/README.md) |
| Fig. 8 square filter | `sim/two_pole_square/` | rfx `4c7bbf2` | GPU optimization plus long endpoint records; qualification JSON and generator supplied | [Square two-pole filter](sim/two_pole_square/README.md) |
| Fig. 3(b), Fig. 8 circular filter | `sim/two_pole_circular/` | rfx, Meep, openEMS | 18 couplings per solver and long references; fixed lines supplied; result-root collector provided | [Circular filter](sim/two_pole_circular/README.md) |
| Section VII-B other initial designs and step sizes | `sim/twopole_square/` | rfx `4c7bbf2` | Original continuation: A6000, 4 CPU/16 GiB, two-hour limit; qualification and reference paths supplied | [Other initial designs](sim/twopole_square/README.md) |
| Fig. 9, Section VII-B/C/D | `sim/twopole_model/` | NumPy/SciPy; no solver | Small synthesis CSV is CPU-only; extended dense scan is separate and cost not recorded | [Analytical model](sim/twopole_model/README.md) |
| Sections II/IV residue and excitation timing | `sim/n2_residue_term/` | rfx/openEMS/CPU identification | Original reduction 8 CPU/16 GiB; prepared native input tree incomplete | [Residue contribution](sim/n2_residue_term/README.md) |
| Section V-C simulation time from the identified pole | `sim/n6_stop_rule/` | rfx `b56d5abaa7` identification plus acquisition solver | Example replay 10 CPU/88 GiB, 24-hour limit; single-pole source restored; compact path output absent | [Simulation time from the pole](sim/n6_stop_rule/README.md) |
| Section VIII-D ring field sensitivity | `sim/n7_ring/` | Meep 1.34.0 | CPU; full cost not recorded; tutorial/nominal commands given, Q 1682 mode checked in the distributed CSV | [Ring](sim/n7_ring/README.md) |
| Section VIII-C cavity mesh comparison | `sim/n9_three_mesh/` | rfx `fdcbad7` plus `b56d5abaa7` identification | Three meshes; full original cost not recorded; intermediate analysis inputs incomplete | [Cavity meshes](sim/n9_three_mesh/README.md) |
| Section VIII-C rank/noise limit | `sim/n9_three_mesh/diag_rank/` | CPU rfx identification | Large pole fits; measured cost and full original inputs not recorded | [Rank and noise](sim/n9_three_mesh/diag_rank/README.md) |
| Section VIII-C dielectric and port loss | `sim/n9_three_mesh/noport/` | rfx and CPU identification | Three meshes without port loading; full cost/input chain not established | [No-port cavity](sim/n9_three_mesh/noport/README.md) |
| Decay-rate identification on prefixes | `sim/n12_alpha_from_record/` | CPU identification; Meep for fresh traces | Example Meep allocation 8 CPU/64 GiB, 24-hour limit; six-record configuration supplied; native arrays required | [Identified decay](sim/n12_alpha_from_record/README.md) |
| Section IV-D double-precision AD/FD | `sim/n13_ad_differences/` | rfx `fdcbad7`, JAX 0.10.2 | Example difference allocation 8 CPU/8 GiB, two-hour limit; analysis manifest supplied; native arrays required | [AD and differences](sim/n13_ad_differences/README.md) |
| Sections III/IV finite-difference checks | `sim/n13_differences/` | Meep/openEMS/CPU identification | Multiple step sizes and references; full cost and original configuration missing | [Step checks](sim/n13_differences/README.md) |
| Reference/band reductions | `sim/numbers_recompute/` | NumPy/SciPy, rfx/JAX for some reductions | No new solver acquisition; original raw manifests/driver missing | [Band reductions](sim/numbers_recompute/README.md) |
| Section II formulas and shared helpers | `sim/common/` | NumPy; no solver | Imported helper modules | [Common calculations](sim/common/README.md) |

The native-stopping reductions use rfx `b56d5abaa7` on CPU with float64 after acquisition:
`4c7bbf2` acquires the single-pole filter but lacks the reduction's `rfx.ringdown._pencil` module.
The robustness reference worker likewise uses `b56d5abaa7`, separately from its earlier
`f5271ac350` extrapolation parent. Keep the acquisition and identification interpreters separate.

The rfx, Meep adjoint and openEMS instructions identify independent chains suitable for an initial verification run.
They are documented from original commands and script interfaces; a fresh solver execution has not yet been verified.

## 3. Remaining native-input limitations

The following gaps are closed: D1 CSV reduction from small numerical JSONs; the existing board-1 analysis/status
correction; direct robustness input preparation and its comparator; square qualification and its generator;
rfx/openEMS circular qualification and wall raster linkage; single-pole initial inputs and placements;
reference-floor and stopping-spectrum calibrations; the modal-weight generator; Meep tutorial receipt and old
adjoint source references with their generators; the six-record decay-rate configuration; the AD analysis manifest;
and the stored-number driver. Square and circular numerical reductions accept explicit result roots.
The ring's Q 1682 mode was already present in the distributed CSV and is now checked, as is the newly supplied
reverse-mode patch output. No native solver run is claimed by this source restoration.

Remaining limitations, with missing artifacts named:

- `diagnose.py` has been located, but its checksum-pinned bytes contain private machine paths and execution names;
  sanitizing it would violate the required checksum, so the historical pencil/native diagnosis route remains unavailable.
- The refined single-pole study still lacks its committed old/new source-pair manifest, native comparison trees and
  fitted-maximum tables; the restored initial-design and placement inputs do not substitute for those records.
- The changing-loss single-pole source is supplied under `sim/n6_stop_rule/a5b_*`, but no committed compact R/L/F
  numerical outputs were found, so the 0.44 time-step fraction and path-accuracy statements still require a solver.
- The full historical supervised robustness and higher-mode rank/noise paths lack their original measured planning
  receipts/comparison manifests; no complete clean input version was found in the committed sources searched.
- The historical finite-difference reliability table's `rows_config.json` and complete smaller-step native comparison
  trees were not found as committed distributable inputs; they remain explicitly named gaps.
- The all-case stopping reduction still needs its exact historical board/patch comparison trees and native logs;
  the restored modal-weight reduction requires those energy samples rather than a reduced stop table.
- The stored-number audit additionally reads two historical Markdown working-note snapshots, which are excluded
  by the repository design; its numerical reductions are supplied separately for the data-only checks.
- Raw time-domain arrays, often over 100 MB each, are excluded and must be regenerated with the supplied acquisition
  code; external source checkouts and solver installations are described in the environment and folder instructions.
- Results cited from other papers, including their original step counts and optimized-notch depths, are external evidence.

The extended dense Chebyshev JSON is not distributed but can be regenerated by its analytical script.
The text-value checker now performs 148 checks (126 from data and 22 from closed forms); 110 quantities remain
solver-only. Missing settings and unrecovered numerical records are not converted to successful checks by transcription.
