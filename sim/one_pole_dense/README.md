# Single-pole optimum on three meshes

Sections VII-A and VIII-B compare the maximum of the truncated objective with the maximum on the full record.
The objective sums the squared magnitude of S21 at the target frequency and one half-width to either side,
with weights 1 at the target and 1/2 on each side. The three meshes have cell sizes of 0.5, 0.25 and 0.167 mm.

## Run from a clean clone

Follow the [solver setup](../../REPRODUCE.md). Run these commands from the companion root.

```sh
python tools/run_study.py --list 37
python tools/run_study.py 37
```

The first command lists the steps. The second runs [study 10](../single_pole/README.md) first.
If its three placements are already available under `runs/single/<mesh>/initial/placement_<mesh>.json`,
run `python tools/run_study.py --only 37`. The mesh names are `0p5`, `0p25` and `0p167`.

1. `sweep.py` uses rfx 4c7bbf2 on a GPU. It simulates the nine designs of each placement using
   the 16 permittivities of arm B in [arms.json](../single_pole/inputs/arms.json) plus the shift of each design.
   It accumulates S21 every 16, 32 and 48 time steps, respectively (about 15 ps on each mesh), at the seven
   times used in study 10 and at the end of the record. Each design gives one file in `runs/one_pole_dense/`.
   The script reuses existing NPZ files, so use a fresh directory when changing inputs.
2. `judge.py` uses NumPy on a CPU. It reads those nine files per mesh and compares the objectives and shifts at
   the seven times with `data/supplementary/single_pole_meshes/<mesh>/readout.csv` and `fit.csv`. It evaluates the shift from 1 to 6.6
   decay times. The three- and five-point quadratic fits each use their own full-record maximum as reference.
3. `cause.py` uses the same records on a CPU. For each design and frequency it fits S21 with a constant
   plus the TM110 term. This comparison alone does not establish why the shift grows with refinement.

## Read the results

`data/one_pole_dense/` holds the following files per mesh.

| File | Quantity |
|---|---|
| `judge_<mesh>.json` | Number of times and failed fits, differences at the seven control times, signed shifts of largest magnitude with their times, and last times above each threshold |
| `curve_<mesh>.csv` | Time in decay times (`alpha_T`) and signed shifts in half-widths for both quadratic fits and a polynomial through all nine designs |
| `cause_<mesh>.json` | Shifts with and without the other terms of S21, the residual of the fit and its spectral peaks |

For the largest shift take the larger magnitude of `largest_3[0]` and `largest_5[0]` on each mesh.
The limits are 0.022, 0.031 and 0.039 half-width on the three meshes. To check 0.01 from two decay times,
use `last_above_0p01` in the full sweep summary. Every last crossing precedes two decay times and no fit failed.

`reduce.py` keeps every twentieth CSV line (counting the header), the first sample, the largest absolute
shifts from 1, 1.5 and 2 decay times and the last excursions above 0.01 and 0.016 half-width.
The JSON summaries use every evaluated time. A rerun keeps the full curves in `runs/one_pole_dense/`
and projects the summaries and sampled curves to `runs/reduced/data/one_pole_dense/`.
To install them for the readers in a disposable clone, run `python tools/reduce_study.py 37 --out data`.

## Rerun of 2026-12-30

All ten steps were repeated from a clean copy, with the record of study 10 from its own clean-copy rerun.

| Mesh | Largest difference in the JSON summaries | Largest difference in the distributed curve rows |
|---|---|---|
| 0.5 mm | 2e-15 half-width | 3e-12 half-width |
| 0.25 mm | 1.2e-12 half-width | 8e-12 half-width |
| 0.167 mm | none above rounding | 7e-13 half-width |

A rerun writes one to three more rows per curve (2399, 2560 and 2559 instead of 2398, 2558 and 2556).
The distributed curves were reduced from files that already held only every twentieth line after two decay
times; a rerun reduces the full curve and also keeps its largest shifts there. These are 0.0028, 0.0085 and
0.0097 half-width, against 0.0021, 0.0079 and 0.0097 in the distributed rows. All distributed rows recur, and
no value of the paper changes.
