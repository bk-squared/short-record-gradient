# PEC cavity and forward-mode sensitivities

Figs. 4 and 7 and Tables I and III use the wire-coupled PEC cavity. The two loaded Q values are about 2607 and 5025.
This folder contains the acquisition, port reconstruction, pole identification and finite-duration analysis.
Use rfx `fdcbad7`, JAX 0.10.2, NumPy 2.4.6 and SciPy; see [the rfx environment](../../environments/rfx.md).
Fields and tangents use float32; host fitting and DFT reduction use NumPy arithmetic. A CUDA GPU is required
by the full acquisition. Hardware model and total wall time of the full original run were not recorded in the
available local job files. Stored per-record times are present in the H-table JSONs, but are not end-to-end times.

From the repository root, after installing rfx from `software/rfx-cavity`:

```sh
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python sim/cavity_rfx/h_run.py --boards 2 --out runs/cavity --product-max-tau 0.2 --rfx-checkout software/rfx-cavity
python sim/cavity_rfx/h_analyse.py --boards 2 --source runs/cavity --out runs/cavity-analysis --rfx-checkout software/rfx-cavity
```

The published tables hold the results of the solver's extrapolation path up to 0.2 decay times. Board 2 was run with
`--product-max-tau 0.2`; on board 1 the record of 0.5 decay times (71,547 steps) was refused for memory on a 24 GB card,
and the table marks it as not run. `tools/chains.json` uses 0.2 for both boards, which computes every result the tables
hold. With 0.5, a rerun on 2026-12-14 completed the board-1 record on a 48 GiB card and ran out of memory there on the
board-2 record (137,889 steps).

The first command selects the weakly coupled cavity, identifies its mode on a 48 ns pilot, fixes the frequency grid,
measures the repeat-run floor, acquires a 16-decay-time reference and the finite-duration responses, and attempts
extrapolation through half a decay time. It already invokes an analysis within its own output root.
The second command explicitly re-reads those records and writes a separate analysis. Neither requires scheduler variables.
To acquire both cavities, change `--boards 2` to `--boards 1 2` in both commands.

The first step writes `h_run.json`, `board_2/plan.json`, `bins_hz.txt`, `bins.json`, `floor.json`,
`reference.npz`, `reference.json`, and per-duration `record_*.npz` / `product_*.json` outputs.
The reduction writes `board_2/h_tables.json` and `board_2_collected.json` under its output root.
The former corresponds to `data/H_board2_h_tables.json`. Compare the direct-DFT error at global frequency index 60,
not the minimum ratio over frequencies. The independently identified resonance lies at that index.
The figures reconstruct the acquisition grid from `data/cavity_bins_{1,2}.json` and select by frequency distance.
For the cavity error-to-estimate ratios, compare to 0.02 absolute ratio in the one-to-eight-decay-time range;
check that the repeat-run floor and reference difference remain below the reported truncation errors.

The historical board-1 correction is represented by the supplied analysis/status code, described below.
The D1 CSV generator and its small numerical inputs are now supplied and checked byte for byte. The corrected pencil comparison of Section VI-D
is [the extrapolation study](../extrapolation/README.md), not the predecessor CSV.

The `e1_*`, `e2_*` and `e4_*` modules provide scene construction, plain and completed DFTs and tangent reconstruction;
`h_smoke.py` profiles scene construction. A CPU smoke run shortens the pulse and record and is not a paper comparison.
`g1_other_modes.py` reads both cavity references and the dielectric-Q cavity acquisitions to reduce TM210/TM120;
its additional path arguments are described below. `t_stage2.py` reads previously acquired records and their references.

| Argument | Meaning | Expected artifact | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--rfx-checkout` | External source used by scene helpers | Public rfx checkout | External checkout | `fdcbad7` | `software/rfx-cavity` |
| `--out` | Acquisition or analysis destination | New directory | Current command | Current companion scripts | `runs/cavity` |
| `--source` | Read-only acquisition directory | `h_run.json` and `board_1` / `board_2` folders | `h_run.py` | Same acquisition | `runs/cavity` |
| `--boards` | Cavity cases; 1 is Q 2607, 2 is Q 5025 | One or both integers | User setting | rfx `fdcbad7` | `1 2` |
| `--product-max-tau` | Maximum duration for the solver's extrapolation path, in decay times | Number above zero and at most 0.5 | User setting | Current companion scripts | `0.2` in `tools/chains.json`; the script's default is `0.5` |
| `--cpu-smoke` | Short nonphysical plumbing test | Flag | User setting | Same source | Omit for paper results |
| `--worker`, `--steps` | Internal child acquisition case and step count | Case number and integer | Parent acquisition | Same source | Do not set in the parent command |
| `--product-not-run` | Explicit missing extrapolation result with step count and reason | Two strings per occurrence | Existing acquisition status | Same source | Omit when all planned outputs exist |

The geometry is set in `e4_scene.py`: 24 x 23 x 10 mm, 0.5 mm cells, fill epsilon_r=2.2,
loss specified at 9.5 GHz, 50 ohm wire port at (6,7.5,0) mm and three field probes.
`h_run.py` selects wire lengths 1.0 and 0.5 mm, dielectric-Q inputs 4758.567 and 8402.165,
and the union of 5–25 ns and 0.1, 0.2, 0.5 decay times for completion.
The loaded Q and realized dielectric loss are measured outputs, not those dielectric-Q input values.

## D1 numerical reduction

The original per-simulation-time pole, residue and sensitivity JSONs are in `data/d1_inputs/`.
They are numerical reductions, not time-domain samples. On a copy of that directory:

```sh
cp -R data/d1_inputs runs/d1
python sim/cavity_rfx/d1_summarize.py --inputs runs/d1
cmp runs/d1/gradients_and_witness.csv data/d1_tm110_gradients.csv
```

Create `runs/` first. The five CSV calculations are the original reduction; report and working-note output was removed.
`tools/regenerate.py --check` performs this reduction in a temporary directory and checks every byte.
The board-1 analysis correction is already in `h_analyse.py`: `product_status` preserves explicitly unavailable
product results, `declaration_tables` writes all five tables, and `--source` separates acquisition and analysis.
For the historical board-1 input, the `--product-not-run` option takes the step count and the exact saved status string
as required by the script; a fresh acquisition must use its actual status. The original missing product calculation
was a memory refusal, not a fabricated numerical result.

For a separate replay of that specific historical refusal only, use

```sh
python sim/cavity_rfx/h_analyse.py --source runs/cavity --out runs/historical --boards 1 --rfx-checkout software/rfx-cavity --product-not-run 71547 'not run: out of memory on a 24 GB card (RTX 4090) at 71,547 steps; RESOURCE_EXHAUSTED allocating 1.35 GiB'
```

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. 4 and Tables I, III

Acquire floor repeats, reference, plain rungs and completion products for both boards. Match the measured TM110 and duration grid before comparing the two H tables. The TM110 band holds the bins within five half-widths of the identified resonance. The bins at exactly five half-widths lie on that edge, so the last bit of the identified frequency decides whether they are included: a rerun on board 2 kept 61 bins where the distributed table has 59. The values at every common bin, including the resonance bin the figures read, are unchanged.

```sh
python tools/run_study.py --list 1
python tools/run_study.py 1
```

This stage uses rfx fdcbad7 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `h_run.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `H_board1_h_tables.json`, `H_board2_h_tables.json`. After a successful run in a disposable clone, `python tools/reduce_study.py 1 --out data` installs these files for the readers.

### Fig. 4 and Table I, higher modes

Study 2 reads the references from study 1 for the two cavities of Table I (H1 and H2).
It also simulates the two cavities of Section IV-A in which TM210 lies beside a slower TM120.
These use a 1.5 mm wire and dielectric Q of 1000 and 3000. The Meep cavity is a separate study.

```sh
python tools/run_study.py --list 2
python tools/run_study.py 2
```

This stage uses rfx fdcbad7 on GPU, rfx fdcbad7 on CPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (1). The first command displays the expanded sequence without starting a solver.

The commands below show the acquisition and analysis after study 1. Run the first two in the GPU
environment and the next two on CPU. For each cavity, `--record-tau-d` sets the record length in
units of the dielectric decay time Q_d / (π × 9.5 GHz). Its default is 8. Study 2 uses 17.

```sh
python sim/cavity_rfx/e4_run.py --q-d 1000 --record-tau-d 17 --out runs/e4/q1000
python sim/cavity_rfx/e4_run.py --q-d 3000 --record-tau-d 17 --out runs/e4/q3000
python sim/cavity_rfx/repole.py --source runs/e4 --out runs/e4/e4_poles.json
python sim/cavity_rfx/g1_other_modes.py --poles runs/e4/e4_poles.json --out runs/round7_results
```

`repole.py` identifies TM110, TM210 and TM120 from the port voltage and current of each
`e4_record.npz` over 2–150, 6–220 and 10–120 ns. Each window ends by 90% of the record length.
The script requires the decay rates from the three windows to agree with the first to within
0.25%. It writes the first window's complex poles as real and imaginary pairs keyed by dielectric Q.
`g1_other_modes.py` uses the same poles for both parameters. It compares the sensitivity after 12
decay times of the slowest mode with that at the end of the record and requires at least 16 decay
times for its counted results.

Fig. 4 and Table I read only H1 and H2 from `cavity_other_modes.csv`. The E4-Q1000 and E4-Q3000
rows are the added cavities, and `e4_poles.json` holds their poles. Compare a rerun by the `ratio` column at the same
time, mode and parameter, to within 0.001. Two runs from clean copies on 2026-12-30, on the same
machine, gave identical values in all 144 rows; another GPU model was not tried. After a successful run in a disposable clone,
`python tools/reduce_study.py 2 --out data` installs the table.
Keep both records for [study 36](../error_every_step/README.md). Its comparison at every time step
uses the original reference lengths of 499104 and 1128257 samples, respectively, corresponding
to 15.6 and 14.0 decay times of TM110. These are prefixes of the longer records used here.

### Fig. 7, cavity extrapolation

Replay the two-channel and five-channel fits from H records with the shared diagnosis code. A fresh run records its own device status. The historical exception at 71547 steps is in data/H_board1_h_tables.json and applies only to a replay of that acquisition.

```sh
python tools/run_study.py --list 18
python tools/run_study.py 18
```

This stage uses rfx f5271a on CPU, NumPy, SciPy and the plotting environment on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (1, 3, 7). The first command displays the expanded sequence without starting a solver.

Order of operations follows `diagnose.py` → `d1_summarize.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `d1_tm110_gradients.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 18 --out data` installs these files for the readers.

The rows of `d1_tm110_gradients.csv` with method `stored_product_float32` come from the GPU completion products of study 1. Those products sum in float32, and the order of the sums differs between GPU models, so a fresh run does not repeat them bit for bit. Two reruns of study 1 on 2026-12-14 and 15, one on an NVIDIA H200 and one on an RTX A6000, gave product gradients that differ by up to 2e-3 of the largest gradient. A rerun of study 18 on the H200 products reproduced the rows with methods `P` and `P+F` within a relative difference of 4e-8. Its `stored_product_float32` gradients differ from the distributed ones by at most 2.1e-3 of the gradient magnitude. Because the check compares each cell by itself, a small component shows a larger relative change: the largest was 5.5 % in the real part of the board-1, 5246-step `ln_eps_r` gradient, 41.6 against 44.1 for a gradient of magnitude 1334, whose error against the reference is 98 %. `tools/regenerate.py --check` therefore reports `MISMATCH data/d1_tm110_gradients.csv` after such a rerun. Every table, figure and text value the paper takes from this file agreed at its printed precision.
