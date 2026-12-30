# Differentiated extrapolation, coupling and robustness

Section VI-C varies the identification settings and adds noise. Section VI-D compares the derivative through the
matrix pencil with the derivative of a fitted exponential model at five wire depths. The pencil markers of Fig. 7 come from
`data/coupling/n11_cells.csv`, rows with `route=pencil`. The input reduction is `data/sources/n11_numeric.json`.
[Study 38](../extrapolation_dense/README.md) evaluates additional times for Sections VI-B to VI-D and Table III.

Use JAX and jaxlib 0.10.2, NumPy 2.4.6 and SciPy in [the rfx analysis environment](../../environments/rfx.md).
Acquisition uses float32 rfx `fdcbad7`; the later pole analysis uses a separate CPU float64 identification build.
The later identification is public rfx `b56d5abaa7`; the earlier extrapolation implementation uses `f5271ac350`.
The pencil and band checks verify the shared diagnosis module in `sim/common/`.
Use the recipes below for complete command lines and environment settings.
The distributed numerical checks are complete without these dependencies:

```sh
python tables/coupling_five_wires.py
python tables/pencil_values.py
python tables/text_values.py
```

Run from the repository root. These commands write standard output only. The pencil check compares all six corrected
cells with the numerical transcription (including 0.326 % at 25 ns) and fails on a discrepancy.

The numerical stages are: acquire cavity samples and tangents; identify the long-reference pole and DFT; vary the
identification setting on each retained prefix; compare the fitted and pencil derivatives; independently perturb the
samples along the saved tangent; and reduce the per-depth cells. The following sample acquisition is available:

```sh
python sim/cavity_rfx/h_run.py --boards 1 2 --out runs/cavity --product-max-tau 0.2 --rfx-checkout software/rfx-cavity
```

For the robustness analysis, `n3_arms.py --phase comparator` runs the nominal comparison;
`--phase arms` runs one-setting changes and noise seeds; `--phase reference` re-identifies the long reference.
The input is the prepared robustness directory, not the H-table JSON. Use `runs/cavity/board_2` from the acquisition above: it contains `plan.json`, `reference.npz`,
`record_275777.npz` and `bins_hz.txt`. These are written by `h_run.py`; there is no additional synthetic manifest.
The stored comparator is now supplied beside `n3_arms.py`. `direct_reference.npz` is written by that analysis.
The additional supervised process requires measured memory receipts; it is distinct from the direct sweep.
`n3_rung.py` performs individual settings and lengths and additionally requires the original memory-planning and
comparison JSONs. `n3_reference.py` performs the reference identification in a separate process.
`n11_study.py` performs a comparison, acquires a depth case, or evaluates perturbed responses.
`n11_readings.py` reduces those outputs to cells. No missing-input placeholder should be treated as a successful run.

## Whole-run robustness chain (large memory)

For the original single-process sweep (188 GiB observed), use CPU float64 with public rfx `f5271ac350` on PYTHONPATH. For 64 GiB, use study 16 below.

```sh
export JOB_ID=local
export PYTHONPATH="$PWD/software/rfx-extrapolation"
export N9_IDENT_PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
python sim/extrapolation/n3_arms.py --n3-arms-rfx-sha f5271ac350 --n3-reference-ident-sha b56d5abaa7 --data runs/cavity/board_2 --out runs/robustness --phase comparator
python sim/extrapolation/n3_arms.py --n3-arms-rfx-sha f5271ac350 --n3-reference-ident-sha b56d5abaa7 --data runs/cavity/board_2 --out runs/robustness --phase arms
python sim/extrapolation/n3_arms.py --n3-arms-rfx-sha f5271ac350 --n3-reference-ident-sha b56d5abaa7 --data runs/cavity/board_2 --out runs/robustness --phase reference
```

The parent `n3_arms.py` comparator and varied-setting stages use the earlier `f5271ac350`
extrapolation implementation. The reference stage launches a separate worker selected by
`N9_IDENT_PYTHONPATH`: public rfx `b56d5abaa7`, CPU float64. The explicit
`--n3-reference-ident-sha` records that worker revision and is forwarded to it.

The comparator must pass before varied settings are run. The direct runner creates its own reference DFT.
`n3_analyse.py` reduces the supervised per-simulation-time results; it needs `--comparison-node` to name the
machine whose cross-machine comparison is required, and its `--stored`, `--per-rung`, `--nodes`, `--out` paths.
`n3_long_prediction.py` is the original memory planner; its five relocated path-prefix arguments and
`--n3-memory-probe-record` identify actual measured receipts, not estimated successful runs.
`n3_memory_probe.py` supplies the original measurement stage. It accepts `--data` (the board-2 acquisition),
`--results` (the direct robustness outputs), `--steps 27578` or `55156`, `--out` (one measurement directory),
and `--analysis-revision` (the clean companion revision). It runs on Linux, reads N9_IDENT_PYTHONPATH,
MEMORY_LIMIT and the original execution-label environment key, and retains actual RSS measurements.
Its analytical `--estimate` mode does not require native data paths.
No full historical supervised sequence is claimed without the original guarded receipts and native samples.


## Pole pairing

The nominal reduced pencil eigenvalues are first filtered for finite, nonzero and admissible values.
`n11_rn.nominal_indices` maps their logarithms to the independently identified nominal poles by a
minimum-total-distance one-to-one assignment (`linear_sum_assignment`), and requires the retained counts to agree.
The finite-difference check does not reuse eigenvalue-array indices after a new eigendecomposition.
Each retained nominal eigenvalue has an open disk whose radius is limited by the distances to the other nominal
eigenvalues; `n11_rn.match_disks` requires exactly one finite nonzero perturbed eigenvalue in each disk.
It also requires the real part of the perturbed-to-nominal eigenvalue ratio to exceed 0.5. No candidate or more than
one candidate causes the comparison to be marked not formed. An ambiguous pairing is never resolved by array order.

The full re-identification comparison in `n11_routes.perturbed_step` additionally checks the retained pole count.
When it changes between nominal, plus and minus records, that central difference is undefined for the derivative
comparison. This is distinct from the nearest-partner lists in `pf_primal_diag.py`, which are diagnostics, allow
reuse and do not establish a differentiable pairing. Keep the nominal model order and selected poles fixed when
evaluating the derivative. The fitted-model derivative with probes does not differentiate an eigenvalue call.

## Inputs to the analysis

Every path below is relative to the working directory of its command. A missing preparation step is stated explicitly.
The two predecessor folders must remain present because these scripts import their functions.

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--rfx-checkout` | rfx cavity source and scene helpers | External checkout | `fdcbad7` | `software/rfx-cavity` |
| `--data` of `n3_arms.py` | Acquired board-2 samples, plan and frequency grid | `h_run.py`; reference DFT written by `n3_arms.py` | Original acquisition plus later identification | `runs/robustness-inputs` |
| `--out` | New per-setting or per-depth results | Current analysis stage | Current companion scripts | `runs/extrapolation` |
| `--n3-arms-rfx-sha` | Revision of the pole-fitting rfx source | External checkout | `f5271ac350` | `f5271ac350` |
| `--n3-reference-ident-sha`, `--n3-rung-ident-sha` | Revision of the independent identification source | External checkout | `b56d5abaa7` | `b56d5abaa7` |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### VI-C, settings and noise

Study 16 runs the comparator, then launches serial workers for the settings, noise-matched thresholds
and fixed thresholds. It identifies the reference independently and merges the results. The original
`--phase arms` command above remains available on a large host.

Use Linux with cgroup v2 for the 25 long fixed-threshold fits. They need
[memkind with libmemtier](https://github.com/memkind/memkind): `bash environments/setup.sh memtier` builds
release 1.14.0 and sets `N3_MEMTIER` in `software/env.sh` (install `autoconf automake libtool make g++ libnuma-dev` first);
or put a `libmemtier.so` of your own on the loader search path. Use a
disk-backed filesystem with at least 256 GiB free for `N3_SCRATCH` (default
`runs/robustness/scratch`). Avoid tmpfs. The scratch estimate allows about 30% above the
largest observed allocation footprint. Each worker releases its file before the next starts.
Paging can substantially increase runtime.

Run the analysis inside a job with a 56–64 GiB memory limit. If no limit of 64 GiB or less
is visible, the long worker uses a user systemd scope with `MemoryMax=56G`, which requires a
user systemd manager with memory control. Only those workers preload libmemtier. They check
that a JAX CPU buffer resides in a shared mapping in the scratch directory before fitting.
Use `--only 16` if study 1 has already acquired the records.

On a host where one process may use about 200 GiB, set `N3_MEMORY=plain` to run the long fits in memory, as the published fits were run: one 137,889-step fixed-threshold fit reached 188 GiB by itself. Then neither libmemtier nor the scratch file is used.

The disk-backed route has not yet completed a fit. Its first run (Linux, memkind 1.14.0, cgroup limit 64 GiB) ended with a segmentation fault in the first long fit, before any output, and the cause is not yet known. The December 2026 rerun ran with `N3_MEMORY=plain` under a 200 GiB limit; its long fits peaked at 189 GiB.

```sh
python tools/run_study.py --list 16
python tools/run_study.py 16
```

The estimated per-process peak is **about 56 GiB** in a 56 GiB scope. Budget 64 GiB for the
analysis. This is a planning estimate for the split run, not a measured peak. The comparator
previously used 10.9 GiB, settings and short noisy fits reached 43.4 GiB, and the matched
thresholds were projected below 25 GiB from the shorter fits. For the separate reference
worker the identification estimate is about 54 GiB for the full-band window from 2 to 3.2
decay times (about 15,730 decimated samples and five channels). Study 1 runs separately.

One 137,889-step fixed-threshold noise case reached 188 GiB by itself. The noise raises
the retained rank. In the second fit the 103,417 samples and five channels require about
15 GiB per complex128 derivative array at 2,000 poles. The projection, QR factors and
derivative temporaries coexist. Splitting the arms alone leaves those arrays in memory.
The long workers use the same operations on file-backed allocations so Linux can reclaim
pages under the memory limit. No samples, poles, seeds or witness fits are dropped.

Use `python tools/run_study.py --list 16` to see the commands. Each `--phase pieces --group`
invocation runs one arm per child. In the fixed group the first nine lengths and the longest
length run in separate processes. Each regenerates the full seeded draw before slicing.
Rerun the same command to resume completed rungs in the same environment. Use a fresh
output directory for different inputs. The merge requires the comparator, a usable reference,
and all ten lengths of all 72 arms.

In `summary.json`, `arms[].T_1percent_ns` uses the first passing suffix, with infinity for
no crossing. `median_T_1percent_ns` combines five seeds per level for each threshold.
`noiseless_poles_at_T_1percent` gives the range of pole counts at those crossings.
`accurate_noiseless_max` uses all accurate noiseless settings and lengths for the pole errors.

The numerical outputs include `runs/robustness/comparator.json`, `runs/robustness/noise_80_seed0_noise.json`, `runs/robustness/reference_check.json`, `runs/robustness/summary.json`.

Study 16 was rerun on CPU from a clean clone on 2026-12-17. Against the distributed `data/extrapolation/settings.csv` (42 arms, 420 lengths) its pole counts, ranks, check acceptances and pole-bar verdicts are equal, and the simulation times are identical. The errors ε_TM110 and ε_band and the check value agree within 4e-5 relative, and the pole errors within 3.4e-9 half-widths in frequency and 4.3e-10 in decay. The per-seed ranks and pole counts of `data/extrapolation/levels.csv` are equal.

### VI-D and response letter Tables R1 and R3

Generate nominal and perturbed comparisons on board 2. Use the original predecessor CSVs for the reference gates. Recompute six records and the perturbation series, then select judged cells from the readings. Use the paired pencil derivative for the paper.

```sh
python tools/run_study.py --list 17
python tools/run_study.py 17
```

This stage uses rfx f5271a on CPU, NumPy, SciPy and the plotting environment on CPU. Allow 192 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (16, depths). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n11_rn.py` → `n11_fd_check.py` → `n11_study.py` → `n11_readings.py` → `reduce_study.py`.

`n11_rn.py` rewrites `runs/rn/rn_steps.json` after each of its 18 cells, and a rerun resumes from it. Once all 18 are done, it writes `runs/rn/rn.json`, from which `n11_study.py` takes the reference gradient of the six cells it reads as wrong.

The projected files under `runs/reduced/data/` are `coupling/n11_cells.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 17 --out data` installs these files for the readers.

A rerun from a clean clone on the lab cluster, on CPU, gave the same 215 cells with the same judged flags. Every value differs from the distributed `data/coupling/n11_cells.csv` only by round-off: the frozen route by at most 5.7e-10 in relative error, the pencil route, whose identification amplifies it, by at most 3.8e-6 (0.13 % of the value, board 1 with probes at 27,578 steps), and e_lin by at most 3.2e-8. On such a rerun `tools/regenerate.py --check` reports `data/coupling/n11_cells.csv` as MISMATCH. With the rerun's file in place, `tables/coupling_five_wires.py` (40 checks) prints the same values, and the six values of `tables/pencil_values.py` move in their fourth digit and match at printed precision. The rerun peaked at 32.2 GiB of host memory.

## Second term of the variable-projection Jacobian

Section VI-D compares the frozen derivative with the derivative obtained by restoring the second term of the Jacobian.
Study 34 runs `n11_restored_term.py` at the weakest port coupling (0.5 mm wire,
loaded Q of 5025) with the port voltage and current only, for the six simulation times from 12.5 ns.
It reads the port samples of the coupling study and the poles and reference that study 17 stored for each time.
It stops if the first term alone does not give the error stored by study 17 within 0.1 % of its value.

```sh
python tools/run_study.py --list 34
python tools/run_study.py 34
```

With the outputs of study 17 present, add `--only`. This stage uses NumPy and SciPy, on CPU; allow 4 GiB of host memory.
`data/extrapolation/restored_term.csv` gives, for each time, the relative error of the sensitivity with the first
term only, with both terms, and with the derivative of the matrix pencil. Study 38 repeats the comparison at
38 times in `data/extrapolation_dense/restored_term_dense.csv`.
