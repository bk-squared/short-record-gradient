# Frequency-domain adjoint and finite differences

Section IV-D and Appendix A compare the frequency-domain adjoint formula with central differences on a 2-D cavity.
At five decay times the reported errors are 1.4 % and 4.1 %, respectively; their full-run agreement is better than 1e-4.
The nominal dielectric Q 1000 calculation is the shortest complete comparison in this folder.

Use [the Meep environment](../../environments/meep.yml): Meep 1.34.0, NumPy 1.26.4, SciPy 1.11.4,
Autograd, h5py and Matplotlib. Unrecorded dependency versions are described in [the environment notes](../../environments/README.md).
The original allocation was 8 CPU cores, 16 GiB RAM and 20 GiB scratch; processor model and total wall time were not recorded
in the available run files. The allocation had a four-hour limit, which is not a measured runtime.
The distributed ladder contains per-duration times; for example the Q 1000, one-decay-time calculation took 15.38 s.

Run from the repository root, with the Meep environment active:

```sh
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python sim/meep_fd_adjoint/meep_fdadjoint.py --out runs/meep-adjoint --parallel 8 --boards q1000
```

No scheduler variables are read. The script creates the output directory. It first identifies the cavity mode, selects a
finite-difference step from the pole displacement, checks a longer reference and a smaller step, and then runs the nine
durations from one to eight decay times. For all lossless and lossy examples use
`--boards q1000,q3000,L1,L2`; the L2 case can report that no passive pole was found, as the distributed result does.

For the lossy cases the script multiplies the adjoint result by 1 + iσ/ω before comparing it with the finite differences, because Meep 1.34 omits this factor.
Meep 1.37 and later include it: remove the multiplication if you change the pinned version.

| Argument | Meaning | File or folder expected | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--out` | Directory for simulation traces, reference calculations and reduced results | New output folder | This command | Current companion scripts | `runs/meep-adjoint` |
| `--parallel` | Maximum number of independent worker processes | Integer CPU-process count | User setting | Not applicable | `8` |
| `--boards` | Comma-separated cavity cases; q1000 and q3000 have lossless design blocks, L1 and L2 test loss | Case names | User setting | Meep 1.34.0 | `q1000` |

The command writes `run_meta.json`, `bars.json`, `ladder.csv`, reference JSON files, native DFTs and monitor traces.
`ladder.csv` corresponds to the q1000 rows of `data/meep_fd_adjoint_ladder.csv`, and `bars.json` to
`data/meep_fd_adjoint_bars.json`. Compare `eps_adj` and `eps_fd` at `tau_multiple=5`, and
`boards.q1000.G0.adjoint_vs_fd_full_record`. The stored result uses the actual forward and adjoint
source centers (`t_f`, `t_a`) as well as the nominal duration; do not replace those with equal source times.
An independent rerun should reproduce the reported 1.4 % and 4.1 % at one decimal percent and the full-run agreement below 1e-4.
The per-duration acceptance tests are also written to `bars.json`. Bitwise identity is not expected across native builds.

The parameters are set in `meep_fdadjoint.py`:

| Parameter | Value | Definition |
|---|---|---|
| Cell and design block | 24 x 23 mm; 12 x 11 mm | `CELL`, `BLOCK` |
| Resolution | 2 cells/mm | `RES` |
| Material weight and grid | 0.5; 13 x 12 | `THETA`, `GRID` |
| Candidate central-difference steps | 1e-4, 3e-5, 1e-5, 3e-6 | `H_CANDIDATES` |
| Maximum pole displacement per step | 0.02 half-width | `H_RATIO_LIMIT` |
| Durations in decay times | 1, 1.5, 2, 3, 4, 5, 6, 7, 8 | `RUNGS` |
| Default and stricter reference field decay | 1e-11 and 1e-13 | `DECAY_MAIN`, `DECAY_FLOOR` |
| Source | Gaussian with width parameter 0.3 times its center frequency | `build` |

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `C0` | `299792458.0` | [`meep_fdadjoint.py:29`](meep_fdadjoint.py#L29) |
| `UNIT` | `0.001` | [`meep_fdadjoint.py:30`](meep_fdadjoint.py#L30) |
| `EPS` | `2.2` | [`meep_fdadjoint.py:31`](meep_fdadjoint.py#L31) |
| `EPS_HI` | `3.0` | [`meep_fdadjoint.py:32`](meep_fdadjoint.py#L32) |
| `CELL` | `(24, 23)` | [`meep_fdadjoint.py:33`](meep_fdadjoint.py#L33) |
| `SRC` | `(-6, -4)` | [`meep_fdadjoint.py:34`](meep_fdadjoint.py#L34) |
| `MON` | `(5, 3)` | [`meep_fdadjoint.py:35`](meep_fdadjoint.py#L35) |
| `BLOCK` | `(12, 11)` | [`meep_fdadjoint.py:36`](meep_fdadjoint.py#L36) |
| `GRID` | `(13, 12)` | [`meep_fdadjoint.py:37`](meep_fdadjoint.py#L37) |
| `RES` | `2` | [`meep_fdadjoint.py:39`](meep_fdadjoint.py#L39) |
| `THETA` | `0.5` | [`meep_fdadjoint.py:40`](meep_fdadjoint.py#L40) |
| `SLOPE_DTHETA` | `0.01` | [`meep_fdadjoint.py:41`](meep_fdadjoint.py#L41) |
| `H_CANDIDATES` | `(0.0001, 3e-05, 1e-05, 3e-06)` | [`meep_fdadjoint.py:42`](meep_fdadjoint.py#L42) |
| `H_RATIO_LIMIT` | `0.02` | [`meep_fdadjoint.py:43`](meep_fdadjoint.py#L43) |
| `RUNGS` | `(1, 1.5, 2, 3, 4, 5, 6, 7, 8)` | [`meep_fdadjoint.py:44`](meep_fdadjoint.py#L44) |
| `DECAY_MAIN` | `1e-11` | [`meep_fdadjoint.py:45`](meep_fdadjoint.py#L45) |
| `DECAY_FLOOR` | `1e-13` | [`meep_fdadjoint.py:46`](meep_fdadjoint.py#L46) |
| `DECAY_CAPPED` | `1e-30` | [`meep_fdadjoint.py:47`](meep_fdadjoint.py#L47) |
| `HARMINV_TAU_MULT` | `6` | [`meep_fdadjoint.py:48`](meep_fdadjoint.py#L48) |
| `LOSS_TANGENT_L2` | `0.05` | [`meep_fdadjoint.py:49`](meep_fdadjoint.py#L49) |
| `LATE_ENERGY_LIMIT` | `1e-08` | [`meep_fdadjoint.py:50`](meep_fdadjoint.py#L50) |
| `MIN_DECAY_RUN` | `20000.0` | [`meep_fdadjoint.py:52`](meep_fdadjoint.py#L52) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Meep adjoint, Qd = 1000

The dated rerun covers the Qd = 1000 board with eight CPU workers.

```sh
python tools/run_study.py --list 4
python tools/run_study.py 4
```

This stage uses Meep 1.34.0 on CPU. Allow 16 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `meep_fdadjoint.py`.

The numerical outputs include `runs/meep-adjoint/board_q1000.json`.
