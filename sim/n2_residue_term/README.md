# Excitation timing and the residue contribution

Section IV-B tests the excitation delay of Eq. (8) using the pulse-envelope peak. Section III-A gives the patch minimum in the openEMS tutorial.

Use rfx `7ae9716`/JAX 0.10.2/NumPy 2.4.6 for the patch; openEMS 0.37.0/CSXCAD 0.7.0 for the tutorial patch; and separate CPU float64 rfx `b56d5abaa7` for identification. The Meep reduced rows use Meep 1.34.0 and NumPy 1.26.4. See [the environments](../../environments/README.md).

The order is: acquire the patch reference and tangent (rfx) or nominal and perturbed tutorial responses (openEMS), identify the pole and excitation peak, then reduce the raw and delayed-start error ratios.
`n2_rfx_patch.py` and `n2_openems_patch.py` perform the acquisitions; `n2_analyse.py` reduces both and the Meep timing rows.
They read original comparison and tutorial metadata through N2_ROOT and N2_COMMON. The native comparison trees are produced by those acquisitions. The small tutorial comparison and law inputs are supplied; the exact fitted-derivative module is prepared from an existing public rfx file below.
The reduced Meep timing rows and openEMS minima can be checked without a solver:

```sh
python tables/text_values.py
```

Run from the repository root. This writes standard output only.

## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--out` | New acquisition or reduction directory | Current command | Matching solver | `runs/residue` |
| `root` of `n2_analyse.py` | Prepared nominal/perturbed record roots and original comparison metadata | Original preparation | Same solver versions | `runs/residue-inputs` |
| `--input-root`, `--n2-route-d-input-1` | Raw record root | Patch acquisition | Same source | `runs/residue-inputs` |
| `--analysis`, `--n2-route-d-input-2` | Original pole/residue analysis JSON | `n2_analyse.py` | Same identification | `runs/residue-analysis.json` |
| `--output`, `--n2-route-d-input-3` | New alternative-reduction directory | Current command | Current scripts | `runs/residue-alternative` |
| `--record`, `--n2-cause-check-input-2` | Native openEMS port record NPZ | `openems/o2_openems.py` | openEMS 0.37.0 | `runs/openems-patch/nominal/port_record.npz` |
| `--n2-cause-check-stored-reference` | Earlier reference and comparison metadata | Original preparation | Same openEMS | `runs/openems-patch` |
| `--root`, `--n2-stopstep-input-1` | Original openEMS stop study with native records | `n2_openems_patch.py` | Same source | `runs/residue-openems` |
| `--n2-stopstep-input-2` | New equal-cutoff reduction directory | Current command | Current scripts | `runs/residue-stopstep` |

## Comparison and limitations

The numerical records are `data/n2_residue_term/meep_rows.json`, `openems/law_at_dips.csv` and `openems/stopstep/stopstep.csv`. Compare the measured error divided by the delayed-start prediction, not the original single-mode prediction. The Meep alpha t_peak values 0.0175,0.0524,0.1745 are checked in `tables/text_values.py`.

The runner sets N2_ROOT, N2_COMMON and N2_ACQUISITION and stages the comparison files before acquisition.

The retained CPU analysis specification requests 8 cores, 16 GiB RAM, 2 GiB scratch and a one-hour limit. Acquisition processor/GPU model and total measured wall time were not recorded there.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `STORED_TUTORIAL_GRID_HZ` | `2435000000.0` | [`n2_openems_patch.py:25`](n2_openems_patch.py#L25) |
| `STORED_TUTORIAL_DEPTH_DB` | `-26.880693` | [`n2_openems_patch.py:26`](n2_openems_patch.py#L26) |
| `RUNGS` | `(1.5, 2, 3, 4, 5, 6)` | [`n2_route_d.py:22`](n2_route_d.py#L22) |

## Exact differentiated-fit module

The original `frozen_ringdown_jax.py` is public rfx `f5271ac350:rfx/_ringdown_jax.py`.
Its bytes are also identical in the patch acquisition checkout at `7ae9716` and the design checkout at `4c7bbf2`.
With `software/rfx-patch` at that documented patch revision and an existing `runs/residue` acquisition root:

```sh
cp software/rfx-patch/rfx/_ringdown_jax.py runs/residue/frozen_ringdown_jax.py
export N2_ROOT=runs/residue
```

This preserves the exact frozen implementation. It is supplied by the external public solver checkout instead of
copying its original issue/run comments into this distribution. `n2_analyse.py` retains the precision-identity check
before importing it. This closes the module preparation, while the historical native comparison inputs still require
regeneration or an unavailable original receipt.

## Comparison preparation and direct chain

From the repository root, prepare only copies of the supplied numerical comparisons:

```sh
mkdir -p runs/residue/comparators
cp data/patch_law.csv data/openems_law.csv data/meep_law_round5.csv data/meep_law_round6_q3000.csv runs/residue/comparators/
cp software/rfx-patch/rfx/_ringdown_jax.py runs/residue/frozen_ringdown_jax.py
export N2_ROOT=runs/residue
export N2_COMMON=sim/n2_residue_term/inputs
export N2_ACQUISITION=software/rfx-patch
export JOB_ID=local
```

In their respective GPU-rfx and openEMS environments:

```sh
export RFX_OPENEMS_COMMIT=2000574e8785667a4ad107ad32a304a5034d872a
python sim/n2_residue_term/n2_rfx_patch.py --out runs/residue/rfx --rfx-checkout software/rfx-patch
python sim/n2_residue_term/n2_openems_patch.py --out runs/residue/openems --rfx-checkout software/rfx-patch
```

In the separate CPU float64 identification environment:

```sh
export PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
python sim/n2_residue_term/n2_analyse.py runs/residue
```

The small original tutorial reference is under `inputs/round14_results/comparator/`.
The analysis first checks both acquisition comparators and refuses downstream calculations on a failure.
Study 23 ran both solvers and the reductions from a clean clone on 2026-12-14.

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### IV-B and reply 1.2

The preparation step stages the four law tables and the patch checkout’s differentiated-fit module. Keep the two solver outputs separate until both reference comparators pass.

```sh
python tools/run_study.py --list 23
python tools/run_study.py 23
```

This stage uses NumPy, SciPy and the plotting environment on CPU, rfx 7ae9716 on GPU, openEMS 0.37.0 and CSXCAD 0.7.0 on CPU, rfx b56d5a on CPU, rfx 7ae9716 on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `prepare.py` → `n2_rfx_patch.py` → `n2_openems_patch.py` → `n2_analyse.py` → `n2_stopstep.py` → `n2_route_d.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `n2_residue_term/meep_rows.json`, `n2_residue_term/delay_ratio_rfx.csv`, `n2_residue_term/delay_ratio_openems.csv`, `n2_residue_term/openems/law_at_dips.csv`, `n2_residue_term/openems/stopstep/stopstep.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 23 --out data` installs these files for the readers.
