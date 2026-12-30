# Patch and notch sensitivities in rfx

Fig. 4 and Table I use the patch resonance and microstrip transmission zero. Table III also uses the patch
extrapolation. Use rfx `7ae9716`, JAX 0.10.2, NumPy 2.4.6, SciPy and Matplotlib, with float32 fields;
see [the rfx environment](../../environments/rfx.md). The public rfx source tree supplies the patch tutorial and
notch cross-validation geometry. Hardware model and total original wall time: not recorded in the available job files.

From the repository root:

```sh
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python sim/patch_notch_rfx/g8_run.py --kind g2 --main software/rfx-patch --out runs/patch
python sim/patch_notch_rfx/g8_run.py --kind g3 --main software/rfx-patch --out runs/notch
python sim/patch_notch_rfx/declare_law.py --run runs/patch
python sim/patch_notch_rfx/declare_law.py --run runs/notch
```

The commands are independent. Each performs geometry and signal checks, identifies the relevant pole, obtains a
long reference, compares 12 and 16 decay times and a thicker absorbing layer, fixes frequency samples, and computes
the duration sweep. The patch then attempts extrapolation. Each writes `law.csv`, `reference*.npz`,
`reference*.json`, `frozen_bins.json`, `absorber.json` and `complete.json`; the patch also writes `completion.csv`.
Compare these with `data/patch_law.csv`, `data/notch_law.csv` and `data/table3/patch_completion.csv`.
`declare_law.py` writes `declared_law.csv`, the form of the distributed law files: a row counts when the reference
passes the declared bar (every relative difference of `reference_witness.json` below 0.01) and its error is at least ten
times the reference floor; the run's own flags, judged against 0.001, are kept as `harness_counts` and `harness_reference_ok`.
Use 0.02 absolute ratio for the resonance comparison. At the notch compare the reported error range at its printed precision;
there is no single-mode accuracy claim there. No scheduler variables are required.

| Argument | Meaning | Expected artifact | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--kind` | Patch (`g2`) or notch (`g3`) | Case name | User setting | Current companion scripts | `g2` |
| `--main` | External source of geometry and solver | rfx checkout with examples and tests | External checkout | `7ae9716` | `software/rfx-patch` |
| `--out` | New directory of samples and reduced curves | Output directory | `g8_run.py` | Same source | `runs/patch` |
| `--run` in `collect_g8.py` | Completed original run packaging, including results and completion status | Run directory | Original run wrapper; not produced by the two direct commands | Same acquisition | No complete standalone packaging step |
| `--label` in `collect_g8.py` | Select patch or notch collection | Case label | User setting | Same source | `g2` |

Use the `law.csv` and `completion.csv` produced directly, rather than the original packaging collector.
The geometry is taken from `g8_e1_scene.py` and the public rfx examples. `g8_run.py` sets a 1001-point
reference spectrum, duration multiples 1,1.5,2,3,4,5,6,7,8, a 12/16 decay-time reference check,
and patch completion at 0.25,0.5,1,2 decay times. The patch frequency offsets are -3,-1,0,1,3 half-widths;
the notch offsets are -1,0,1. Conductivity is held fixed when the permittivity is differentiated.

[Study 38](../extrapolation_dense/README.md) uses the reference from this run to check the patch row of Table III
at more simulation times. [Study 39](../patch_methods/README.md) compares the three differentiation methods
of Section IV-D using the reverse-mode data below and the patch records from study 23.

## Reverse-mode AD comparison

The five completed original reverse-mode comparisons are in `data/patch_reverse_ad.csv`.
The complex gradients allow the comparison with forward-mode AD at each of these times.
The source `x16_reverse.py` and `x16_common.py` are supplied. In the original CPU JAX 0.10.2 environment:

```sh
export PYTHONPATH="$PWD/software/rfx-patch"
export REPRO_RFX_CHECKOUT=software/rfx-patch
export JAX_PLATFORMS=cpu
git -C software/rfx-patch rev-parse HEAD > software/main_commit.txt
python sim/patch_notch_rfx/x16_reverse.py --main software/rfx-patch --records runs/patch --out runs/patch-reverse
```

`runs/patch` is the native patch acquisition root containing `frozen_bins.json`, `reference.npz` and `plain_*.{json,npz}`.
The script requests all original simulation times; the retained result completed five, while later ones exceeded
its original execution limit. The small numerical CSV is complete for the paper's one-to-four-decay-time comparison.


## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `PORT_IMPEDANCE_OHM` | `50.0` | [`g8_e1_scene.py:22`](g8_e1_scene.py#L22) |
| `TUTORIAL_NUM_PERIODS_EXPECTED` | `125` | [`g8_e1_scene.py:23`](g8_e1_scene.py#L23) |
| `FREQ_MAX_EXPECTED_HZ` | `4000000000.0` | [`g8_e1_scene.py:24`](g8_e1_scene.py#L24) |
| `DX_EXPECTED_M` | `0.002` | [`g8_e1_scene.py:25`](g8_e1_scene.py#L25) |
| `MM` | `0.001` | [`g8_e1_scene.py:27`](g8_e1_scene.py#L27) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. 4, patch and notch

The two G8 scenes use the patch tutorial and the notch cross-validation test in the patch checkout. Keep the broad records for port and floor reductions.

```sh
python tools/run_study.py --list 7
python tools/run_study.py 7
```

This stage uses rfx 7ae9716 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `g8_run.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `patch_law.csv`, `notch_law.csv`, `table3/patch_completion.csv`, `table3/patch_completed_1.json`, `table3/patch_completed_2.json`. After a successful run in a disposable clone, `python tools/reduce_study.py 7 --out data` installs these files for the readers.
