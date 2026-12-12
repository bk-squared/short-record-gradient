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
```

The commands are independent. Each performs geometry and signal checks, identifies the relevant pole, obtains a
long reference, compares 12 and 16 decay times and a thicker absorbing layer, fixes frequency samples, and computes
the duration sweep. The patch then attempts extrapolation. Each writes `law.csv`, `reference*.npz`,
`reference*.json`, `frozen_bins.json`, `absorber.json` and `complete.json`; the patch also writes `completion.csv`.
Compare these with `data/patch_law.csv`, `data/notch_law.csv` and `data/table3/patch_completion.csv`.
The distributed law files have additional inclusion columns retained from their reductions; compare the
unchanged numeric columns by `offset_halfwidths` and `requested_tau_multiple`.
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

The reverse-AD comparison quoted in Section III-C has no retained small output in this distribution;
these commands reproduce forward AD, not that separate comparison.

## Reverse-mode AD comparison

The five completed original reverse-mode comparisons are in `data/patch_reverse_ad.csv`.
The text checker reconstructs the complex gradients and their relative difference rather than trusting the saved
`relative_difference` column. The largest difference is 7.60455e-6 over one to four decay times.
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
