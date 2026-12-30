# Earlier perturbed-response comparison

This is a superseded implementation used only as an imported dependency and comparison by
[the corrected extrapolation study](../extrapolation/README.md). It is not the primary Section VI-D result.
The retained numerical files are `data/round35_extrapfd/arm_m_check.csv` and `arm_x.csv`.
See `data/coupling/n11_cells.csv` for Fig. 7 and [study 38](../extrapolation_dense/README.md) for Section VI-D.

The intended calculation identifies poles independently on responses perturbed along the recorded tangent,
then differentiates the completed response by central differences at h=1e-2 through 1e-6.
It needs CPU JAX 0.10.2, NumPy 2.4.6, SciPy and the shared diagnosis module; the required rfx revision is `f5271ac350`. Processor model and original total wall time: not recorded.

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--extrap-fd-output-root` | New perturbed-response results directory | This script | Current scripts | `runs/extrap-fd` |
| `--extrap-fd-rfx-checkout` | rfx source for pole identification and completion | External checkout | `f5271ac350` | `software/rfx-extrapolation` |
| `--extrap-fd-record-root` | D1 gradient summary | Study 18 | Same fit | `runs/d1` |
| `--extrap-fd-revision-4` | Identification-source revision string | External checkout | `f5271ac350` | `f5271ac350` |

The shared diagnosis module is verified before fitting.
The script itself selects CPU float64 and one BLAS thread. A rerun should compare the central differences only
where the retained pole counts agree; a model-order jump is reported as undefined, not as a successful derivative check.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `HS` | `(0.01, 0.001, 0.0001, 1e-05, 1e-06)` | [`extrap_fd.py:29`](extrap_fd.py#L29) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### VI-D, earlier differences

Use the freshly summarized D1 gradients as the baseline for differences along each saved tangent.

```sh
python tools/run_study.py --list fd
python tools/run_study.py fd
```

This stage uses rfx f5271a on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (18). The first command displays the expanded sequence without starting a solver.

Order of operations follows `extrap_fd.py`.

The numerical outputs include `runs/extrap-fd/arm_m_check.csv`, `runs/extrap-fd/arm_x.csv`.
