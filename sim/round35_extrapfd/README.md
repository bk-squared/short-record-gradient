# Earlier perturbed-response comparison

This is a superseded implementation used only as an imported dependency and comparison by
[the corrected extrapolation study](../extrapolation/README.md). It is not the primary Section VI-D result.
The retained numerical files are `data/round35_extrapfd/arm_m_check.csv` and `arm_x.csv`.
Use the corrected `data/coupling/n11_cells.csv` for the paper's pencil derivative.

The intended calculation identifies poles independently on responses perturbed along the recorded tangent,
then differentiates the completed response by central differences at h=1e-2 through 1e-6.
It needs CPU JAX 0.10.2, NumPy 2.4.6, SciPy and an external diagnosis module; the required rfx revision is `f5271ac350`. Processor model and original total wall time: not recorded.

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--extrap-fd-output-root` | New perturbed-response results directory | This script | Current scripts | `runs/extrap-fd` |
| `--extrap-fd-rfx-checkout` | rfx source for pole identification and completion | External checkout | `f5271ac350` | `software/rfx-identification` |
| `--extrap-fd-record-root` | Directory containing `diagnose.py`, its raw-input manifest and reference records | Original diagnosis preparation, not distributed | Matching original diagnosis source | `runs/diagnosis` |
| `--extrap-fd-revision-4` | Identification-source revision string | External checkout | `f5271ac350` | `f5271ac350` |

No complete standalone command is provided because `diagnose.py` and its prepared input manifest are absent.
The script itself selects CPU float64 and one BLAS thread. A rerun should compare the central differences only
where the retained pole counts agree; a model-order jump is reported as undefined, not as a successful derivative check.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `HS` | `(0.01, 0.001, 0.0001, 1e-05, 1e-06)` | [`extrap_fd.py:29`](extrap_fd.py#L29) |
