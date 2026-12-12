# Higher-mode rank and noise analysis

These scripts support the limitation on the smallest higher-mode mesh in Section VIII-C.
`diag_rank.py` measures identification rank and memory; `real_noise.py` changes the signal/noise comparison;
`centre2_cause.py` compares the higher-mode analysis. The parent [mesh instructions](../README.md) describe the
acquisition, public solver revisions and missing original intermediate analyses.

Use CPU float64 rfx `b56d5abaa7`, JAX 0.10.2, NumPy 2.4.6 and SciPy.
The numerical pole summary is `data/n9_three_mesh/diag_rank/fig_centre2_poles.json`.
Original processor model, allocation and measured total wall time: not recorded in the available local input files.

| Argument | Expected artifact | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--out` | New diagnostic directory | Current script | Current scripts | `runs/mesh-rank` |
| `--stored`, `--centre2-cause-input-1`, `--diag-rank-input-1`, `--real-noise-input-1`, `--real-noise-input-2` | Full original rank/noise comparison and reference metadata | Original mesh analysis; not fully distributed | Same later identification | `runs/mesh-analysis.json` |
| `--mesh-dir` | Mesh reference samples and tangent | `n9_run.py` | rfx `fdcbad7` | `runs/mesh-0.125` |
| `--record` | Select original raw record | Original mesh acquisition | Same mesh | Record label in the input analysis |
| `--window` | Select one of the recorded identification windows | Original analysis | Same source | Window index from metadata |
| `--comparator` | V1 or V7 same-data comparison variant | User setting | Same source | `V1` |

No complete standalone command is available without the full original rank/noise input. The reduced JSON supports
inspection of the reported poles but does not replace the missing raw input. Compare the numerical floor with the
truncation error before including a mesh in the range; success of a pole fit is not the inclusion criterion.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `ORDERS` | `(20, 40, 80)` | [`centre2_cause.py:26`](centre2_cause.py#L26) |
| `DT` | `9.532874347654823e-13` | [`diag_rank.py:21`](diag_rank.py#L21) |
| `LENGTH` | `4412429` | [`diag_rank.py:22`](diag_rank.py#L22) |
| `ALPHA0` | `3803806.9104338046` | [`diag_rank.py:23`](diag_rank.py#L23) |
| `TE` | `2.532139639191861e-10` | [`diag_rank.py:24`](diag_rank.py#L24) |
| `F0` | `6084571923.519347` | [`diag_rank.py:25`](diag_rank.py#L25) |
| `DECAYS` | `[3803806.9, 4886848.5, 4289239.1]` | [`diag_rank.py:28`](diag_rank.py#L28) |
| `WINDOWS` | `[(2.0, 8.0), (3.0, 10.0)]` | [`diag_rank.py:32`](diag_rank.py#L32) |
