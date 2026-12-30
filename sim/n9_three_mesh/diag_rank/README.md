# Higher-mode rank and noise analysis

These scripts examine TM210 and TM120 on the 0.125 mm mesh.
`diag_rank.py` measures identification rank and memory; `real_noise.py` changes the signal/noise comparison;
`centre2_cause.py` compares the higher-mode analysis. The parent [mesh instructions](../README.md) describe the acquisition and the solver revisions.

Use CPU float64 rfx `b56d5abaa7`, JAX 0.10.2, NumPy 2.4.6 and SciPy.
The numerical pole summary is `data/n9_three_mesh/diag_rank/fig_centre2_poles.json`.

| Argument | Meaning | Source | Example |
|---|---|---|---|
| `--out` | New diagnostic directory | Current script | `runs/mesh-rank` |
| `--stored`, `--centre2-cause-input-1`, `--diag-rank-input-1`, `--real-noise-input-1`, `--real-noise-input-2` | Full original rank/noise comparison and reference metadata | Original mesh analysis; not fully distributed | `runs/mesh-analysis.json` |
| `--mesh-dir` | Mesh reference samples and tangent | `n9_run.py` (rfx `fdcbad7`) | `runs/mesh-0.125` |
| `--record` | Select original raw record | Original mesh acquisition | Record label in the input analysis |
| `--window` | Select one of the recorded identification windows | Original analysis | Window index from metadata |
| `--comparator` | V1 or V7 same-data comparison variant | User setting | `V1` |

The scripts need the full rank and noise records of the original analysis, which are not distributed; the JSON holds the identified poles.

## Numeric settings in the supplied inputs

The commands above can override these values.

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
