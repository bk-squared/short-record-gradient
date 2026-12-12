# Decay rate identified on truncated responses

This auxiliary comparison supports the decay-rate input of Sections II and V. It compares decay identified from each retained prefix with a reference decay rate.

Use CPU rfx identification `b56d5abaa7`, JAX 0.10.2, NumPy 2.4.6 and SciPy; the Meep recomputation separately uses Meep 1.34.0 and NumPy 1.26.4. Plotting uses [the plotting environment](../../environments/plotting.txt).

The distributed-data figure and table can be rebuilt from the repository root:

```sh
python sim/n12_alpha_from_record/fig_n12.py --root data/n12_alpha_from_record
```

This writes `n12_table.csv`, `fig_n12.pdf` and `fig_n12.png` under the supplied root. Use a copy of that data folder if you want to preserve the distributed table unchanged.
The solver sequence is native acquisition, six-record configuration preparation, `n12_alpha.py comparator`, `alpha`, `merge`, then this plot.
The original configuration and native records are not distributed, so the solver sequence is incomplete.

## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--root` | Directory containing outputs/alpha_rows.json and outputs/comparator.json | Distributed numerical data or earlier reduction | Current scripts | `data/n12_alpha_from_record` |
| `--config` | Six-structure native-input and fixed-frequency JSON | Original preparation, missing | Same acquisition/identification | `runs/alpha-config.json` |
| `--comparator` | Successful same-data reference reduction | `n12_alpha.py comparator` | Same source | `runs/alpha-comparison.json` |
| `--out` | New reduction directory | Current stage | Current scripts | `runs/alpha-analysis` |
| `--frozen` | Original Meep reference selections and native-input metadata | Earlier Meep qualification | Meep 1.34.0 | `runs/meep-selections` |

## Comparison and limitations

Compare `data/n12_alpha_from_record/n12_table.csv` byte for byte in the analysis environment. The numerical JSONs retain each prefix's reference and identified rates; no solver is needed to inspect the effect on the predicted error.

N12_SOURCE_COMMIT names the clean public companion revision for provenance. The solver commands need original native records, not the figure table.

One Q 3000 Meep specification requests 8 CPU cores, 64 GiB RAM, 3 GiB scratch and a 24-hour limit. Processor model and measured total wall time were not recorded.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `RUNGS` | `[1, 1.5, 2, 3, 4, 5, 6]` | [`fig_n12.py:26`](fig_n12.py#L26) |
| `RUNGS` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)` | [`n12_alpha.py:25`](n12_alpha.py#L25) |
