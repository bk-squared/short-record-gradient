# Reference and frequency-band reductions

These modules independently reduce numbers used in Sections III, IV, VI and VIII. They use raw records and identified poles; they do not generate new FDTD scenes.

Use NumPy and SciPy; B/B1 reductions additionally use JAX 0.10.2 and rfx `f5271ac350` with CPU float64. See [the analysis environment](../../environments/rfx.md).

`a1.py` through `a11.py` expose `run()` functions. They are imported by an original audit driver, not standalone solver commands.
`common.py` reads the native-record root and the existing figure data. `recompute_b.py` and `recompute_b1pf.py` read prepared record manifests; `fig_b1pf_band.py` plots a numerical summary.
The audit driver is supplied; the diagnosis module and complete native-record input manifests are not distributed.
There is no complete fresh-clone command for those reductions.
The public text check replaces the available reduced-data arithmetic:

```sh
python tables/text_values.py
```

Run from the repository root. It reads only data/ and writes standard output.

## Restored driver and numerical reductions

`run_all.py` is the original eleven-module driver with working-report output removed. It writes numerical JSON.
The committed reduced outputs are `data/numbers_recompute/checks.json` and `b1pf.json`; the latter retains
all frequency points and both complex responses. The text checker recomputes the full-band magnitude/phase
comparison from them without a solver.
The native audit still reads large sample arrays and two historical Markdown input snapshots. Those working notes
are not distributed. The checksum-pinned diagnosis source also contains private machine paths and cannot be sanitized
without changing its checksum. The driver is supplied without claiming that these absent inputs exist.


## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--common-record-root` | Original native-record and reference-metadata tree | Solver acquisitions and original preparation | Matching structure versions | `runs/records` |
| `--common-figure-data` | Distributed figure-data root | Distributed files | Current companion revision | `data` |
| `--inputs`, `--recompute-b-input-2`, `--recompute-b1pf-input-2` | Prepared raw-input manifest and reference records | Original preparation, not distributed | Same reduction schema | `runs/band-inputs` |
| `--recompute-b-revision-1` | Reduction-source provenance revision | Clean companion checkout | Current companion revision | Output of `git rev-parse HEAD` |
| `--recompute-b-revision-3` | Source revision archived for cavity helpers and rfx | Original combined-source checkout | No corresponding single public checkout identified | Not established |
| `--recompute-b1pf-revision-1` | Earlier extrapolation-source revision | Public rfx checkout | `f5271ac350` | `f5271ac350` |
| `--fig-b1pf-band-input-1` | Directory containing B/B1 numerical band results | Earlier B/B1 reductions | Same reductions | `runs/band-analysis` |

## Comparison and limitations

The compact output is `data/numbers_recompute/fig_b1pf_band.json`; the full per-frequency B1 output is now `b1pf.json` in that data directory. Neither replaces the complete native comparison tree. Text rows whose sources are absent remain solver-only rather than being manufactured from plotted ranges.

No solver is launched by the public table check. Complete module invocation and raw-record preparation remain incomplete.

Processor model and measured total wall time: not recorded in the available original files.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `COL_W` | `3.4` | [`ieee_style.py:13`](ieee_style.py#L13) |
| `DCOL_W` | `7.16` | [`ieee_style.py:14`](ieee_style.py#L14) |
| `EXPECTED_TM110` | `0.005102652795673775` | [`recompute_b.py:21`](recompute_b.py#L21) |
| `EXPECTED_WITNESS` | `7.807839488425002e-05` | [`recompute_b.py:22`](recompute_b.py#L22) |
