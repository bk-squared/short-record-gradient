# Reference lengths and numerical floors

Table I reports feature frequencies, Q, finite-difference steps and numerical floors. This folder recomputes the cavity 12/16-decay-time reference difference and analyzes modal fits.

Use rfx `fdcbad7` for acquisition and NumPy/SciPy for DFT reductions; some fits use the later identification environment. See [the environments](../../environments/README.md).

From the repository root, the numerical table itself needs no solver:

```sh
python tables/table1_solvers.py
```

The native-record reduction is `recompute_b.py --b2-only` for the TM110 reference comparison.
It requires an original input manifest and cavity summary, not only the distributed H tables.
The acquisition is [cavity_rfx](../cavity_rfx/README.md); the additional manifest preparation is not fully distributed.
`g2_round10.py` reduces the patch; `mm_round17.py` and `mm_round18.py` inspect fitted poles on multiple structures.
Those modules retain original collection-layout dependencies. A complete fresh-clone native-input sequence is not established.

## Restored small reference inputs

The earlier frozen bins, patch step gate and reference metadata, Meep identification and selected law CSVs
are restored under `round8_results/`, `round10_results/`, `round14_results/`, `round15_results/`,
`round16_results/` and `round5_results/` at the paths the reductions read.
These are numerical inputs, with execution metadata removed. They do not replace the native `modes.npz`
arrays expected by the later reductions. Those arrays remain excluded.


## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--inputs` | Prepared raw-record tree with SHA256SUMS | Original preparation after cavity acquisition | Same acquisition | `runs/reference-inputs` |
| `--scene-modules` | Included cavity helper modules | Distributed source | Current scripts | `sim/cavity_rfx` |
| `--cavity-summary` | Original cavity analysis with bin/reference definitions | Cavity analysis; complete original JSON not distributed | Same source | `runs/cavity-summary.json` |
| `--rfx-checkout` | Public rfx source | External checkout | `fdcbad7` | `software/rfx-cavity` |
| `--mm-round17-record-1`, `--mm-round17-record-2`, `--mm-round18-record-1` | Original saved rfx patch/notch time-series captures | Patch/notch acquisition and notch port capture | `7ae9716` | `runs/patch/reference.npz` or `runs/notch-capture` |
| `--mm-round17-record-3`, `--mm-round18-record-2` | Native openEMS patch port-record directories | `openems/o2_openems.py --kind patch` | openEMS 0.37.0 | `runs/openems-patch` |
| `--mm-round17-record-4`, `--mm-round18-record-3` | Meep signed reference traces | `meep_2d/xm_round4.py` | Meep 1.34.0 | `runs/meep-stage4/q1000_reference_modes.npz` |

## Comparison and limitations

Compare with `data/table1/cavity_tm110_floor.json` using B2.board_1/board_2.ln_eps_r.relative. The reference difference is about 7.8e-5. The per-bin repeat-run floor is a different quantity; do not substitute one normalization for another.

The reported table transcription is checked by `tables/table1_solvers.py`; references explicitly marked as a transcription in that output are not newly acquired evidence. The original worker input tree and full argument sequence remain incomplete.

Processor model and measured total wall time: not recorded in the available original files.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `C0` | `299792458.0` | [`g2_round10.py:18`](g2_round10.py#L18) |
| `UNIT` | `0.001` | [`g2_round10.py:19`](g2_round10.py#L19) |
| `H` | `0.0003` | [`g2_round10.py:20`](g2_round10.py#L20) |
| `EXPECTED_TM110` | `0.005102652795673775` | [`recompute_b.py:19`](recompute_b.py#L19) |
| `EXPECTED_WITNESS` | `7.807839488425002e-05` | [`recompute_b.py:20`](recompute_b.py#L20) |
