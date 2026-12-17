# Reference lengths and numerical floors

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

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Table I, reference floors

Generate the native SHA256SUMS list, then fit the five structures in two passes. The cavity summary from the second pass fixes the B2 frequency selection.

```sh
python tools/run_study.py --list 19
python tools/run_study.py 19
```

This stage uses NumPy, SciPy and the plotting environment on CPU, rfx fdcbad7 on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (15, 3, 5). The first command displays the expanded sequence without starting a solver.

Order of operations follows `record_manifest.py` → `mm_round17.py` → `mm_round18.py` → `recompute_b.py` → `reduce_study.py`.

On the openEMS patch, the fixed-K warm-start fits of the four perturbed records do not converge and their origin residues overflow. `mm_round18.py openems` then writes `runs/round18_results/openems/summary.json` with the status `not determined`, the warm fits and the 12-versus-16 decay-time reference check (1.3e-4 relative), and no counting ladder. The text uses only that reference check.

The projected files under `runs/reduced/data/` are `table1/cavity_tm110_floor.json`. After a successful run in a disposable clone, `python tools/reduce_study.py 19 --out data` installs these files for the readers.
