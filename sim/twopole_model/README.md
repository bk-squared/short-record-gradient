# Analytical two-pole objectives and filter synthesis

Section VII-B compares a truncated two-pole objective with its untruncated optimum: the normalized shift is
1.251, 0.186 and 0.039 at one, two and three decay times. Section VII-C and Fig. 9 synthesize a two-pole
Chebyshev response for 20 dB return loss. These calculations use NumPy and SciPy and no FDTD solver.
Use the [plotting environment](../../environments/plotting.txt). The original numerical-analysis package versions,
processor model and measured wall time were not recorded. These are CPU calculations; the extended dense synthesis
scan can be much more expensive than the small Fig. 9 table.

Run from the repository root:

```sh
python sim/twopole_model/synthesis_designs.py --output runs/synthesis_designs.csv
python sim/twopole_model/n4b_mechanism.py
python sim/twopole_model/n4c_chebyshev.py --output runs/chebyshev_extended.json --chunk-rows 64
```

The first command creates the parent directory and writes the Fig. 9 table. Compare it with
`data/twopole_model/synthesis_designs.csv` byte for byte in the same analysis environment.
The second writes `n4b_shift.csv` and `n4b_windows.csv` beside its script; the former corresponds to
`data/twopole_model/n4b_shift.csv`. Compare `delta_inf`, `delta_star` and `Delta` by case and duration to 1e-6.
The third writes the extended dense synthesis calculation. No corresponding full JSON is distributed;
Fig. 9 uses the smaller first calculation. `n4_shift.py` is an earlier objective scan whose displacement is
relative to 6.6 decay times; it writes results beside itself and must not be substituted for the untruncated
reference in Section VII-B.

| Argument | Meaning | Expected artifact | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--output` in `synthesis_designs.py` | Destination CSV for the small synthesis scan | New CSV | First command | Current companion scripts | `runs/synthesis_designs.csv` |
| `--output` in `n4c_chebyshev.py` | Destination JSON for the extended synthesis scan | New JSON | Third command | Current companion scripts | `runs/chebyshev_extended.json` |
| `--chunk-rows` | Number of design rows evaluated together; bounds host memory | Positive integer | User setting | Current companion scripts | `64` |

`WEIGHTS=(0.25,0.5,1,2,4)` and `EDGES=(0.5,0.75,1,1.5,2)` in `n4b_mechanism.py` set the 25 objectives.
The main equal-pole case is `J_w1_a1`. The dense duration grid has spacing 0.05 decay time.
In `synthesis_designs.py`, the target power reflection is 0.01; the scan is from 1 to 8 in increments of 0.25,
plus 6.6 and the untruncated response. Each design is evaluated on a long response after synthesis.

For the flatness objective `E_w1_a1`, two equal poles give a shift of 0.28 at three decay times, measured from the optimum at 6.6 decay times.
The value printed in Section VII-B, 0.18 to 0.19, is the shift scanned in the three solvers (`data/two_pole_circ_optimum_4p6tau.json`).

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `WEIGHTS` | `(0.25, 0.5, 1.0, 2.0, 4.0)` | [`n4_shift.py:16`](n4_shift.py#L16) |
| `EDGES` | `(0.5, 0.75, 1.0, 1.5, 2.0)` | [`n4_shift.py:17`](n4_shift.py#L17) |
| `BOUNDS` | `(0.3, 6.0)` | [`n4_shift.py:19`](n4_shift.py#L19) |
| `XATOL` | `1e-08` | [`n4_shift.py:20`](n4_shift.py#L20) |
| `RESTATED` | `(1.0, 1.5, 2.0, 3.0, 4.6, 6.6)` | [`n4b_mechanism.py:19`](n4b_mechanism.py#L19) |
| `WINDOWS` | `((4.6, 6.6), (6.65, 10.0), (10.05, 16.0))` | [`n4b_mechanism.py:20`](n4b_mechanism.py#L20) |
| `RIPPLE` | `0.01` | [`n4c_chebyshev.py:19`](n4c_chebyshev.py#L19) |
| `MAIN_TIMES` | `(1.0, 1.5, 2.0, 3.0, 4.6, 6.6)` | [`n4c_chebyshev.py:20`](n4c_chebyshev.py#L20) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. 9, two-pole synthesis

The small synthesis table supplies Fig. 9. The extended dense calculation is separate and processes 64 rows per chunk.

```sh
python tools/run_study.py --list 30
python tools/run_study.py 30
```

This stage uses NumPy, SciPy and the plotting environment on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `synthesis_designs.py` → `n4c_chebyshev.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `twopole_model/synthesis_designs.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 30 --out data` installs these files for the readers.
