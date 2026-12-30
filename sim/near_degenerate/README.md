# Near-degenerate PEC boxes · reply 1.12

The TM120 and TM210 modes of C1 are about 14 mean half-widths apart, with
loaded Q near 300. On the two finer meshes, the completed S11 met the 1%
criterion at the first eligible record (2.41 ns). The extrapolated sensitivity
of the band mean of |S11|² met it from 7.15 ns, a factor of 2.96. The
well-separated control C0 gave a factor of 1.16.

The acquisition, pole identification, completion, ladder and decision rules
are the original calculations. The local command sequence, input checksums
and JSON-to-CSV projection are new. The two distributed CSVs are reference
tables. No time traces are needed from outside the repository. Study 29 reran the
rfx and openEMS acquisitions from a clean clone on 2026-12-16.

## Run from the companion root

Use Python 3.11, CPU JAX and jaxlib 0.10.2, NumPy 2.4.6 and SciPy for rfx.
Install the [rfx dependencies](../../environments/README.md) and the
[openEMS 0.37.0 and CSXCAD 0.7.0 Python bindings](../../environments/openems.md)
in the corresponding environments. The commands assume their interpreters
are under `software/cpu` and `software/openems-env`. Adjust the two exports
for other installations.

```sh
git clone https://github.com/bk-squared/rfx.git software/rfx-boxes
git -C software/rfx-boxes checkout --detach 442f90
export BOXES_PYTHON="$PWD/software/cpu/bin/python"
export OPENEMS_PYTHON="$PWD/software/openems-env/bin/python"
python tools/run_study.py --list 29
python tools/run_study.py 29
```

The runner selects the checkout on `PYTHONPATH`, sets `RFX_SOURCE_SHA` from
its Git revision and enables CPU float64. To run individual listed commands,
use the interpreter for their environment. For the rfx steps first set

```sh
export PYTHONPATH="$PWD/software/rfx-boxes"
export RFX_SOURCE_SHA="$(git -C software/rfx-boxes rev-parse HEAD)"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Start with an unused `runs/boxes` directory. The rfx acquisitions reject
existing records. Resume at the first missing step using the listed commands.
For the reader and mesh tests alone, install pytest in the CPU environment
and run `"$BOXES_PYTHON" -m pytest -q sim/near_degenerate`. These tests
need no solver output.

## What the commands compute

All boxes have PEC walls, a 1 mm vertical 50 Ω wire port and nominal
relative permittivity 2.2. The design variable shifts a full-height block
at fixed conductivity. The shifts are 0, ±h and ±2h, with h = 0.0001 in rfx
and 0.01 in openEMS. Coordinates below are in mm.

1. `acquire_control.py` bisects the pulse bandwidth for the as-built
   24 × 36 × 10 control. The port is at (6, 9) and the block spans
   [11, 13) × [8, 10). The resulting fractional bandwidth is
   0.28731201171875, with 123 bins and source end at step 1249.
   `acquire_spacing.py` runs the three B-ii designs in `designs.json`.
   `read_control.py` measures the four sets of crossings and evaluates
   their comparison rules.
2. `acquire_pair.py` uses the second B-ii design for C1 and C2. Both have
   a 24 × 25 × 10 box, port at (6, 6), fractional bandwidth
   0.24813280105590818 and 21 bins from 9.0700751 to 9.3883083 GHz.
   C1 uses [5, 7) × [18, 20) and C2 uses [9, 11) × [5, 7).
   The 0.5 mm C1 source ends at step 1266. The reference, reading and
   rules steps produce the six coarse summaries in `runs/boxes/summaries`.
3. `acquire_mesh.py` records each shift separately at 0.25 and 0.125 mm,
   then identifies the poles and reads each full ladder. The nominal 200 ns
   rfx records have 209801, 419601 and 839202 steps in order of refinement.
   The first eligible C1 rows are 2532, 5064 and 10128. The sensitivity
   crossings are 6799, 15009 and 30018 steps (6.48, 7.15 and 7.15 ns).
   The fine-mesh TM210 Q values of 300.2 and 302.0 exceed the coarse
   Q check. The reader retains both mesh results.
4. `acquire_comparison.py` uses a Gaussian pulse, shifts 0 and ±h, and
   an energy stop of 1e-6 or 200 ns. `read_comparison.py` uses the first
   15 ns of native traces for poles and the full native spectra for the
   S11 comparison. Each solver uses its own source end for fitting.
5. `acquire_openems.py` uses the matched modulated pulse, all five shifts
   and 218635 steps without early stopping. `read_openems.py` checks the
   excitation and native timestamps, then computes the reference and the
   same ladder. Voltage and current offsets are (0, 0.5) steps in openEMS
   and (1, 0.5) in rfx.
6. `reduce.py` writes `near_degenerate_modes.csv` and
   `near_degenerate_stage1.csv` under `runs/reduced/data` and a joined
   `runs/near_degenerate.csv` with half-widths and time ratios. The first
   two files use the columns and row order of [the distributed data](../../data/).
   Use `--destination` to select another output directory.

## Reading the tables

The long-record DFT is checked at two thirds of its length and at twice
the perturbation size. Starting at twice the source-end step, the reader
finds the first length T1 accepted for all five traces. It then takes
distinct ceilings of T1 × 1.025ᵏ through the lesser of 30 ns and half the
long record. Each crossing starts the final uninterrupted sequence of
finite relative errors at most 1%. The sensitivity P re-identifies poles
at both signs of a 1e-6 step along the measured record derivative.

`T1_ns` gives the first eligible length. C1 passes the S11 test from that
row, so it gives an upper bound on the S11 crossing. `Tp_ns` gives the P
crossing. `L` is the natural log of the P to S11 crossing ratio, using T1
for a crossing at or before the first row. The joined file uses unrounded
L. The distributed table prints 1.087 at 0.125 mm. The recorded step
ratios 15009/5064 and 30018/10128 both give 1.086493, which the projection
rounds to 1.086 at both meshes.

`rho` is the ratio of the magnitudes of the two complex pole derivatives.
`delta` is the complex pole separation times the record duration at four
source-end times, divided by 4π. For the openEMS table row the projection
uses the rfx duration for comparability (0.545). The separate Gaussian
comparison retains the native duration (0.862). The half-width spacing
uses the frequency difference divided by the mean of f/(2Q) for the two
modes.

To check only the arithmetic on the rounded distributed tables, run

```sh
python sim/near_degenerate/reduce.py --data data --out runs/boxes-published.csv
```

## Measured CPU resources

Times are wall seconds. Peaks are GiB. A dash means the peak was not recorded.
The openEMS acquisition peaks are process RSS. No GPU is required.

| Calculation | CPUs | Seconds | Peak GiB |
|---|---:|---:|---:|
| C0 reference / reading | 6 / 4 | 978 / 990 | 2.78 / 2.62 |
| B-ii reading, per case | 4 | 679–1442 | 2.59–2.79 |
| C1 reference / reading at 0.5 mm | 6 / 4 | 1003 / 1568 | 3.07 / 2.70 |
| C2 reference / reading | 6 / 4 | 1030 / 1506 | 3.06 / 2.74 |
| C1 at 0.25 mm, per shift / reading | 6 / 4 | 1597–6018 / 1519 | — / — |
| C1 at 0.125 mm, per shift / reading | 6 / 4 | 29357–72971 / 1115 | — / 3.50 |
| Gaussian openEMS, three shifts / comparison | 8 / 4 | 78 / 57 | 0.079 / 2.07 |
| Matched openEMS, per shift | 8 | 42–44 | 0.085 |
| Matched openEMS reference / reading | 4 | 34 / 1244 | 1.88 / 2.63 |

The separate 0.125 mm timing trial peaked at 3.18 GiB on six CPUs.
The full refined acquisitions used a 16 GiB allocation each. Allow up to
about 20 hours per finest-mesh shift based on the observed times.
