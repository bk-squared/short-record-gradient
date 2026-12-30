# Study 38 · Late-time extrapolation at additional simulation times

Sections VI-B to VI-E and Table III compare the extrapolated sensitivity with the converged
sensitivity of the same discrete model. Fig. 7 marks a subset of the times. Its inputs stay in
studies 1, 17 and 18. The other times are in [the dense tables](../../data/extrapolation_dense/).
Errors are fractions except for the magnitude of S11 in dB. Times are in ns.

## Reproduce the comparison

From the repository root, after the [environment setup](../../REPRODUCE.md), run

```sh
python tools/run_study.py --list 38
python tools/run_study.py 38
```

Use `python tools/run_study.py --only 38` with the following results already present under `runs/`.

| Study | Inputs |
|---|---|
| 1 | `cavity/board_{1,2}/` with the plan, reference and frequency bins |
| depths | `depths/d{0.5,1.0,1.5,2.0,2.5}/` with the reference, geometry and identification |
| 16 | `robustness/` with the setting fits at 27578 and 55156 steps |
| 17, 34 | `reduced/data/coupling/n11_cells.csv` and `restored_term.csv` for the common times |
| 3 | `meep-stage4/`, `meep-stage5/`, `meep-old/` and `meep-new/` with traces, completion references and tables |
| 7 | `patch/{reference,completed_1,completed_2}.npz` |

The cavity and coupling fits use the CPU extrapolation environment with JAX float64.
The Meep calculation reads the three saved traces per cavity. The patch step runs rfx
on a CUDA GPU at each time. Use `python tools/run_step.py 38` to see the independent steps.
For a long scan, run its `scan.py` command in the same environment with
`--shard i --count N` for each index from 0 through N minus one, sharing one output directory.
Then run the unsharded study with `--only --resume`. Each scan skips completed cells.
Use a new output directory when the input records change.

The computation writes `runs/extrapolation_dense/`. The collection steps require every planned
cell. The last step projects the results to `runs/reduced/data/extrapolation_dense/`. To check
the new results in a disposable clone, run `python tools/reduce_study.py 38 --out data`,
then `python tables/table3_cost.py` and `python tables/text_values.py`.

## Reading the times

- `cavity_q5025.csv` contains 69 times with port signals and the same times with the three probes.
  `cavity_q2607.csv` has 47 times with probes. `cavity_fine.csv` adds a finer grid with probes
  at 117 and 50 times, respectively. Combine both grids for each cavity. A time qualifies only
  if the sensitivity error at TM110 stays within 1 % at it and every later test. For loaded Q 5025
  the last failure is at 45.98 ns. The next time is 46.2297 ns. Table III rounds the time upward
  and the ratio of the direct DFT time to this time downward, both to one decimal place.
  For loaded Q 2607 the table keeps the upper bound from the original tests and checks all
  intermediate and later times from that bound. No statement is made between tests.
- `meep.csv` combines the original times (`stored_time`) with a grid from the excitation limit
  to one decay time. The dense grid can establish a stronger bound. At dielectric Q 3000 the
  first stored test was at 15.69 ns and the additional tests reach back to 8.48 ns.
- `patch.csv` gives 56 times and five frequencies. At the patch minimum the original test
  at 2.63 ns fails the 0.05 dB magnitude limit. The next original test at 5.27 ns meets both
  limits, as does every later dense test. On the denser grid alone both conditions hold from
  4.55 ns. Table III retains the original test at 5.3 ns. The control uses the study 7 rerun in `runs/patch/`.
  Against the rerun used for these fits, the 2.63 ns difference was about 0.000011 in relative
  sensitivity error and the 5.27 ns difference was about 0.0000054. Against the distributed
  `table3/patch_completion.csv` the differences are 0.00000165 and 0.00001008, respectively.
  The latter just exceeds the absolute control tolerance of 0.00001. Both sets of results
  give the same decision on the two accuracy conditions. See
  `runs/extrapolation_dense/controls.json` for comparisons with a new study 7 run.
- `settings_dense.csv` gives 55 times for each of eleven settings and 35 further times at a
  relative threshold of 1e-8. The nine settings in the 0.75 % comparison exclude that threshold
  and the window starting at 0.6 of the record. The short-window and coarse-sampling results
  at 131 ns and the median sensitivity results with white noise come from study 16.
  `b_noise_0.json` through `b_noise_3.json` give the decay-rate comparison. At each SNR use
  the largest decay-rate error over the five seeds. Two channels mean the port alone and
  five include the field probes. The control step also compares overlapping decay-rate errors
  against the distributed settings of study 16 and prints the largest difference.
- `cells.csv` gives 38 times at each of five couplings, with and without probes. `cells_fine.csv`
  adds 72 port-only times at the weakest coupling. The two pencil-derivative exceptions are
  near 31.07 and 49 ns. Differences of error magnitudes bound the change of the complex
  sensitivity from below, in units of the converged sensitivity. Use the nearest test to
  0.5 ns earlier. `restored_term_dense.csv` repeats study 34 at the 38 times using the poles
  saved in `cells/d0.5/` by this study.

## Rerun of 2026-12-30

The study was repeated in part from a clean copy, with the records of studies 1, 3, 7 and depths
from their own clean-copy reruns.

| Table | Repeated | Largest difference from the distributed table |
|---|---|---|
| Cavity, settings and coupling fits | 42 of 1444, evenly spaced in each list | 3e-8 in any error; all pole counts equal |
| `meep.csv` | all 145 rows | 5e-9 in the sensitivity error |
| `patch.csv` | all 56 times | 3.7e-5 in the sensitivity error, 1.4e-4 dB in the magnitude of S11 |

The patch differences exceed the control tolerance of `controls.py` (0.1 % of the value or 0.00001)
in 42 of the 336 compared values. No time changes its decision on the 1 % or the 0.05 dB condition, and both hold
from 4.55 ns as in the distributed table. This run took its reference from another rerun of study 7
than the distributed table did.

Not repeated: the other fits, `restored_term_dense.csv`, the four noise files and the control step.
One fit job with 8 GiB of host memory was stopped at that limit and finished on its second start.
Allow more than 8 GiB.
