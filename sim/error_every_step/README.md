# Sensitivity error at every time step

Section IV-A compares the simulated truncation error at resonance with
`(1 + alpha T) exp(-alpha T)`. The ratio uses the error of the sensitivity relative to
the sensitivity from the reference record. The comparison starts at one decay time
and ends at eight (five in openEMS). It includes a time step only where the error
is at least ten times the error floor.

## Reproduce the comparison

Use the [solver setup](../../REPRODUCE.md) and run from the repository root.
The first command shows the steps. The second runs studies 1, 2, 3 and 5 first,
then analyzes their records with NumPy on CPU.

```sh
python tools/run_study.py --list 36
python tools/run_study.py 36
```

If the records are already in place, run `python tools/run_study.py --only 36`.
Study 2 must use `--record-tau-d 17` for both cavities. The following paths are relative to `runs/`.

| Study | Input | Calculation |
|---|---|---|
| [1](../cavity_rfx/README.md) | `cavity/board_1/` and `cavity/board_2/`, each with `plan.json` and `reference.npz` | [kept.py](kept.py) uses the voltage, current and their sensitivities at TM110, TM210 and TM120. |
| [2](../cavity_rfx/README.md) | `e4/q1000/e4_record.npz` and `e4/q3000/e4_record.npz` | [beside.py](beside.py) identifies the three modes from each record, then [neighbour.py](neighbour.py) compares their tails. |
| [3](../meep_2d/README.md) | `meep-stage4/q1000_reference_modes.npz` and `meep-new/reference_h3e-05.npz` | [meep1000.py](meep1000.py) and [kept.py](kept.py) take central differences of the monitor field DFT. |
| [5](../openems/README.md) | `openems-cavity/reference.json`, `openems-cavity/h_plus/port_record.npz` and `openems-cavity/h_minus/port_record.npz` | [kept.py](kept.py) takes central differences of S11. |

For studies 1, 3 and 5, the reader also needs the distributed tables in `data/`.
The scripts compare the ratio at the tabulated times with the stored ratios
(`control_worst` is the largest absolute difference, with a tolerance of 0.001).

Study 2 records 17 dielectric decay times. For the reference lengths in Section III,
[common.py](common.py) uses the first 499104 steps at dielectric Q of 1000 and
1128257 steps at 3000. These counts follow from the two `row_own_poles_Qd*_TM110.json`
files as `round(reference_slow_decay_times / alpha_per_window[0] / dt)` with
`dt = 9.532874347654823e-13` seconds. They correspond to 15.6 and 14.0 decay
times of TM110, respectively. Both calculations below use those same prefixes.

For the two cavities with a slower neighbor, [repole.py](../cavity_rfx/repole.py)
identifies the poles in three windows. The decay rate in each window must agree
with the first to within 0.25%. The first window gives the frequencies and decay rates
for the DFT comparison. The floor includes the change in sensitivity between twelve
decay times of the slowest mode and the end of the record.

## Read the results

Compare `runs/reduced/data/error_every_step/` with [the distributed data](../../data/error_every_step/).

- Each `row_*.json` gives the number of eligible steps, the minimum and maximum ratio
  and the corresponding values of `alpha T`. The largest deviation from unity is the
  larger of `abs(ratio_min - 1)` and `abs(ratio_max - 1)`. At TM210 of the cavity with
  loaded Q of 2607 the deviation reaches 4.3134%, slightly above 4.3%.
- In `neighbour_*_TM210.json`, the TM120 entries give the separation in half-widths
  of TM210 and the ratio of the decay rates. The last time above 1% error is taken
  over all time steps. The comparison of the fitted mode terms uses every 50th step.
- The CSV curves are samples for plotting. The distributed curves cover studies 1, 3
  and 5. Use the JSON extrema for every-step comparisons. A rerun also writes the
  curves of the two cavities with a slower neighbor. [common.py](common.py) keeps the
  two extrema and the last eligible step above 1% error along with an evenly spaced
  subset. The fitted mode curves retain the extrema in each interval.
