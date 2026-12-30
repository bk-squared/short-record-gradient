# Sensitivities of coupled-resonator filters at the single-pole rule

Section V-C applies `T = 6.64/alpha_min`, derived for one dominant pole, to filters with several poles in the passband.
This calculation gives what a simulation of that length leaves out of every sensitivity of S11 and S21, for lossless
Butterworth filters and Chebyshev filters with 15, 20 and 26 dB return loss, each of order 2 to 10.
It uses NumPy and SciPy and no FDTD solver. It takes minutes at most on one CPU core.

The model is the coupled-resonator equation `da/dt = A a + b` with `A = -(jM + diag(R1, 0, ..., Rn))`. `M` holds the
resonator frequencies on its diagonal and the inter-resonator couplings beside it; `R1` and `Rn` are the normalized
loadings of the two ports, `R1` inversely proportional to the external Q. The passband is `-1` to `1`.
The block matrix of `A` and its derivative carries a response and its sensitivity together, so the part that arrives
after time `T` is exact, without time stepping.

Run from the repository root:

```sh
python sim/coupled_resonator_filters/filter_table.py --output runs/coupled_resonator_filters.csv
```

Compare the file with `data/coupled_resonator_filters/errors.csv`; `tools/regenerate.py --check` does the same comparison
within a relative difference of 1e-6. The command also prints the largest values of each parameter kind and the
largest difference between the sensitivity of S21 to `R1` and `S11 S21/(2 R1)`.

| Column | Meaning |
|---|---|
| `filter`, `return_loss_db`, `order` | Filter; the return loss is empty for Butterworth |
| `response`, `parameter`, `kind` | S11 or S21; `f3` is resonator 3, `M3,4` the coupling between 3 and 4, `R1` the loading of port 1 |
| `alpha_min` | Decay rate of the slowest pole, in half passbands |
| `error_at_rule` | Band error of Section II-D at 6.64/alpha_min: largest missing part over the passband, divided by the largest sensitivity over the passband |
| `decay_times_for_1_percent` | Simulation time after which the band error stays below 1 %, times alpha_min |

| Definition | Value | File |
|---|---|---|
| `ORDERS` | 2 to 10 | [`filter_table.py`](filter_table.py) |
| `RETURN_LOSSES_DB` | Butterworth, 15, 20, 26 | [`filter_table.py`](filter_table.py) |
| `FREQUENCIES` | 401 points from -1 to 1 | [`filter_table.py`](filter_table.py) |
| `DECAY_TIMES` | 1 to 16, steps of 0.2 below 6.6 and 0.1 above 6.8, with 6.64 | [`filter_table.py`](filter_table.py) |

Losses, transmission zeros and couplings between nonadjacent resonators are not included.

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root.

```sh
python tools/run_study.py --list 33
python tools/run_study.py 33
```

This stage uses the plotting environment on CPU. After a successful run in a disposable clone,
`python tools/reduce_study.py 33 --out data` installs `coupled_resonator_filters/errors.csv` for the readers.
