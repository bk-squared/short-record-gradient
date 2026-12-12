# Other initial designs and step sizes of the optimizer

Section VII-B checks three initial designs and three step sizes on the square two-pole filter. The split shift at one decay time stays within 0.021 of the equal-pole shift, 1.238.

Use rfx `4c7bbf2`. Use [the rfx environment](../../environments/rfx.md), JAX 0.10.2, NumPy 2.4.6 and SciPy. Acquisition uses float32 on a GPU; later identification uses a separate CPU float64 environment.

After the square-filter qualification, the nominal command for an over-coupled start is:

```sh
export PYTHONPATH="$PWD/software/rfx-design"
export REPRO_RFX_CHECKOUT=software/rfx-design
export N5_GPU=1
export RFX_SOURCE_SHA=4c7bbf2fb07ca139ed470b1353164e48cfa6386d
python sim/twopole_square/n5_arm.py --record A1 --start over --factor 0.4 --out runs/alternative-start --square-root runs/square
```

The qualification is distributed. First run the square-filter start calculation; `--square-root` names its output root.
This sequence has been checked by reading its inputs and writers; native execution remains unverified.
`n5_continue.py` resumes saved optimizer states; `n5_eval.py` evaluates long responses; `n5_ends.py` reduces last-ten-iteration means.
Do not use `--kill-after` for a normal run: it is an interrupted-run test. `--evaluations` limits how many iterations are performed in one invocation.

## Restored square-study dependency

The qualified input and reference iterations are now in `../two_pole_square/`.
First run that folder's start command, which writes `runs/square/start/start_gate.json`.
Pass `--square-root runs/square` to `n5_arm.py` and `n5_continue.py`; the argument names the regenerated start gate.
The frozen input remains the distributed qualification. `iterations_A1.csv` and `iterations_B.csv` are the
original numerical reference paths used by `n5_eval.py`. The continuation keeps its own initial design and step size.


## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--out` | New optimizer output/checkpoint directory | Current command | Current scripts | `runs/alternative-start` |
| `--record` | Fixed duration: A1 is one decay time, B is 6.6 | User setting | Same optimizer | `A1` |
| `--start` | Initial design of the manuscript, or one with larger or smaller coupling | Qualified square-filter start | Same source | `over` |
| `--factor` | Step limit scale 0.2,0.4,0.8 | User setting | Same optimizer | `0.4` |
| `--arms`, `--n5-ends-input-1` | Root of saved per-design iteration CSVs | `n5_arm.py` and `n5_continue.py` | Same source | `runs/alternative-starts` |
| `--n5-ends-input-2` | Parent of a new endpoint reduction directory | Current reduction | Same source | `runs/alternative-ends` |

## Comparison and limitations

The retained outputs are `data/twopole_square/n5_table.csv`, `n5_ends_80.csv` and `n5_ends_120.csv`. Compare the endpoint split, center and last-ten-iteration mean using the same iteration limit; four runs needed 40 additional updates. `tables/text_values.py` checks the 0.021 departure from `n5_table.csv`.

The current public scripts need the original prepared square-filter inputs before this comparison can be regenerated. Last-ten-iteration means are not interchangeable with a final single iterate.

One continuation specification requests one RTX A6000 GPU, 4 CPU cores, 16 GiB RAM and 12 GiB scratch, with a two-hour limit. Total measured wall time was not recorded.

The commands select installed rfx `4c7bbf2` through `PYTHONPATH` pointing to
`software/rfx-design`. `REPRO_RFX_CHECKOUT` supplies that source tree to geometry helpers
imported after argument parsing; these entry points do not accept `--rfx-checkout`.
