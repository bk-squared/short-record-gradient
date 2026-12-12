# Other initial designs and step sizes of the optimizer

Section VII-B checks three initial designs and three step sizes on the square two-pole filter. The split shift at one decay time stays within 0.021 of the equal-pole shift, 1.238.

Use rfx `4c7bbf2`. Use [the rfx environment](../../environments/rfx.md), JAX 0.10.2, NumPy 2.4.6 and SciPy. Acquisition uses float32 on a GPU; later identification uses a separate CPU float64 environment.

After the square-filter qualification, the nominal command for an over-coupled start is:

```sh
export N5_GPU=1
export RFX_SOURCE_SHA=4c7bbf2fb07ca139ed470b1353164e48cfa6386d
python sim/twopole_square/n5_arm.py --record A1 --start over --factor 0.4 --out runs/alternative-start --rfx-checkout software/rfx-design
```

This is conditional on the missing `two_pole_square/frozen_r27.json` and the original qualification layout.
`n5_arm.py` still refers to the original square-study directory name, so the above is not a verified standalone command.
`n5_continue.py` resumes saved optimizer states; `n5_eval.py` evaluates long responses; `n5_ends.py` reduces last-ten-iteration means.
Do not use `--kill-after` for a normal run: it is an interrupted-run test. `--evaluations` limits how many iterations are performed in one invocation.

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
