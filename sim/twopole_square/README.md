# Other initial designs and step sizes of the optimizer

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. R1, starts and step sizes

The comparator uses the two supplied iteration tables. All eight additional paths run to iteration 80.
Four continue to iteration 120 (`a1_half`, `b_over`, `b_under` and `b_half`). For these four paths Fig. R1
uses the continued trajectories and the endpoints in `runs/ends120/ends.csv`. The other four endpoints
come from `runs/ends80/ends.csv`. Each endpoint evaluates the mean of the last ten designs, including the
final iteration. The comparator supplies the two original endpoints.

```sh
python tools/run_study.py --list 12
python tools/run_study.py 12
```

This stage uses rfx 4c7bbf2 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (11). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n5_eval.py` → `n5_arm.py` → `n5_continue.py` → `n5_ends.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `letter/r1/ends.csv`, `letter/r1/submitted_A1.csv`, `letter/r1/a1_under.csv`, `letter/r1/a1_over.csv`, `letter/r1/a1_half.csv`, `letter/r1/a1_double.csv`, `letter/r1/submitted_B.csv`, `letter/r1/b_under.csv`, `letter/r1/b_over.csv`, `letter/r1/b_half.csv`, `letter/r1/b_double.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 12 --out data` installs these files for the readers.
