# Other initial designs and step sizes of the optimizer

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Section VII-B, initial designs and step sizes

The comparator uses the two supplied iteration tables. All eight additional paths run to iteration 80.
Four continue to iteration 120 (`a1_half`, `b_over`, `b_under` and `b_half`). For these four paths the plot
uses the continued trajectories and the endpoints in `runs/ends120/ends.csv`. The other four endpoints
come from `runs/ends80/ends.csv`. Each endpoint evaluates the mean of the last ten designs, including the
final iteration. The comparator supplies the two endpoints of the base design. The clean-clone run of
2026-12-15 covers the acquisitions and the endpoint evaluations, not the projection of the four continued paths.

```sh
python tools/run_study.py --list 12
python tools/run_study.py 12
```

This stage uses rfx 4c7bbf2 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (11). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n5_eval.py` → `n5_arm.py` → `n5_continue.py` → `n5_ends.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `supplementary/optimizer_starts/ends.csv`, `supplementary/optimizer_starts/base_A1.csv`, `supplementary/optimizer_starts/a1_under.csv`, `supplementary/optimizer_starts/a1_over.csv`, `supplementary/optimizer_starts/a1_half.csv`, `supplementary/optimizer_starts/a1_double.csv`, `supplementary/optimizer_starts/base_B.csv`, `supplementary/optimizer_starts/b_under.csv`, `supplementary/optimizer_starts/b_over.csv`, `supplementary/optimizer_starts/b_half.csv`, `supplementary/optimizer_starts/b_double.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 12 --out data` installs these files for the readers.
