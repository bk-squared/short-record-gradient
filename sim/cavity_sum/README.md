# Between-mode cavity sum

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Reply 1.12, 28-pole sum

Reuse the stored-board full-band fit on the same window. The 28-pole sum is evaluated between TM210 and TM120. Inspect the pairing status at the transmission zero.

```sh
python tools/run_study.py --list 28
python tools/run_study.py 28
```

This stage uses rfx fdcbad7 on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (20). The first command displays the expanded sequence without starting a solver.

Order of operations follows `a4c_between_poles_cavity.py`.

The numerical outputs include `runs/cavity-sum/a4c_curves.csv`, `runs/cavity-sum/a4c_result.json`.
