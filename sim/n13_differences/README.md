# Finite-difference step reliability

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### III-C, finite-difference steps

Generate the h/2 traces at Qd of 300 and 1000, h/3 at the highest Q and doubled steps for the tutorial ring. Read both existing openEMS step pairs. Inspect the status of all six rows. No extra correction or external precision certificate is assumed.

```sh
python tools/run_study.py --list 22
python tools/run_study.py 22
```

This stage uses Meep 1.34.0 on CPU, rfx b56d5a on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (24, ring, 23). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n13_runs.py` → `n13_rows.py`.

The numerical outputs include `runs/rows/meep_q1000.json`, `runs/rows/meep_q2827.json`, `runs/rows/meep_q300.json`, `runs/rows/openems_cavity.json`, `runs/rows/openems_patch.json`, `runs/rows/tutorial_ring.json`.
