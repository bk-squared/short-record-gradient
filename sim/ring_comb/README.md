# Ring comb-mode sum

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Reply 2.4, comb sum

Read the tutorial nominal and signed records, identify the comb, then sum the differentiated pole terms. The curves retain the between-mode samples behind the 2.1 percent comparison.

```sh
python tools/run_study.py --list 27
python tools/run_study.py 27
```

This stage uses rfx b56d5a on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (ring). The first command displays the expanded sequence without starting a solver.

Order of operations follows `a4_between_poles.py`.

The numerical outputs include `runs/comb/a4_curves.csv`, `runs/comb/a4_result.json`.
