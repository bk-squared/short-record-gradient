# Study 39 · Three differentiation methods on the patch

Section IV-D compares forward-mode AD, the discrete adjoint and central differences at
the same simulation time. The response letter tabulates the comparison at one, two,
three and four decay times.

Run from the repository root after the [environment setup](../../REPRODUCE.md).

```sh
python tools/run_study.py --list 39
python tools/run_study.py 39
```

With study 23 already present, use `python tools/run_study.py --only 39`.
The CPU identification environment reads `runs/residue/rfx/{analysis,reference}.json`
and `runs/residue/rfx/{reference,plus,minus}.npz`. Keep the patch checkout in
`software/rfx-patch` to reconstruct the nonuniform port grid. The discrete adjoint
and its forward-mode comparison are in [patch_reverse_ad.csv](../../data/patch_reverse_ad.csv).

`d_compact.py` accumulates the port transforms with the half-step correction for the current.
It differentiates the reflection coefficient and forms the central difference using the step
in the record metadata. Each error is relative to the converged sensitivity. The differences
between methods use the sensitivity at the same simulation time.

The output is `runs/patch_methods/d_compact.json`. The outer rows use the nearest step at
each requested time. For the three-way comparison use `same_steps`, which selects the
exact step count in the discrete-adjoint table from the five neighboring step counts.
`forward_control` compares the accumulated forward derivative with the saved forward
derivative. The 6.64-decay-time row has no discrete adjoint. The distributed copy of the output is
[patch_methods.json](../../data/patch_methods.json). Compare a rerun by its errors, to within 1e-6.
