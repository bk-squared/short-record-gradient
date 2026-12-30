# Earlier derivative through the matrix pencil

This implementation is superseded. Its eigenvalue-array ordering gave six incorrect derivative cells.
The corrected comparison in Fig. 7 is described in [extrapolation](../extrapolation/README.md) and stored in
`data/coupling/n11_cells.csv` with `route=pencil`. `data/round36_pencilad/arm_a.csv` is retained as an earlier comparison
because the newer scripts import functions from this folder.
The cells that the ordering error spoils depend on the order in which the linear-algebra library returns the eigenvalues, so a rerun on another machine can spoil different cells. A rerun on 2026-12-15 on a lab cluster CPU node reproduced 14 of the 18 `relative_error_a` cells of `data/round36_pencilad/arm_a.csv` within a relative difference of 2e-4, and every `relative_error_m` and finite-difference cell within 1e-6. Four cells came out wrong where the distributed file has them right, or the reverse: 5 ns P+F (142 % against 101 %), 25 ns P+F (177 % against 0.23 %), and 52.6 ns P and P+F (142 % against 0.35 % and 0.32 %). No value in the paper or the letter is taken from this folder. Study 17 writes the pencil cells of Fig. 7 and response letter Table R1 in `data/coupling/n11_cells.csv`. [Study 38](../extrapolation_dense/README.md) evaluates the additional times of Section VI-D.

The intended sequence first runs [the earlier perturbed-response calculation](../round35_extrapfd/README.md),
then loads its raw input descriptions and diagnosis module, forms a nominal reduced pencil and takes a JVP.
Use CPU JAX/jaxlib 0.10.2, NumPy 2.4.6 and SciPy with float64.
Original processor model and total wall time: not recorded.

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--extrap-pencil-ad-output-root` | New pencil-comparison output directory | This script | Current scripts | `runs/extrap-pencil` |
| `--extrap-pencil-ad-rfx-checkout` | External rfx identification source | External checkout | `f5271ac350` | `software/rfx-extrapolation` |
| `--extrap-pencil-ad-predecessor-results` | Result directory of the earlier perturbed-response comparison | `round35_extrapfd/extrap_fd.py` | Same identification source | `runs/extrap-fd` |

The runner supplies the earlier comparison and checkout. Verify the corrected cells separately with


`python tables/pencil_values.py`, run from the repository root with no solver.

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### VI-D, earlier pencil comparison

These historical cells support comparison with the corrected implementation. Study 17 generates the paper values.

```sh
python tools/run_study.py --list pencil
python tools/run_study.py pencil
```

This stage uses rfx f5271a on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (fd). The first command displays the expanded sequence without starting a solver.

Order of operations follows `extrap_pencil_ad.py`.

The numerical outputs include `runs/pencil/arm_a.csv`, `runs/pencil/gates.json`.
