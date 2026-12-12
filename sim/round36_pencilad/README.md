# Earlier derivative through the matrix pencil

This implementation is superseded. Its eigenvalue-array ordering gave six incorrect derivative cells.
The corrected Section VI-D comparison is described in [extrapolation](../extrapolation/README.md) and stored in
`data/coupling/n11_cells.csv` with `route=pencil`. `data/round36_pencilad/arm_a.csv` is retained as an earlier comparison
because the newer scripts import functions from this folder.

The intended sequence first runs [the earlier perturbed-response calculation](../round35_extrapfd/README.md),
then loads its raw input descriptions and diagnosis module, forms a nominal reduced pencil and takes a JVP.
Use CPU JAX/jaxlib 0.10.2, NumPy 2.4.6 and SciPy with float64.
Original processor model and total wall time: not recorded.

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--extrap-pencil-ad-output-root` | New pencil-comparison output directory | This script | Current scripts | `runs/extrap-pencil` |
| `--extrap-pencil-ad-rfx-checkout` | External rfx identification source | External checkout | `f5271ac350` | `software/rfx-identification` |
| `--extrap-pencil-ad-predecessor-results` | Result directory of the earlier perturbed-response comparison | `round35_extrapfd/extrap_fd.py` | Same identification source | `runs/extrap-fd` |

Imported predecessor arguments from `round35_extrapfd/README.md` are also required in the same invocation.
There is no complete fresh-clone command because the external diagnosis input is absent. Even with that input,
this predecessor must not be used to certify the six corrected cells. The numerical check of those cells is
`python tables/pencil_values.py`, run from the repository root with no solver.
