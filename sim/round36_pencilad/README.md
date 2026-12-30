# Derivative through the matrix pencil, first implementation

This is the first implementation of the derivative through the matrix pencil. The paper uses the implementation of
[the extrapolation study](../extrapolation/README.md), which pairs each eigenvalue with its pole and whose results are in
`data/coupling/n11_cells.csv` with `route=pencil`. That study imports functions from this folder.

Here the pairing follows the order in which the linear-algebra library returns the eigenvalues, so some cells of
`data/round36_pencilad/arm_a.csv` hold the derivative of another pole, and which ones depends on the machine:
six in the distributed file. No value of the paper comes from this file.

The intended sequence first runs [the earlier perturbed-response calculation](../round35_extrapfd/README.md),
then loads its raw input descriptions and diagnosis module, forms a nominal reduced pencil and takes a JVP.
Use CPU JAX/jaxlib 0.10.2, NumPy 2.4.6 and SciPy with float64.

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--extrap-pencil-ad-output-root` | New pencil-comparison output directory | This script | Current scripts | `runs/extrap-pencil` |
| `--extrap-pencil-ad-rfx-checkout` | External rfx identification source | External checkout | `f5271ac350` | `software/rfx-extrapolation` |
| `--extrap-pencil-ad-predecessor-results` | Result directory of the earlier perturbed-response comparison | `round35_extrapfd/extrap_fd.py` | Same identification source | `runs/extrap-fd` |

The runner supplies the earlier comparison and checkout. Verify the corrected cells separately with

`python tables/pencil_values.py`, run from the repository root with no solver.

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Cells of the first implementation

Study 17 generates the values of the paper.

```sh
python tools/run_study.py --list pencil
python tools/run_study.py pencil
```

This stage uses rfx f5271a on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (fd). The first command displays the expanded sequence without starting a solver.

Order of operations follows `extrap_pencil_ad.py`.

The numerical outputs include `runs/pencil/arm_a.csv`, `runs/pencil/gates.json`.
