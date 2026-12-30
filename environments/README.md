# Software environments

`bash environments/setup.sh` prepares all of the following inside `software/` except openEMS itself and a GPU driver;
`bash environments/setup.sh --help` lists its parts. The table says what each specification records.

| Calculation | Specification | What is known |
|---|---|---|
| Plotting and tables | [plotting.txt](plotting.txt) | Versions of the analysis environment used for the distribution; SciencePlots version not recorded |
| rfx acquisition and JAX analysis | [rfx.md](rfx.md) | Structure revisions, JAX and jaxlib versions, field precision; GPU plugin and driver versions not recorded |
| Meep, including its adjoint interface | [meep.yml](meep.yml) | Python 3.11, Meep 1.34.0, NumPy 1.26.4 and SciPy 1.11.4 from the original installation command; other package versions not recorded |
| openEMS | [openems.md](openems.md) | Solver and CSXCAD versions and tutorial checkout; Python dependency versions not recorded |

The driver version of the GPU was not recorded in the runs of the paper.

For plotting, install with `python -m pip install -r environments/plotting.txt`.
For Meep, use `micromamba create -f environments/meep.yml` and activate `short-record-meep`.
Meep's adjoint interface is `meep.adjoint`; it is supplied with Meep and uses Autograd.
Matplotlib, Autograd and h5py were installed without version pins in the original Meep command.
The Meep command ran with one OpenMP and BLAS thread per process:

```sh
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

Do not combine Meep's NumPy 1.26.4 environment with JAX 0.10.2, which requires NumPy 2 or later.
The specifications preserve recorded versions and explicitly leave unrecorded versions unresolved;
they are not complete binary environment locks.
