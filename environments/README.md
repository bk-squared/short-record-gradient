# Software environments

`bash environments/setup.sh` prepares the environments in `software/`; `--help` lists its parts.
openEMS and the GPU driver are installed separately.

| Calculation | Specification | Versions |
|---|---|---|
| Figures and tables | [plotting.txt](plotting.txt) | NumPy, SciPy, Matplotlib |
| rfx | [rfx.md](rfx.md) | rfx revision of each structure, JAX and jaxlib 0.10.2, NumPy 2.4.6 |
| Meep | [meep.yml](meep.yml) | Meep 1.34.0, Python 3.11, NumPy 1.26.4, SciPy 1.11.4 |
| openEMS | [openems.md](openems.md) | openEMS 0.37.0, CSXCAD 0.7.0, tutorial checkout |

The files list the versions recorded with the runs. The GPU driver version and the versions of SciencePlots and of the Python
packages in the openEMS runs were not recorded, nor were the processor and GPU models of the original runs.
The [reproduction guide](../REPRODUCE.md#3-studies) gives the time and memory of each study.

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

