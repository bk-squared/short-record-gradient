# rfx and JAX

Use a separate Python installation from Meep. The recorded JAX and jaxlib versions are 0.10.2;
NumPy is 2.4.6. The pencil comparison also records Python 3.11.2. The GPU runs use CUDA 12;
the CUDA driver and plugin patch versions were not recorded. SciPy is needed for pole fitting;
its version in these solver runs was not recorded. Matplotlib is used by some collectors;
its solver-run version was not recorded.

Install [rfx](https://github.com/bk-squared/rfx) in a separate checkout for each of the following revisions.
The examples use `software/rfx-cavity`, `software/rfx-patch` and `software/rfx-design` relative to this repository.
These are external checkouts, not folders distributed here.

| Structure | Public rfx revision | Arithmetic |
|---|---|---|
| PEC cavity and its wire ports | `fdcbad7` | JAX float32 fields, `jax_enable_x64=False`, default matrix multiplication precision |
| Patch and notch | `7ae9716` | JAX float32 fields; reverse AD uses the unpadded time trace |
| Single-pole and two-pole filters | `4c7bbf2` | JAX float32 fields |
| Double-precision AD and differences | `fdcbad7` plus the included coefficient routines | `JAX_ENABLE_X64=true`; see `sim/n13_ad_differences/` |
| Later pole identification for adaptive stopping and refined meshes | `b56d5abaa7` | CPU float64, independently of the acquisition precision |

```sh
python -m pip install 'jax==0.10.2' 'jaxlib==0.10.2' 'numpy==2.4.6' scipy matplotlib
python -m pip install --no-deps -e software/rfx-cavity
```

The first command describes the CPU analysis environment. For GPU acquisition install the CUDA 12 JAX build
of the same version using JAX's installation instructions and record the resulting driver and plugin versions.
The available records do not contain a portable GPU package lock.

```sh
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
```

`--rfx-checkout` supplies the selected source checkout to helpers that load tutorials or cross-validation inputs.
It is inherited by child Python processes through `REPRO_RFX_CHECKOUT`.
Importing an installed rfx package does not replace this source input.
Some entry points parse their own arguments before importing these helpers and do not accept
`--rfx-checkout`. For those commands set `REPRO_RFX_CHECKOUT` as shown in the folder README,
and select the installed rfx revision separately with `PYTHONPATH`. A source path alone does not
change a package already imported in that interpreter.

The later identification uses public rfx revision `b56d5abaa7`. Its `rfx/ringdown/__init__.py`
SHA-256 is `3d95a786666585b72cc550766dd94c1e7013dd34f19791ee1f7ef00d7a55c934`, exactly the
value checked by `sim/n6_stop_rule/n6_rule.py`. Use a separate checkout at `software/rfx-identification`.
Pass `--n6-rule-revision-1 b56d5abaa7` when a script imports that helper; the revision argument is
consumed before the script's own arguments. The checksum check still runs.

The earlier extrapolation implementation uses public rfx revision `f5271ac350`, in which the module is
`rfx/ringdown.py`. Use a separate checkout at `software/rfx-extrapolation`. Do not replace it with
the later identification checkout: the two scripts use different module layouts.

Arguments naming the revision of a copied scene implementation refer to this companion repository's
revision, not to rfx. On a clean public clone, use `git rev-parse HEAD` for that metadata and the corresponding
source environment variable. The scripts are included here and their exact bytes are listed in `MANIFEST.csv`.
