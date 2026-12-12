# openEMS

The recorded solver is openEMS 0.37.0 with CSXCAD 0.7.0 and their Python bindings.
NumPy, SciPy and Matplotlib are required. Their versions in the original openEMS runs were not recorded.
The binding build options, compiler version and native dependency versions were not recorded.
The scripts use float64 host arithmetic. openEMS uses its installed native solver arithmetic.

The tutorial is an external [openEMS checkout](https://github.com/thliebig/openEMS) at
`2000574e8785667a4ad107ad32a304a5034d872a`. Place it at `software/openEMS` in the examples.
`python/Tutorials/Simple_Patch_Antenna.py` is read at run time and its checksum is verified.
Also supply the public rfx checkout at `fdcbad7` as `software/rfx-cavity`: the scripts load
`tests/crossval/_openems_tutorial_gate.py` from it. This helper verifies the tutorial geometry and solver output.

```sh
export RFX_OPENEMS_COMMIT=2000574e8785667a4ad107ad32a304a5034d872a
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export MPLBACKEND=Agg
```

`RFX_OPENEMS_COMMIT` records the source checkout used to build openEMS. Set it to the actual checkout revision;
the value above is appropriate only if that is the source used. It is distinct from the binding version.
The `sim/openems/o2_openems.py` commands also need `--openems-checkout software/openEMS` and `--rfx-checkout software/rfx-cavity`.
The native-stopping and residue entry points import installed openEMS/CSXCAD bindings and need only
the rfx comparison-source argument; they do not accept `--openems-checkout`.
The former selects tutorial source, while the latter selects the external comparison helper.
Neither argument installs the native libraries. Install those libraries and bindings before the Python packages.
