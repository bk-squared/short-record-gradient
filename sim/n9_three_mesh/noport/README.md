# Cavity without port loading

This auxiliary calculation separates dielectric loss and wire-port loading in the mesh comparison of Section VIII-C.
`noport_run.py` acquires the field response, reads the realized loss coefficients, and identifies its pole.
The parent [mesh instructions](../README.md) describe the geometry and comparison.
Use float32 rfx `fdcbad7` for acquisition and CPU float64 rfx `b56d5abaa7` for identification, with JAX 0.10.2,
NumPy 2.4.6 and SciPy. Processor model and measured total wall time: not recorded.

| Argument | Expected artifact | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `mode` | `acquire`, `coeff`, or `identify` stage | User setting | Current scripts | `coeff` |
| `--dx-mm` | One or more meshes: 0.5,0.25,0.125 mm | User setting | Same scene | `0.5` |
| `--out` | New response, coefficient or pole-analysis directory | Current stage | Current scripts | `runs/no-port` |
| `--record-dir` | Acquired no-port response and metadata | `noport_run.py acquire` | Same mesh | `runs/no-port` |
| `--noport-run-revision-1` | Included scene revision, matching ACC_SOURCE_SHA | Clean companion checkout | Current companion revision | Output of `git rev-parse HEAD` |
| `--noport-run-revision-2` | Later pole-identification revision | Public rfx checkout | `b56d5abaa7` | `b56d5abaa7` |

Set `RFX_SOURCE_SHA` to the acquisition revision and `ACC_SOURCE_SHA` to the clean companion revision;
set `JAX_ENABLE_X64=false` for acquisition and true in the separate CPU identification interpreter.
The exact original record preparation for the complete no-port comparison is not established as a local command chain.
The retained realized-coefficient outputs are `data/n9_three_mesh/noport/dx{0.5,0.25,0.125}/coeff.json`.
Compare coefficient bits and realized loss rates, not the nominal dielectric-Q input alone.
