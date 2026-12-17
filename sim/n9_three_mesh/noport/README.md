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

## Native acquisition and identification

The response acquisition is supported at 0.5 and 0.25 mm; the 0.125 mm path here is a coefficient read.
In the GPU acquisition environment, with RFX_SOURCE_SHA and ACC_SOURCE_SHA as above:

```sh
export RFX_SOURCE_SHA=fdcbad700baeea99edefbf48a7af62006ca5c38e
export ACC_SOURCE_SHA=$(git rev-parse HEAD)
export PYTHONPATH="$PWD/software/rfx-cavity"
export REPRO_RFX_CHECKOUT=software/rfx-cavity
python sim/n9_three_mesh/noport/noport_run.py acquire --dx-mm 0.5 --out runs/no-port-0.5 --noport-run-revision-1 "$ACC_SOURCE_SHA" --noport-run-revision-2 b56d5abaa7
python sim/n9_three_mesh/noport/noport_run.py coeff --dx-mm 0.5 0.25 0.125 --out runs/no-port-coefficients --noport-run-revision-1 "$ACC_SOURCE_SHA" --noport-run-revision-2 b56d5abaa7
```

The acquisition writes `build.json`, `coeff.json` and `record.npz`. In the separate CPU identification environment:

```sh
export RFX_SOURCE_SHA=fdcbad700baeea99edefbf48a7af62006ca5c38e
export ACC_SOURCE_SHA=$(git rev-parse HEAD)
export N9_IDENT_PYTHONPATH="$PWD/software/rfx-identification"
export PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
export REPRO_RFX_CHECKOUT=software/rfx-cavity
python sim/n9_three_mesh/noport/noport_run.py identify --record-dir runs/no-port-0.5 --out runs/no-port-identification --n9-analyse-revision-1 b56d5abaa7 --n9-analyse-revision-2 "$ACC_SOURCE_SHA" --noport-run-revision-1 "$ACC_SOURCE_SHA" --noport-run-revision-2 b56d5abaa7
```

The identification helper also consumes `--n9-analyse-revision-1` (rfx `b56d5abaa7`) and
`--n9-analyse-revision-2` (the companion revision). Its worker receives both revisions and
uses `N9_IDENT_PYTHONPATH`; it does not import the acquisition package. The noise-study
input of `n9_analyse.py` is required only for that separate study, not for no-port identification.

Repeat acquisition and identification at 0.25 mm with separate outputs. The summary reads the three record windows and the nested check. The full-band window from 0.625 to 2.5 predicted decay times only lists other passive poles between 5 and 11 GHz. Its planned pencil needs 116.7 GB at 0.5 mm and 118.8 GB at 0.25 mm, above the script's 100 GiB identification limit, so `R2.5_fullband.json` keeps the plan with status `planned`, `summary.json` records `full_band_status`, and `other_passive_poles` is empty, as in the original run. There is no missing small prepared input
in these direct stages; the native arrays are regenerated. Historical summaries requiring an unavailable record
remain outside this direct sequence.

## Run from a clean clone

Use the [solver setup](../../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### VIII-C, no-port control

Inspect coefficients on three meshes, then acquire and identify the two supported no-port records at 0.5 and 0.25 mm.

```sh
python tools/run_study.py --list 32
python tools/run_study.py 32
```

This stage uses rfx fdcbad7 on GPU, rfx b56d5a on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `noport_run.py`.

The numerical outputs include `runs/no-port-0.5/coeff.json`, `runs/no-port-analysis-0.25/summary.json`, `runs/no-port-analysis-0.5/summary.json`, `runs/no-port-coefficients/dx0.125/coeff.json`, `runs/no-port-coefficients/dx0.25/coeff.json`, `runs/no-port-coefficients/dx0.5/coeff.json`.
