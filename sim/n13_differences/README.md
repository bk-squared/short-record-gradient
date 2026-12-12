# Finite-difference step reliability

Sections III-C and IV use pole displacement, a smaller step and reference-length checks to distinguish truncation error from finite-difference error.

Use Meep 1.34.0/NumPy 1.26.4 for Meep acquisition; openEMS 0.37.0/CSXCAD 0.7.0 for native port responses; and the separate CPU rfx identification environment for reductions. See [the environment notes](../../environments/README.md).

`n13_runs.py` acquires additional Meep perturbations, using existing baseline references. `n13_rows.py` reads a JSON configuration of native records and reduces the step checks.
The original baseline metadata, smaller-step reference records and evidence configuration are not all distributed.
No complete solver-to-table command is possible from a fresh clone. The named input format can be read in `n13_rows.py`; a reduced manuscript claim must not be substituted for that native input.

## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--base`, `--n13-runs-input-1` | Q 300/1000 Meep baseline with reference pole and traces | `meep_2d/xm_round4.py` and `lm_round5.py` | Meep 1.34.0 | `runs/meep-stage5` |
| `--n13-runs-input-2` | Q 3000 Meep smaller-step reference | `meep_2d/meep_round6.py --mode new` | Same Meep | `runs/meep-new` |
| `--root`, `--n13-runs-input-3` | Ring nominal/perturbed records and reproduction metadata | `n7_ring/n7_meep.py` | Same Meep | `runs/ring` |
| `--driver`, `--n13-runs-input-4` | Ring acquisition Python entry point | Distributed source | Current scripts | `sim/n7_ring/n7_meep.py` |
| `--n13-runs-input-5`, `--n13-runs-input-6`, `--out` | New additional-perturbation or reduction directory | Current command | Same source | `runs/step-checks` |
| `--config` | JSON mapping each comparison to native samples and metadata | Original preparation, not distributed | Matching original input schema | `runs/step-checks-config.json` |
| `--n13-rows-record-root` | Root of regenerated reference metadata | Acquisition stages | Matching solvers | `runs` |

## Comparison and limitations

No clean complete small step-check result file was found in the committed source tree. The relevant text quantities remain kind (iii) in `tables/text_values.csv`; report common physical time and equal sample count separately.

The ring acquisition reads JOB_ID=local; Meep uses one BLAS thread per process. Use each baseline's recorded h, h/2 or h/3 and actual pole displacement. An arbitrary smaller h can amplify coefficient quantization and is not the documented comparison.

Processor model and measured total wall time: not recorded in the available original files.
