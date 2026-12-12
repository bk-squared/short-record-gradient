# Two-dimensional cavity in Meep

Fig. 4, Table I and Table III use a 24 x 23 mm cavity at dielectric Q 300, 1000 and 3000, with a central
material-weight design block. Use [Meep 1.34.0](../../environments/meep.yml), NumPy 1.26.4, SciPy 1.11.4,
Autograd and Matplotlib. Native samples and field DFTs are float64; no JAX solver is used.
The original completion calculations used 8 CPU cores and 32 GiB RAM. Processor model and measured total wall time:
not recorded in the available job files.

The intended sequence, from the repository root, is:

```sh
python sim/meep_2d/xm_meep.py --out runs/meep-stage1
python sim/meep_2d/xm_round4.py --prior runs/meep-stage1 --out runs/meep-stage4
python sim/meep_2d/lm_round5.py --prior runs/meep-stage4 --stage1 runs/meep-stage1 --out runs/meep-stage5
python sim/meep_2d/meep_round6.py --mode new --round4 runs/meep-stage4 --round5 runs/meep-stage5 --adjoints runs/meep-adjoints --stage1 runs/meep-stage1 --out runs/meep-new
python sim/meep_2d/meep_round6.py --mode old --round4 runs/meep-stage4 --round5 runs/meep-stage5 --adjoints runs/meep-adjoints --stage1 runs/meep-stage1 --out runs/meep-old
```

This sequence is **incomplete from a fresh clone**: before the second command, `tutorial.json` and `tutorial.log`
from a Meep tutorial comparison must be present in `runs/meep-stage1`. The first command writes `xm_reference.json`
but does not write those tutorial files. The old completion route also reads reference adjoint metadata whose
generator is not included. Do not create a synthetic successful tutorial receipt. For a complete independent Meep
comparison use [the frequency-domain adjoint calculation](../meep_fd_adjoint/README.md).

The first step calibrates resolution and reference poles and writes `xm_reference.json` and monitor traces.
The second acquires signed reference monitor traces for Q 300 and 1000. The third computes the old difference curves
and acquires the Q 3000 reference. The fourth selects a smaller step for Q 3000 and writes `law.csv`,
`completion.csv`, `selection.json`, `reference.json` and native DFT metadata. The fifth completes the Q 300 and 1000 traces.
Compare the curves with `data/meep_law_round5.csv`, `data/meep_law_round6_q3000.csv` and
`data/table3/meep_completion_round6{,_new}.csv`. Use 0.02 absolute error-to-estimate ratio for the law and
compare the one-percent completion crossings at the sampled times. No scheduler variables are read by these direct commands.

| Argument | Expected file or folder and meaning | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--out` | New directory of reference traces, DFTs and reduced data | Current step | Meep 1.34.0 | `runs/meep-new` |
| `--prior` of `xm_round4.py` | `xm_reference.json`, `tutorial.json`, `tutorial.log` | `xm_meep.py` for reference; missing tutorial comparison for the other two | Same Meep and NumPy | `runs/meep-stage1` |
| `--prior` of `lm_round5.py` | Q 300/1000 `q*_reference_modes.npz` | `xm_round4.py` | Same Meep | `runs/meep-stage4` |
| `--stage1` | Successful tutorial metadata | Missing tutorial comparison | Same Meep | `runs/meep-stage1` |
| `--round4` | Signed Q 300/1000 reference traces | `xm_round4.py` | Same Meep | `runs/meep-stage4` |
| `--round5` | `references.json` and Q 3000 reference traces | `lm_round5.py` | Same Meep | `runs/meep-stage5` |
| `--adjoints` | `references.json` containing the old adjoint source end times | Generator not distributed | Meep 1.34.0 | `runs/meep-adjoints` |
| `--mode` | Reprocess Q 300/1000 (`old`) or acquire smaller-step Q 3000 (`new`) | User setting | Current companion scripts | `new` |
| `--runs` of `collect_round6.py` | Original run packaging including exit codes, timings and results | Original wrappers, not the direct commands | Same solver | `runs` |
| `--collect-round6-record-1` | Relative name of the old completion run under `--runs` | Original wrapper | Same solver | `meep-old` |
| `--collect-round6-record-2` | Relative name of the new completion run under `--runs` | Original wrapper | Same solver | `meep-new` |

The collector expects additional original packaging and is unnecessary for reading the direct CSV outputs.
`xm_meep.py` sets resolution 2 cells/mm, material endpoints 2.2 and 3.0, a 13 x 12 MaterialGrid at weight 0.5,
source (-6,-4) mm, monitor (5,3) mm and a GaussianSource with fwidth=0.3 f.
`xm_round4.py` uses h=3e-4. `meep_round6.py` tests h=3e-5,1e-5,3e-6 and h/3, limiting
pole displacement to 0.02 half-width and comparing the derivatives before the sweep.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `H` | `0.0003` | [`lm_round5.py:14`](lm_round5.py#L14) |
| `ec.NYQUIST_GUARD` | `0.9` | [`round6_common.py:18`](round6_common.py#L18) |
| `C0` | `299792458.0` | [`round6_common.py:19`](round6_common.py#L19) |
| `UNIT` | `0.001` | [`round6_common.py:19`](round6_common.py#L19) |
| `COMPLETION_RUNGS` | `(0.1, 0.2, 0.3, 0.5, 0.75, 1)` | [`round6_common.py:20`](round6_common.py#L20) |
| `C0` | `299792458.0` | [`xm_meep.py:33`](xm_meep.py#L33) |
| `UNIT` | `0.001` | [`xm_meep.py:33`](xm_meep.py#L33) |
| `EPS` | `2.2` | [`xm_meep.py:33`](xm_meep.py#L33) |
| `H_VALUES` | `(0.01, 0.003, 0.001, 0.0003, 0.0001)` | [`xm_meep.py:38`](xm_meep.py#L38) |
| `H` | `0.0003` | [`xm_round4.py:17`](xm_round4.py#L17) |
| `RUNGS` | `(1, 2, 3, 4, 5, 6, 8)` | [`xm_round4.py:17`](xm_round4.py#L17) |
