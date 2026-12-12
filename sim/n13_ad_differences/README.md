# AD against finite differences and coefficient arithmetic

Section IV-D compares the complex truncation errors of forward AD and Richardson-extrapolated differences: the maximum difference is below 1.8e-7 from one to six decay times on double-precision fields.

Use rfx `fdcbad7`, JAX/jaxlib 0.10.2, NumPy 2.4.6 and SciPy. `JAX_ENABLE_X64=true` is required for the double-precision comparison; float32 coefficient diagnostics are separate. See [the rfx environment](../../environments/rfx.md).

The original sequence reads the cavity coefficients, acquires nominal and perturbed responses at representable material values, forms two Richardson estimates and compares both with AD.
`n13a_run.py` performs complete named routes; `n13a_runner.py` exposes individual acquisition and difference stages.
`n13a_coeffs.py`, `n13a_ca_readout.py` and `n13a_twin.py` record coefficient arithmetic.
`n13a_analysis.py` reduces those prepared results; the separate `n13a_analyse.py` handles an earlier raw-record layout.
The original coefficient/nominal input manifests and raw responses are not all distributed, so a complete clean-clone solver command is unavailable.
The reduced complex numbers are distributed and independently checked:

```sh
python tables/text_values.py
```

Run from the repository root. This writes standard output only.

## Restored analysis manifest

`analysis_inputs.json` is the original analysis manifest with repository-relative paths.
It names the nominal tangent, probe record, selected representable steps, twin comparison and signed differences
under `runs/ad-differences/runner-records`, plus the 0.5 mm wire-depth record under `runs/depths`.
The A32 and coefficient comparisons are produced by the modes of `n13a_runner.py`; no success receipt is supplied.
Once those native runs exist:

```sh
export ACC_SOURCE_SHA=$(git rev-parse HEAD)
export RFX_SOURCE_SHA=fdcbad700baeea99edefbf48a7af62006ca5c38e
export JOB_ID=local
export JAX_ENABLE_X64=true
export PYTHONPATH="$PWD/software/rfx-cavity"
export REPRO_RFX_CHECKOUT=software/rfx-cavity
python sim/n13_ad_differences/n13a_analysis.py --inputs sim/n13_ad_differences/analysis_inputs.json --out runs/ad-differences/analysis --n13a-coeffs-revision-1 "$ACC_SOURCE_SHA" --s11-analyse-input-1 "$PWD/runs"
```

`--n13a-coeffs-revision-1` must match `ACC_SOURCE_SHA`, the revision of the included scene
and coefficient routines; it is not the solver revision. Those routines are included in this clone.
The imported spectrum helper also consumes `--s11-analyse-input-1`; use the absolute acquisition
root written by the cavity commands. This reduction imports its DFT functions without opening that root.

The original manifest explicitly records that arm B stopped at coefficient bit equality; it must not be turned into
a successful numerical comparison. The original raw nominal/coefficient trees remain excluded.


## Required inputs

| Argument | Expected file or folder | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--out` | New acquisition, coefficient or analysis directory | Current stage | Current scripts | `runs/ad-differences` |
| `--inputs`, `--records` | Prepared nominal/perturbed outputs and original manifests | Original acquisition/preparation | Same coefficient construction | `runs/ad-inputs` |
| `--n8-record`, `--n13a-run-input-2` | Q 5025 cavity reference and metadata | `native_stops/n8_run.py` at 0.5 mm wire depth | rfx `fdcbad7` | `runs/depth-0.5` |
| `--n8-build` | Realized cavity build and material-array metadata | Same depth acquisition | Same source | `runs/depth-0.5/build.json` |
| `--ident` | Reference identification JSON | Reference pole analysis | Same acquisition | `runs/ad-identification.json` |
| `--nominal` | Nominal double-precision record | Nominal route in `n13a_runner.py` | Same scene | `runs/ad-nominal` |
| `--probe` | Material-array and port reconstruction check | Probe route in `n13a_runner.py` | Same scene | `runs/ad-probe` |
| `--choice` | Selected representable-step pair and coefficient readout | Step-selection stage | Same coefficient arithmetic | `runs/ad-step-choice.json` |
| `--stored` | Stored response and derivative for comparison | Earlier nominal acquisition | Same parameters | `runs/ad-stored` |
| `--n13a-coeffs-revision-1`, `--n13a-run-revision-1` | Included companion scene revision, matching ACC_SOURCE_SHA | Clean public checkout | Current companion revision | Output of `git rev-parse HEAD` |
| `--n13-k1-diag-input-1`, `--n13-k1-sweep-input-1` | New coefficient-diagnostic output root | Current command | Current scripts | `runs/coefficient-diagnostic` |

## Comparison and limitations

Compare `epsilon_g_AD`, `epsilon_g_FD` and the complex derivative columns in `data/n13_ad_differences/results/n13a_analysis_A.csv`; `data/n13_ad_differences/sweep.csv` records coefficient differences. The text check recomputes max abs(epsilon_g_AD-epsilon_g_FD), not a comparison of the value with itself.

Local metadata variables are JOB_ID=local, RFX_SOURCE_SHA=fdcbad7 and ACC_SOURCE_SHA equal to the clean companion revision; actual source arguments must match. N13_CPU controls CPU thread allocation. Complete standalone argument sequences for the auxiliary runner modes remain incomplete.

One retained difference specification uses 8 CPU cores, 8 GiB RAM, 10 GiB scratch and a two-hour limit. Processor model and total measured time were not recorded.

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `DT` | `9.532874347654823e-13` | [`n13_k1_cause.py:21`](n13_k1_cause.py#L21) |
| `EPS_0` | `8.8541878128e-12` | [`n13_k1_cause.py:22`](n13_k1_cause.py#L22) |
| `H` | `2e-06` | [`n13a_analyse.py:18`](n13a_analyse.py#L18) |
| `MULTIPLES` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)` | [`n13a_analyse.py:19`](n13a_analyse.py#L19) |
| `CUTS` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 16.0)` | [`n13a_analysis.py:22`](n13a_analysis.py#L22) |
| `EPS_0` | `8.8541878128e-12` | [`n13a_coeffs.py:23`](n13a_coeffs.py#L23) |
| `FREQUENCY` | `6084571923.519347` | [`n13a_coeffs.py:26`](n13a_coeffs.py#L26) |
| `ALPHA` | `3803806.910433805` | [`n13a_coeffs.py:27`](n13a_coeffs.py#L27) |
| `QD` | `8402.165` | [`n13a_coeffs.py:28`](n13a_coeffs.py#L28) |
| `END_S` | `4.20631236e-06` | [`n13a_runner.py:24`](n13a_runner.py#L24) |
| `CUTS` | `(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 16.0)` | [`n13a_runner.py:25`](n13a_runner.py#L25) |
