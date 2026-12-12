# Cavity energy, port signal and DFT stopping rules

Fig. 5 and Table II read several stopping rules on the Q 5025 cavity. In particular the -50 dB energy threshold
leaves a 22.1 % sensitivity error despite only 0.08 dB reflection-magnitude error.
Use rfx `fdcbad7`, JAX 0.10.2, NumPy 2.4.6 and SciPy with float32 fields on a CUDA GPU.
The port-signal rule follows Meep 1.34.0. See [the environments](../../environments/README.md).
Hardware model and total wall time of this acquisition: not recorded in the available job files.

From the repository root:

```sh
export PYTHONPATH="$PWD/software/rfx-cavity"
export REPRO_RFX_CHECKOUT=software/rfx-cavity
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python sim/end_criteria/energy_stop.py --out runs/energy-stop --s11-analyse-input-1 "$PWD/runs"
```

This command records the cavity and its tangent and the staggered-field energy, checks that recording energy does
not alter the native observables, identifies the mode on the reference, verifies at least 16 decay times, and
locates the energy thresholds. It writes `reference.npz`, `acquisition.json`, reference-check JSON and energy/error
CSVs. No scheduler variables are read. Compare the time, S11 error and sensitivity error at -30 and -40 dB with
`data/energy_stop_cavity_stops.csv`. The additional -50/-60 dB rows are derived by
`tools/regenerate.py` from the distributed energy and sensitivity curves. Compare the percentage errors at their
printed precision and require the error-to-estimate agreement within 0.1 percentage point as in the manuscript.

The port-signal and spectrum analysis first needs the complete cavity acquisition from
[cavity_rfx](../cavity_rfx/README.md), plus the original patch/notch acquisition if those cases are selected.
`s11_analyse.py` reads this data and reconstructs port V/I and the sensitivity curve.
`s12_port_signal_stop.py` applies the field-decay rule. `s13_fine.py` and `s11_gradient_curve.py`
refine spectra and the time curve. The latter scripts retain original collection-layout assumptions, so a complete
fresh-input sequence for the exact `stop_summary.csv` and fine spectra is not established in this folder.

| Argument | Expected artifact and meaning | Earlier writer | Required revision | Example relative path |
|---|---|---|---|---|
| `--out` | New directory of acquisition or reduction results | Current command | Current scripts | `runs/energy-stop` |
| `--rfx-checkout` | Public rfx source and geometry helpers | External checkout | `fdcbad7` for cavity; `7ae9716` for patch/notch | `software/rfx-cavity` |
| `--s11-analyse-input-1` | Acquisition root | `cavity_rfx/h_run.py` and patch/notch acquisition | Matching structure revisions | `runs` |
| `--s11-analyse-record-1` | Cavity folder containing `plan.json` and `reference.npz` | `cavity_rfx/h_run.py` | `fdcbad7` | `cavity/board_2` |
| `--s11-analyse-record-2` | Patch folder containing `reference_broad.npz` and `reference_broad.json` | `patch_notch_rfx/g8_run.py --kind g2` | `7ae9716` | `patch` |
| `--structure` | Cavity C, patch P, or notch N | User setting | Matching structure | `C` |
| `--capture` | Optional saved notch port-channel acquisition | `s11_capture.py`, using the original notch run configuration | `7ae9716` | `runs/notch-capture` |
| `--s12-port-signal-stop-record-1` | Cavity `plan.json` relative to the acquisition root | `h_run.py` | `fdcbad7` | `cavity/board_2/plan.json` |
| `--npz` of `dft_stop.py` | Raw cavity signals, tangents and frequency grid | Fine cavity spectrum acquisition | Same rfx source | `runs/cavity-spectrum.npz` |
| `--summary` of `dft_stop.py` | The companion JSON containing source timing and decay-rate metadata for that NPZ | Same spectrum acquisition | Same source | `runs/cavity-spectrum.json` |

The last two exact artifacts do not follow directly from `energy_stop.py`; their complete preparation is missing.
The already reduced result is `data/dft_stop_cavity.json`.
The Yee energy uses E at integer time and the cross product of H at the two neighboring half times.
`energy_stop.py` sets the 16.5-decay-time reference and samples energy at at least twenty points per TM110 period.
The port rule uses ten periods and squared amplitude 1e-4; the DFT norm-change rule uses 1e-11.

## Restored fine-spectrum inputs

The patch/notch frozen frequency selections are supplied under `round8_results/g2/` and `g3/`.
The earlier stopping-method calibration is in `round12_results/method_C.json`, at the location read by `s13_fine.py`.
The sensitivity/spectrum reductions still require their regenerated native arrays; no solver result is fabricated
by these small inputs. The historical precision-policy file was not found as a distributable committed configuration.

The imported `s11_analyse` DFT helper consumes `--s11-analyse-input-1` before the entry point's
arguments. `"$PWD/runs"` is the absolute acquisition root: cavity and patch acquisitions write below it.
These commands import only its transform functions and do not open this root; the native input paths
remain those of the command's configuration or record loader.

The commands select installed rfx `fdcbad7` through `PYTHONPATH` pointing to
`software/rfx-cavity`. `REPRO_RFX_CHECKOUT` supplies that source tree to geometry helpers
imported after argument parsing; these entry points do not accept `--rfx-checkout`.
