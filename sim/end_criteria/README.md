# Cavity energy, port signal and DFT stopping rules

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Table II and Fig. 5

The notch capture retains the G8 geometry and adds read-only port saves. The cavity reference includes voltage, current, tangents, energy and the time step. Resolve the fine grid about the selected pole. The precision settings come from the solver environment and saved array types.

```sh
python tools/run_study.py --list 15
python tools/run_study.py 15
```

This stage uses rfx 7ae9716 on GPU, rfx fdcbad7 on CPU, rfx fdcbad7 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (1, 7). The first command displays the expanded sequence without starting a solver.

Order of operations follows `s11_capture.py` → `s12_port_signal_stop.py` → `s13_fine.py` → `energy_stop.py` → `s11_gradient_curve.py` → `dft_stop.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `stop_summary.csv`, `stop_spectra_cavity_fine.csv`, `energy_stop_cavity_energy.csv`, `energy_stop_cavity_stops.csv`, `energy_stop_cavity_s11_gradient.csv`, `dft_stop_cavity.json`. After a successful run in a disposable clone, `python tools/reduce_study.py 15 --out data` installs these files for the readers.

A rerun on the lab cluster (H200 and CPU, December 2026) reproduced the stops and the sensitivity curve within 1e-7 relative, and the energy curve within 6e-8 on every sample both list. `energy_stop.py` lists every 100th energy sample and the samples next to each crossing. The distributed `energy_stop_cavity_energy.csv` also lists the 130 samples of the first nanosecond, during the excitation pulse, and a rerun does not. No table or figure reads those samples: `data/energy_stop_cavity_extra.csv`, recomputed from a rerun, agrees within 1e-10, and `tools/regenerate.py --check` compares it by value within 1e-6.
