# Cavity and patch in openEMS

This folder produces the openEMS finite-difference curves of Fig. 4 and Table I and an additional
comparison of response extrapolation. The cavity mode has Q about 582. The patch uses the Simple Patch Antenna tutorial geometry.

Use openEMS 0.37.0, CSXCAD 0.7.0 and their Python bindings, NumPy, SciPy and Matplotlib;
see [the environment specification](../../environments/openems.md). The tutorial source checkout must be at `2000574e`.
The separate rfx checkout supplies a tutorial comparison helper; no rfx simulation is run here.
The original allocation had 8 CPU cores and 32 GiB RAM, with an estimated 4 GiB peak RAM and 4 GiB output.
The processor model and measured total wall time were not recorded. The original command had a two-hour limit per calculation.

From the repository root, first reproduce the tutorial, then run the cavity:

```sh
export RFX_OPENEMS_COMMIT=2000574e8785667a4ad107ad32a304a5034d872a
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
python sim/openems/o2_openems.py --kind comparator --out runs/openems-tutorial --openems-checkout software/openEMS --rfx-checkout software/rfx-cavity
python sim/openems/o2_openems.py --kind 1000 --out runs/openems-cavity --gate runs/openems-tutorial --openems-checkout software/openEMS --rfx-checkout software/rfx-cavity
```

The environment revision is the actual openEMS source revision used to build the solver. The value shown is valid
when built from that checkout; it is not a request to relabel another build. The checkout and helper are described in
the environment specification. No scheduler variables are required.

The first step runs a 200-step geometry check, then the tutorial with its own stopping criterion, then the same geometry
for 13 072 time steps with the end criterion off. It writes `comparator.json`, `comparator_spectrum.csv`, `pilot_pole.json`,
solver logs and port traces. The minimum must lie within 1 % of 2.43 GHz. The pole in `pilot_pole.json`, which sets the
patch step h, is identified from the 13 072-step run.
The second step writes nominal and perturbed port traces, `reference.json`, `step_plan.json`, `step_gate.json` and `law.csv`.
It uses h=0.01/Q, checks h/2 and the actual pole shift, and forms the common-physical-time central differences.
The five cavity simulations each run 202 503 time steps (9.50 decay times) and the five patch simulations 41 647, with the
end criterion off. openEMS tests its end criterion at wall-clock intervals, so a simulation that ends by the criterion
has a different length in each run; with the number of time steps fixed, a rerun gives the same traces.
The five relevant cavity points are at one through five decay times, where the error exceeds ten times the stored floor.

For the patch sensitivity, after the first step run:

```sh
python sim/openems/o2_openems.py --kind patch --out runs/openems-patch --gate runs/openems-tutorial --openems-checkout software/openEMS --rfx-checkout software/rfx-cavity
```

| Argument | Meaning | File or folder expected | Written by | Required revision | Example relative path or value |
|---|---|---|---|---|---|
| `--kind` | Tutorial comparison, dielectric-Q cavity, or patch | `comparator`, `1000`, `300`, or `patch` | User setting | openEMS 0.37.0 | `1000` |
| `--out` | New simulation and reduction directory | Output folder | Current step | Current companion scripts | `runs/openems-cavity` |
| `--gate` | Successful tutorial comparison and pilot pole | Folder containing `comparator.json` and `pilot_pole.json` | First command | Same tutorial and bindings as second step | `runs/openems-tutorial` |
| `--openems-checkout` | External tutorial source tree | Folder containing `python/Tutorials/Simple_Patch_Antenna.py` | External checkout | `2000574e` | `software/openEMS` |
| `--rfx-checkout` | Source tree containing the tutorial comparison helper | Folder containing `tests/crossval/_openems_tutorial_gate.py` | External checkout | `fdcbad7` | `software/rfx-cavity` |

Compare the `cavity_q1000` or `patch` rows of `law.csv` with `data/openems_law.csv`, matching `T_over_tau`.
With the openEMS build of `environments/openems.md`, two reruns gave the stored rows digit for digit (floor 0.00287215 on
the cavity, 0.000156640 on the patch). With another build or processor, use the reported precision for Q and h and expect
the error-to-estimate ratios within 0.02 in absolute ratio.
The patch point at one decay time is excluded from Fig. 4 because its source is still active.

`xo_openems.py` is an earlier acquisition with `--out`, `--threads` (CPU threads, default 8), the same two source-checkout
arguments, and the same solver packages. It writes `references.json` and per-case port records. It does not replace the
step-selected `o2_openems.py` route above. `o2_collect.py` expects the original collection layout and does not drive a fresh solver.
`make_openems_reference.py` is an imported tutorial builder, not a separate simulation step.

| Parameter | Value | Set in |
|---|---|---|
| Cavity dimensions and uniform dielectric | 24 x 23 x 10 mm; epsilon_r 2.2 | `xo_openems.py`, `build` |
| Cavity mesh and port impedance | 0.5 mm; 50 ohm | `xo_openems.py`, `build` |
| Dielectric loss reference frequency | 9.5 GHz | `xo_openems.py`, `build` |
| Central-difference step | 0.01 divided by identified loaded Q, then h/2 | `o2_openems.py`, `main` |
| Maximum accepted step displacement | 0.02 modal half-width | `o2_openems.py`, `main` |
| Patch reference | At least 16 identified decay times; original tutorial grid and source | `o2_openems.py`, `main` |

## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `C0` | `299792458.0` | [`make_openems_reference.py:100`](make_openems_reference.py#L100) |
| `A_F0_HZ` | `2000000000.0` | [`make_openems_reference.py:115`](make_openems_reference.py#L115) |
| `A_FC_HZ` | `1000000000.0` | [`make_openems_reference.py:117`](make_openems_reference.py#L117) |
| `A_REAL_NRTS` | `30000` | [`make_openems_reference.py:119`](make_openems_reference.py#L119) |
| `A_REAL_END_CRITERIA` | `0.0001` | [`make_openems_reference.py:121`](make_openems_reference.py#L121) |
| `A_N_FREQS` | `401` | [`make_openems_reference.py:123`](make_openems_reference.py#L123) |
| `A_UNIT_M` | `0.001` | [`make_openems_reference.py:125`](make_openems_reference.py#L125) |
| `A_PATCH_RESONANT_LENGTH_M` | `0.032` | [`make_openems_reference.py:127`](make_openems_reference.py#L127) |
| `A_PATCH_WIDTH_M` | `0.04` | [`make_openems_reference.py:129`](make_openems_reference.py#L129) |
| `A_SUB_EPS_R` | `3.38` | [`make_openems_reference.py:131`](make_openems_reference.py#L131) |
| `A_SUB_H_M` | `0.001524` | [`make_openems_reference.py:133`](make_openems_reference.py#L133) |
| `A_FARFIELD_THETA` | `(-180.0, 180.0, 2.0)` | [`make_openems_reference.py:135`](make_openems_reference.py#L135) |
| `A_FARFIELD_PHI` | `(0.0, 90.0)` | [`make_openems_reference.py:137`](make_openems_reference.py#L137) |
| `A_FARFIELD_CENTER` | `(0, 0, 0.001)` | [`make_openems_reference.py:139`](make_openems_reference.py#L139) |
| `STAGE_A_WINDOW_REL` | `0.01` | [`make_openems_reference.py:187`](make_openems_reference.py#L187) |
| `STAGE_A_MAX_DEPTH_DB` | `-10.0` | [`make_openems_reference.py:189`](make_openems_reference.py#L189) |
| `MINUS10_DB` | `-10.0` | [`make_openems_reference.py:229`](make_openems_reference.py#L229) |
| `PLAN_SPEED_MC_PER_S` | `200.0` | [`make_openems_reference.py:525`](make_openems_reference.py#L525) |
| `ec.NYQUIST_GUARD` | `0.9` | [`o2_openems.py:29`](o2_openems.py#L29) |
| `C0` | `299792458.0` | [`xo_openems.py:21`](xo_openems.py#L21) |
| `EPS0` | `8.8541878128e-12` | [`xo_openems.py:21`](xo_openems.py#L21) |
| `EPS` | `2.2` | [`xo_openems.py:21`](xo_openems.py#L21) |

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### Fig. 4, openEMS

The tutorial spectrum must pass before either cavity or patch acquisition. Preserve the native port clocks and both signed step pairs.

```sh
python tools/run_study.py --list 5
python tools/run_study.py 5
```

This stage uses openEMS 0.37.0 and CSXCAD 0.7.0 on CPU, NumPy, SciPy and the plotting environment on CPU. Allow 32 GiB of host memory as a planning estimate. Actual peaks vary with record length. The first command displays the expanded sequence without starting a solver.

Order of operations follows `o2_openems.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `openems_law.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 5 --out data` installs these files for the readers.

## Extrapolation of the cavity's port signals

Study 35 measures how closely late-time extrapolation recovers S11 of this cavity from the port voltage and current
alone. `port_extrapolation.py` reads the nominal record of study 5, identifies the poles on the second half of each
shortened record, adds the late part and compares S11 with that of the full record at the 251 frequencies from 5.5 to 10.5 GHz.
It uses 161 simulation times from 0.2 to 1 decay time. The error does not fall steadily with time: it is 0.003 dB at 0.2
decay times and 0.049 dB at 0.26.

```sh
python tools/run_study.py --list 35
python tools/run_study.py 35
```

This stage uses the identification checkout of `environments/rfx.md` on CPU. With the outputs of study 5 present, add `--only`.
`data/extrapolation/openems_port.csv` gives the largest error in magnitude and phase for each time.
