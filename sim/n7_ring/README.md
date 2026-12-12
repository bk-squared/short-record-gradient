# Ring resonator field sensitivity

Section VIII-D tests a point-field sensitivity in a Meep ring example. It is not a through-port S-parameter
measurement. The narrowband mode quoted in the text has Q 1682 and agreement within 1.3 % over one to five decay times.
The distributed `data/n7_ring/curves.csv` includes all three tutorial modes, including Q 1682.
For that mode, Q = pi frequency T / alphaT and the largest error-to-estimate departure at one to five decay times
is 1.3334 %, which prints as 1.3 %. `tables/text_values.py` recomputes both from the measured columns.
The composite response in `data/n7_ring/composite/` is a separate geometry.

Use Meep 1.34.0 and NumPy 1.26.4 in [the Meep environment](../../environments/meep.yml).
Pole analysis also needs the separate CPU rfx identification environment; do not install JAX 0.10.2 in Meep's NumPy 1.26.4
environment. The original Meep installation used Python 3.11. Hardware model, RAM and total measured wall time:
not recorded in the available acquisition wrapper.

From the repository root, the broadband tutorial and nominal/perturbed records are acquired in this order:

```sh
export JOB_ID=local
export N7_SOURCE_COMMIT=$(git rev-parse HEAD)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python sim/n7_ring/n7_meep.py reproduce --root runs/ring --n7-meep-input-1 runs/ring --n7-meep-input-2 runs/ring/log-
python sim/n7_ring/n7_meep.py run --name nominal --p 0 --root runs/ring --n7-meep-input-1 runs/ring --n7-meep-input-2 runs/ring/log-
```

The first command compares three tutorial mode frequencies to within 5e-4 and Q to within 1 %, then writes
`reproduction.json` with a 16-decay-time reference duration. The second uses it and writes native `record.npz`,
`metadata.json` and a `nominal.json` pointer. `N7_SOURCE_COMMIT` is the public companion revision; `JOB_ID` only
names the local result. `--p` is ln-epsilon perturbation of the ring dielectric, not a source perturbation.
The documented original nominal study uses epsilon_r=11.56, inner/outer radii 1/2, a 16 x 16 cell,
PML thickness 2, resolution 10 and an Ez point monitor at (1.1,0), set in `n7_meep.py`.
The Gaussian source has center 0.15 and fwidth 0.1 in Meep units.

The original signed step is 1e-5, checked explicitly by `n7_analyse.py`. Complete the acquisition in the same Meep environment:

```sh
python sim/n7_ring/n7_meep.py run --name plus --p 1e-5 --root runs/ring --n7-meep-input-1 runs/ring --n7-meep-input-2 runs/ring/log-
python sim/n7_ring/n7_meep.py run --name minus --p=-1e-5 --root runs/ring --n7-meep-input-1 runs/ring --n7-meep-input-2 runs/ring/log-
```

Each acquisition writes the pointer JSON consumed by the analysis. Then, in the separate CPU identification environment:

```sh
export JOB_ID=local
export N7_SOURCE_COMMIT=$(git rev-parse HEAD)
export N7_RFX_COMMIT=b56d5abaa7
export PYTHONPATH="$PWD/software/rfx-identification"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
python sim/n7_ring/n7_analyse.py runs/ring
```

The comparison checks reference length and two-window pole stability before emitting curves.
If it refuses the reference length, preserve that output and follow the explicit second-pass policy rather than treating
an incomplete reference as valid. The raw arrays are excluded; the acquisition scripts regenerate them.

| Argument | Expected artifact and meaning | Earlier writer | Required revision | Example relative path or value |
|---|---|---|---|---|
| `mode` | Tutorial comparison (`reproduce`) or finite-duration acquisition (`run`) | User setting | Meep 1.34.0 | `run` |
| `--root`, `--n7-meep-input-1` | Output root holding `reproduction.json` | First command | Current companion scripts | `runs/ring` |
| `--n7-meep-input-2` | Prefix used to name the local log in metadata | Local launcher | Not applicable | `runs/ring/log-` |
| `--p` | Logarithmic perturbation of ring epsilon | User setting | Same geometry | `0` for nominal |
| `--name` | Record role used by later reduction | User setting | Same scripts | `nominal` |
| `--duration` | Optional physical cutoff in Meep time units | Reference metadata, or explicit duration study | Same source | Omit to use the reproduced reference duration |
| `root` of `n7_analyse.py` | Original nominal/perturbed pointer JSONs, records and reference checks | Full acquisition and comparison preparation | Same source | `runs/ring` |
| `--n7b-meep-input-1`, `--root` of `n7b_meep.py` | Composite bus/ring acquisition root | Current composite command | Same Meep | `runs/ring-composite` |
| `--n7b-meep-input-2` | Composite log prefix | Local launcher | Not applicable | `runs/ring-composite/log-` |
| `--records` of `n7b_c2_cause.py` | Three native field records | Composite acquisition | Same Meep | `runs/ring-composite/nominal/record.npz` and two perturbed files |
| `--baseline-json` | Baseline composite calibration JSON | `n7b_calibrate.py` | Same source | `runs/ring-composite/calibration.json` |
| `--out` | New composite analysis directory | Current command | Same source | `runs/ring-composite-analysis` |

`n7b_meep.py` adds bus waveguides and mode monitors; `--gap` is ring-to-bus spacing (default 0.2),
`--fcen` the pulse center (default 0.13), and `--bus-only` removes the ring for normalization.
`n7b_calibrate.py` then compares point-field and modal responses. This is a separate geometry from the tutorial.
The analysis scripts read `N7_RFX_COMMIT` and `N7_SOURCE_COMMIT` for provenance and `JOB_ID=local` for output naming.
Use the pinned public identification source in the CPU environment. A revision string records provenance; it does not select or install that source.
