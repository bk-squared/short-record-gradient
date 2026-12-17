# Simulation time from an identified pole

Section V-C tests the simulation time set from the identified pole on eight stored responses and inside an optimizer.
The eight replayed stops leave approximately 0.98–1.01 % sensitivity error.
The distributed replay results are under `data/n6_stop_rule/parta_outputs/`; the earlier square-filter
optimization and endpoints are under `data/n6_stop_rule/partb_outputs/`.
Those square-filter endpoints are not the newer single-pole, changing-loss optimization described in Section V-C.

Use a CPU identification environment with public rfx `b56d5abaa7`, JAX/jaxlib 0.10.2, NumPy 2.4.6 and SciPy,
with `JAX_ENABLE_X64=true`. The [environment specification](../../environments/rfx.md) gives the
`rfx.ringdown` checksum enforced by `n6_rule.py`. The optimizer driver separately needs rfx `4c7bbf2`,
JAX 0.10.2, float32 and a CUDA GPU. The original cavity replay allocation was 10 CPU cores, 88 GiB RAM,
10 GiB scratch and a 24-hour limit; measured wall time and processor model were not recorded.
Other replay cases had their own memory bounds. A limit is not a measured runtime.

After the case-1 acquisition and CPU reduction in
[native_stops](../native_stops/README.md), `runs/native-case1` contains `reference.npz`,
`meta.json` and `identification.json`. The first two are written by `n1_case1_rfx.py`;
`n1_analyse.py` writes the identification metadata read by the replay. In the CPU
identification environment, the single-case replay command is:

```sh
export PYTHONPATH="$PWD/software/rfx-identification"

export JOB_ID=local
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python sim/n6_stop_rule/n6_replay.py --record n1-case1 --work-root runs --cache-root runs/stop-cache --out runs/stop-replay --memory-gib 88 --n6-rule-revision-1 b56d5abaa7 --s11-analyse-input-1 "$PWD/runs"
```

The runner reads cases 1–3 directly and five port-depth folders. The replay CSV records each candidate and accepted prefix.



accepted time and sensitivity error. Compare its selected `epsilon_g` and `T_stop` with the matching distributed CSV.
`tables/text_values.py` independently reads the selected errors from all eight distributed files.

| Argument | File or folder expected, and meaning | Earlier writer | Required revision | Example relative path or value |
|---|---|---|---|---|
| `--work-root` | Root containing named native record folders and their metadata | Acquisition plus original record preparation | Structure-specific acquisition | `runs` |
| `--record` | One of the eight names in `n6_replay.RECORDS` | User setting | Current scripts | `n1-case1` |
| `--cache-root` | New directory for cached prefix identifications | Current replay | `b56d5abaa7` | `runs/stop-cache` |
| `--out` | New replay or optimizer result directory | Current command | Current scripts | `runs/stop-replay` |
| `--memory-gib` | Actual maximum host memory available for identification | Resource setting | Not applicable | `88` |
| `--n6-rule-revision-1` | Public identification-source revision; checksum also checked | External checkout | `b56d5abaa7` | `b56d5abaa7` |
| `PYTHONPATH` | Installed pole-identification package for replay | External checkout | CPU `b56d5abaa7` | `software/rfx-identification` |
| `--worker-python` | Python executable in the separate CPU identification environment | Environment installation | JAX 0.10.2 and rfx `b56d5abaa7` | `software/identify-env/bin/python` |
| `--worker-pythonpath` | Search path containing the identification checkout and these helpers | Environment setup | Same identification source | `software/rfx-identification:sim/n6_stop_rule:sim` |
| `--n6-partb-input-1` | Output root for the earlier square-filter optimizer | Current driver | Current scripts | `runs/stop-optimizer` |
| `--request`, `--response` | Worker input JSON and output JSON | Parent driver, then worker | Same driver/worker pair | `runs/stop-optimizer/request.json`, `runs/stop-optimizer/response.json` |
| `--deadline` | Absolute wall-clock deadline in Unix seconds | Parent launcher | Not applicable | Omit for no explicit deadline |
| `--mode` | Driver setup, initial evaluation, run or smoke | User setting | Same driver | `run` |

The square driver creates the plumbing and evaluation-zero checkpoints before the continuation. The runner sets the design revision and CUDA device.


the worker uses CPU float64. `RUN_TIMEOUT` and `N6_JOB_STARTED` are optional timeout metadata.
Do not mix the two rfx installations in one interpreter.

`n6_rule.py` sets the target 6.64, four consecutive identification checks in its final stage,
a 0.4 GHz mixed-frequency band and a 0.2 GHz offset. The optimizer includes a 1.05 duration margin
based on the preceding pole estimate and rechecks the accepted response. A successful pole fit alone is insufficient.
Compare accepted duration, error, total steps and end poles using the same reference definition; the original
square-filter data cannot verify the newer single-pole path's 0.44 step fraction.

## Single-pole path with changing loss

The original single-pole implementation is now supplied as `a5_run.py`, `a5_worker.py` and the `a5b_*` modules.
Use `--scene round23`; the default `round28` selects the earlier square-filter study.
It differentiates sixteen insert permittivities and the loss parameter, using the supplied initial design
`sim/single_pole/inputs/frozen.json`. The rule selects simulation time from the identified pole.

In the acquisition GPU environment, set `RFX_SOURCE_SHA` to public rfx `4c7bbf2`; use a separate CPU interpreter
with public identification `b56d5abaa7`. Every invocation takes:

```text
python sim/n6_stop_rule/a5_run.py --scene round23 --mode MODE --root runs/rule-single
  --a5-run-input-1 runs/rule-single --a5b-run-input-1 runs/rule-square --a5b-run-input-2 runs/rule-single
  --rfx-checkout software/rfx-design --worker-python CPU_PYTHON
  --worker-pythonpath software/rfx-identification:sim/n6_stop_rule --memory-gib MEMORY_GIB
```

`CPU_PYTHON` is the separate CPU environment's Python executable; `MEMORY_GIB` describes actual allocated memory.
Run `smoke` (32 GiB), `plumb` (32 GiB), `step0` (96 GiB), then `R0` (96 GiB).
The continuation modes `R`, `L`, `F` require the memory computed from `step0/step0.json`, not an arbitrary smaller limit.
Run `a5_read.py --scene round23 --root runs/rule-single --out runs/rule-single/read` afterward.
Use `data/rule/R.csv`, `L.csv` and `F.csv` for the changing-loss paths. The earlier comparison is `square.csv`.




## Numeric settings in the supplied inputs

These definitions identify the input locations; a solver output such as loaded Q is measured separately.
An original command can override a default. The commands above state the settings for the documented calculation.

| Definition | Value | File and line |
|---|---|---|
| `BASEBAND_MAX` | `400000000.0` | [`n6_measure.py:22`](n6_measure.py#L22) |
| `BASEBAND_OFFSET` | `200000000.0` | [`n6_measure.py:23`](n6_measure.py#L23) |
| `FLOOR` | `6.64` | [`n6_partb.py:27`](n6_partb.py#L27) |
| `PLUMB_STEPS` | `781511` | [`n6_partb.py:30`](n6_partb.py#L30) |
| `CHECKPOINT_SECONDS` | `900` | [`n6_replay.py:211`](n6_replay.py#L211) |
| `FLOOR` | `6.64` | [`n6_rule.py:25`](n6_rule.py#L25) |
| `STEP4_IDENTIFICATIONS` | `4` | [`n6_rule.py:26`](n6_rule.py#L26) |
| `BASEBAND_MAX` | `400000000.0` | [`n6_rule.py:27`](n6_rule.py#L27) |
| `BASEBAND_OFFSET` | `200000000.0` | [`n6_rule.py:28`](n6_rule.py#L28) |

The imported `s11_analyse` DFT helper consumes `--s11-analyse-input-1` before the entry point's
arguments. `"$PWD/runs"` is the absolute acquisition root: cavity and patch acquisitions write below it.
These commands import only its transform functions and do not open this root; the native input paths
remain those of the command's configuration or record loader.

## Run from a clean clone

Use the [solver setup](../../REPRODUCE.md) and run from the companion root. Each entry below includes its prerequisites. To run several entries, pass all their IDs to one invocation so they share the acquisitions.

### V-C, eight records

Run the same prefix identification and stop decision on cases 1–3 and all five depth records. Each replay has a separate result folder.

```sh
python tools/run_study.py --list 25
python tools/run_study.py 25
```

This stage uses rfx b56d5a on CPU, NumPy, SciPy and the plotting environment on CPU. Allow 88 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (native1, native2, native3, depths). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n6_replay.py` → `reduce_study.py`.

The projected files under `runs/reduced/data/` are `n6_stop_rule/parta_outputs/n1-case1/n6_replay.csv`, `n6_stop_rule/parta_outputs/n1-case2/n6_replay.csv`, `n6_stop_rule/parta_outputs/n1-case3/n6_replay.csv`, `n6_stop_rule/parta_outputs/n8-d0p5/n6_replay.csv`, `n6_stop_rule/parta_outputs/n8-d1p0/n6_replay.csv`, `n6_stop_rule/parta_outputs/n8-d1p5/n6_replay.csv`, `n6_stop_rule/parta_outputs/n8-d2p0/n6_replay.csv`, `n6_stop_rule/parta_outputs/n8-d2p5/n6_replay.csv`. After a successful run in a disposable clone, `python tools/reduce_study.py 25 --out data` installs these files for the readers.

### V-C and reply 2.3

The square optimizer creates its own plumbing and iteration-zero checkpoints. For the changing-loss path, run the smoke and plumbing checks with 32 GiB, then the first two evaluations with 96 GiB. For continuations a zero memory argument requests the measured step-zero window bound. Compare the R, L and F evaluations and square path with data/rule.

```sh
python tools/run_study.py --list 26
python tools/run_study.py 26
```

This stage uses rfx 4c7bbf2 on GPU, NumPy, SciPy and the plotting environment on CPU. Plan for a CUDA GPU with 48 GiB of device memory. Allow 96 GiB of host memory as a planning estimate. Actual peaks vary with record length. Prerequisites run first in their own environments (11). The first command displays the expanded sequence without starting a solver.

Order of operations follows `n6_partb.py` → `a5_run.py` → `a5_read.py`.

The numerical outputs include `runs/rule-single/R/checkpoint.json`, `runs/rule-single/plumb/comparison.json`, `runs/rule-single/smoke/smoke.json`, `runs/rule-single/step0/step0.json`, `runs/stop-optimizer/arm/checkpoint.json`, `runs/stop-optimizer/plumb/comparison.json`.

### Square-filter endpoint differences in reply 2.3

Study 26 uses the last ten designs (evaluations 71 through 80) of the stopping rule and study 11's
fixed-duration arm B. For each, `square_endpoints.py` casts the mean design to float32 and runs the
same 16τ forward evaluation as `n5_eval.py`. The two `evaluation.json` files under
`runs/stop-optimizer/ends/{rule,fixed}/` give the pole coordinates. In
`runs/stop-optimizer/ends/differences.json`, `rule_minus_fixed` gives signed differences and
`absolute` gives the reported magnitudes in `split_frozen_alpha` and `centre_halfwidths`.
