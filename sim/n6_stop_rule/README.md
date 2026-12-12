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
mkdir -p runs/n1-native-stops
cp -a runs/native-case1 runs/n1-native-stops/case1
export JOB_ID=local
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python sim/n6_stop_rule/n6_replay.py --record n1-case1 --work-root runs --cache-root runs/stop-cache --out runs/stop-replay --memory-gib 88 --n6-rule-revision-1 b56d5abaa7 --s11-analyse-input-1 "$PWD/runs"
```

The root must use the record layout read by `n6_replay.load_record`, not an arbitrary folder containing an NPZ.
The original input tree also contains reduced identification and comparison metadata. A full preparation of that tree
for all eight cases is not supplied, so this is a conditional analysis command, not a complete fresh-clone chain.
It writes an identification cache and `n6_replay.csv` with every attempted prefix, candidate pole, window check,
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

The earlier square-filter driver reads the original square-filter qualification and checkpoint layout;
that prepared layout is not fully generated here. It also reads `RFX_SOURCE_SHA=4c7bbf2...`,
`N5_GPU=1`, `JAX_PLATFORMS=cuda` and `JAX_ENABLE_X64=false`. These belong to the driver;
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
The required relocated arguments name the default output root and the two legacy scene-output roots; they are not calibration files.
This source snapshot restores the implementation, but its committed numerical R/L/F outputs were not found.
The 0.44 time-step fraction and path-accuracy claims therefore remain solver-only checks.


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
