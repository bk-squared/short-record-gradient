'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from contextlib import contextmanager, redirect_stdout
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import marshal
import os
from pathlib import Path
import pickle
import sys
import time
import threading

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from native_stops import n1_analyse as n1
from s11_analyse import dft, wire
import n6_rule as rule


RECORDS = tuple((f"n1-case{k}", "n1", f"n1-native-stops/case{k}") for k in (1, 2, 3)) + tuple(
    (f"n8-d{d}", "n8", f"n8-port-coupling/d{d}") for d in ("0.5", "1.0", "1.5", "2.0", "2.5"))


@dataclass
class Stored:
    """A native record, its witness observable, and its exact-stop error reader."""

    path: Path
    data: dict
    meta: dict
    record: np.ndarray
    dt: float
    source_end: float
    frequency: float
    alpha: float
    alpha_source: dict
    channels: rule.Channels
    floor: float | None
    measure: object
    provenance: dict


def read_json(path):
    """Read an existing record without modifying it."""
    return json.loads(path.read_text())


def n1_error(data, meta, stop):
    """Evaluate n1_analyse.main.measure's gradient calculation at stop itself.

    The original measure is local to main; response and its native-time DFT
    are reused unchanged, including the case-3 positive sign and FD clocks.
    """
    if meta["case"] == 1:
        reference = n1.response(data, meta, tangent=True)
        value = n1.response(data, meta, stop, True)
    else:
        def gradient(T=None):
            """Use each perturbation's native sample times and frozen step."""
            pair = [n1.response(dict(t=data.get(tag + "_t", data["t"]), y=data[tag]), meta, T)
                    for tag in ("plus", "minus")]
            return (pair[0] - pair[1]) / (2 * meta["h"])
        reference, value = gradient(), gradient(stop)
    return float(abs(value - reference) / abs(reference))


def n8_error(data, meta, stop):
    """Evaluate n8_analyse.analyse.measure at the requested integer cut.

    The original measure closes over a DFT table. Build that table with this
    stop as an explicit cut, using its unchanged dft and wire functions.
    """
    dt, frequency = meta["dt_s"], meta["frequency_hz"]
    cut = int(round(stop / dt))
    if not np.isclose(cut * dt, stop, rtol=1e-12, atol=0):
        raise ValueError("N-8 stop must be an integer sample count")
    y, dy = data["y"][:, :2], data["dy0"][:, :2]
    with redirect_stdout(io.StringIO()):
        spectra = dft(y, dy, dt, np.array([frequency]), {cut, len(y)})
    values = {k: wire(*v, np.array([frequency]), dt)[1][0] for k, v in spectra.items()}
    return float(abs(values[cut] - values[len(y)]) / abs(values[len(y)]))


def load_n1(path):
    'Numerical simulation or post-processing.'
    path = Path(path)
    meta, ident = read_json(path / "meta.json"), read_json(path / "identification.json")
    if not meta["comparator"]["passed"]:
        raise ValueError("N-1 comparator did not pass")
    with np.load(path / "reference.npz", allow_pickle=False) as archive:
        keys = ("t", "y", "dy") if meta["case"] == 1 else ("t", "y", "plus", "minus", "plus_t", "minus_t")
        data = {k: archive[k] for k in keys if k in archive}
    t, y = data["t"], data["y"]
    dt = float(t[1] - t[0])
    if not np.allclose(np.diff(t), dt, rtol=1e-6, atol=dt * 1e-6):
        raise ValueError("N-1 identification requires a uniform sample clock")
    frequency = meta["frequency_hz"]
    phase = np.exp(1j * np.pi * frequency * meta["solver_dt_s"])

    def observable(spectra):
        'Numerical simulation or post-processing.'
        if meta["case"] == 3:
            return np.conj(spectra[:, 0]) * complex(*meta["trace_scale"])
        if meta["case"] == 1:
            return (spectra[:, 2] - 50 * spectra[:, 3] * phase) / (spectra[:, 0] + 50 * spectra[:, 1] * phase)
        return (spectra[:, 0] - 50 * spectra[:, 1]) / (spectra[:, 0] + 50 * spectra[:, 1])

    offset = float(t[0])
    return Stored(path, data, meta, y, dt, max(0., meta["source_end_s"] - offset), frequency,
                  ident["windows"][0]["alpha_per_s"],
                  dict(file=str(path / "identification.json"), key="windows[0].alpha_per_s"),
                  rule.Channels(tuple(range(y.shape[1])), observable, mixer_hz=frequency - 0.2e9,
                                normalize_witness=meta["case"] == 3), meta["floor"],
                  lambda stop: n1_error(data, meta, stop),
                  dict(loader="load_n1", error="n1_error -> n1_analyse.response", time_origin_s=offset,
                       source_end_file=str(path / "meta.json"), source_end_key="source_end_s",
                       source_end_native_s=meta["source_end_s"], frequency_key="meta.json:frequency_hz"))


def load_n8(path):
    'Numerical simulation or post-processing.'
    path = Path(path)
    meta, ident = read_json(path / "reference.json"), read_json(path / "identification.json")
    meta = dict(meta, frequency_hz=ident["frequency_hz"])
    pulse = read_json(path / "pulse.json")
    with np.load(path / "reference.npz", allow_pickle=False) as archive:
        data = {k: archive[k] for k in ("y", "dy0")}
    y, dt = data["y"], meta["dt_s"]
    if len(meta["method_channels"]) != y.shape[1]:
        raise ValueError("N-8 channel metadata differs from the stored array")

    def observable(spectra):
        'Numerical simulation or post-processing.'
        return wire(spectra[:, :2], np.zeros_like(spectra[:, :2]), np.array([meta["frequency_hz"]]), dt)[0]

    return Stored(path, data, meta, y, dt, pulse["source_end_s"], meta["frequency_hz"],
                  ident["alpha_per_s"][0], dict(file=str(path / "identification.json"), key="alpha_per_s[0]"),
                  rule.Channels(tuple(range(y.shape[1])), observable, mixer_hz=meta["frequency_hz"] - 0.2e9), None,
                  lambda stop: n8_error(data, meta, stop),
                  dict(loader="load_n8", error="n8_error -> s11_analyse.dft/wire", time_origin_s=0.,
                       channel_names=meta["method_channels"], source_end_file=str(path / "pulse.json"),
                       source_end_key="source_end_s", frequency_key="identification.json:frequency_hz"))


READING_LIMIT = ("The mixed route cannot flag a tail outside its kept band. N-1 reference alpha "
                 "uses the same baseband route; common route bias cancels in alpha_id/alpha. "
                 "epsilon_g depends on the route only through the selected record length.")


def error_at_count(stored, n):
    """Read the original analysis at precisely the rule's prefix of n samples."""
    if not 1 <= n <= len(stored.record):
        raise ValueError("error prefix outside record")
    if stored.provenance["loader"] == "load_n1":
        return n1_error(stored.data, stored.meta, float(stored.data["t"][n - 1]))
    return n8_error(stored.data, stored.meta, n * stored.dt)


def evaluate(stored, memory_bound_bytes, provenance):
    """Apply Clarification C and compute figure inputs on every checked prefix."""
    result = rule.replay(stored.record, stored.dt, stored.source_end, [stored.frequency],
                         stored.channels, len(stored.record), memory_bound_bytes=memory_bound_bytes)
    errors = {c.n_record: error_at_count(stored, c.n_record) for c in result.checks}
    checks = [dict(phase=c.phase, n_record=c.n_record, T_k=c.record_s, window=c.window,
                   witness_window=c.witness_window, witness=c.witness_name, witness_value=c.witness_value,
                   witness_raw=c.witness_raw, observable_peak=c.observable_peak,
                   witness_pass=c.witness_pass, alpha_id=c.alpha_id, candidate_count=len(c.candidate_poles),
                   candidates=[dict(f_hz=p.f_hz, decay_per_s=p.decay_per_s) for p in c.candidate_poles],
                   consecutive=c.consecutive, note=c.note, epsilon_g_at_check=errors[c.n_record],
                   alpha_id_times_t=None if c.alpha_id is None else c.alpha_id * c.record_s)
              for c in result.checks]
    return dict(T_stop=result.T_stop, condition=result.condition, alpha_id=result.alpha_id,
                alpha_reference=stored.alpha, alpha_reference_source=stored.alpha_source,
                alpha_id_over_alpha=None if result.alpha_id is None else result.alpha_id / stored.alpha,
                epsilon_g=None if result.alpha_id is None else errors[result.checks[-1].n_record],
                floor=stored.floor, checks=checks, provenance=dict(stored.provenance, **provenance),
                reading_limit=READING_LIMIT, memory_bound_bytes=memory_bound_bytes,
                dt_s=stored.dt, source_end_s=stored.source_end, frequency_hz=stored.frequency,
                channels=list(stored.channels.indices), freq_max=stored.channels.freq_max)


def atomic_pickle(path, value):
    """Atomically persist this job's own deterministic estimator cache."""
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        pickle.dump(value, stream)
    os.replace(temp, path)


def checkpoint_mark(variable, stamp):
    """Publish the persisted checkpoint time atomically."""
    if variable in os.environ:
        path = Path(os.environ[variable])
        temp = Path(str(path) + ".tmp")
        temp.write_text(str(stamp))
        os.replace(temp, path)


CHECKPOINT_SECONDS = 900


def argument_key(args):
    """Fingerprint every estimator argument, including callable code and closure."""
    series, dt, frequencies, n, source_end, channels, spec = args
    observable = channels.observable
    callable_key = None if observable is None else (
        hashlib.sha256(marshal.dumps(observable.__code__)).hexdigest(),
        tuple(cell.cell_contents for cell in (observable.__closure__ or ())))
    return (hashlib.sha256(memoryview(np.ascontiguousarray(series)).cast("B")).hexdigest(),
            series.shape, series.dtype.str, dt, tuple(frequencies), n, source_end,
            channels.indices, channels.freq_max, channels.mixer_hz, channels.normalize_witness,
            callable_key, asdict(spec) if spec is not None else None,
            rule.rd.IDENTIFY_MEMORY_BOUND_BYTES)


@contextmanager
def cached_checks(directory, identity):
    """Resume content-addressed checks; save restart state every fifteen minutes.

    An unfinished identification restarts. Completed identifications survive a
    resubmission with a different job name. The periodic state records only
    completed work, never a claim that an in-flight identification was saved.
    """
    directory.mkdir(parents=True, exist_ok=True)
    original = rule._evaluate
    stopped = threading.Event()
    lock = threading.Lock()
    completed = []
    failures = []

    def save_state():
        """Persist the completed-key list and its checkpoint timestamp atomically."""
        stamp = int(time.time())
        with lock:
            atomic_pickle(directory / "state.pickle", (identity, tuple(completed), stamp))
            checkpoint_mark("CHECKPOINT_MARK", stamp)

    def periodic():
        """Save restart state during long identifier calls and propagate I/O failures."""
        while not stopped.wait(CHECKPOINT_SECONDS):
            try:
                save_state()
            except Exception as exc:
                failures.append(exc)
                return

    def cached(*args):
        """Reuse an exact content key; recompute any absent or mismatched entry."""
        if failures:
            raise failures[0]
        key = pickle.dumps((identity, argument_key(args)), protocol=5)
        path = directory / (hashlib.sha256(key).hexdigest() + ".pickle")
        saved = None
        if path.exists():
            with path.open("rb") as stream:
                saved = pickle.load(stream)
        if saved is not None and saved[0] == key:
            _, value, stamp = saved
            checkpoint_mark("RESUME_MARK", stamp)
        else:
            value = original(*args)
            stamp = int(time.time())
            atomic_pickle(path, (key, value, stamp))
        with lock:
            completed.append(path.name)
        save_state()
        return value

    save_state()
    worker = threading.Thread(target=periodic, name="n6-checkpoint")
    worker.start()
    rule._evaluate = cached
    try:
        yield
        if failures:
            raise failures[0]
    finally:
        rule._evaluate = original
        stopped.set()
        worker.join()


def file_hash(path):
    """Hash an input in bounded memory for restart provenance."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def build_provenance(stored, name, memory_bound_bytes, job_name):
    """Hash records, metadata and every local source used by the replay."""
    files = sorted(p for p in stored.path.iterdir()
                   if p.name == "reference.npz" or p.suffix == ".json")
    sources = [HERE / "n6_rule.py", HERE / "n6_replay.py", Path(n1.__file__),
               Path(dft.__code__.co_filename), Path(n1.__file__).with_name("w_least_squares.py")]
    return dict(record=name, inputs={str(p): file_hash(p) for p in files},
                source={str(p): file_hash(p) for p in sources}, rfx_commit=rule.RFX_COMMIT,
                memory_bound_bytes=memory_bound_bytes,
                route=dict(c=stored.channels.mixer_hz, freq_max=stored.channels.freq_max),
                job_name=job_name)


def write_outputs(out, row):
    """Persist the summary and every figure sample with identical provenance."""
    n1.write(out / "n6_replay.json", dict(records=[row], rfx_commit=rule.RFX_COMMIT))
    fields = ["record", "T_stop", "condition", "alpha_id", "alpha_reference",
              "alpha_id_over_alpha", "epsilon_g", "floor", "phase", "n_record", "T_k",
              "window", "witness_window", "witness", "witness_value", "witness_raw", "observable_peak",
              "witness_pass", "check_alpha_id", "alpha_id_times_t", "epsilon_g_at_check",
              "candidate_count", "candidates", "consecutive", "note", "provenance", "reading_limit"]
    with (out / "n6_replay.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for check in row["checks"] or [{}]:
            item = dict(check)
            if "alpha_id" in item:
                item["check_alpha_id"] = item.pop("alpha_id")
            merged = dict(row, **item)
            for key in ("window", "witness_window", "candidates", "provenance"):
                if key in merged:
                    merged[key] = json.dumps(merged[key], sort_keys=True)
            writer.writerow(merged)


def main():
    """Run exactly one selected record using a job-independent per-record cache."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, default=Path("/work"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record", choices=[r[0] for r in RECORDS], required=True)
    parser.add_argument("--memory-gib", type=int, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    if args.memory_gib <= 8:
        parser.error("memory request must exceed 8 GiB")
    args.out.mkdir(parents=True, exist_ok=True)
    name, layout, relative = next(r for r in RECORDS if r[0] == args.record)
    stored = (load_n1 if layout == "n1" else load_n8)(args.work_root / relative)
    bound = (args.memory_gib - 8) * 2**30
    provenance = build_provenance(stored, name, bound, os.environ.get("JOB_ID", "local"))
    identity = {k: v for k, v in provenance.items() if k != "job_name"}
    with cached_checks(args.cache_root / name, identity):
        row = dict(record=name, **evaluate(stored, bound, provenance))
    write_outputs(args.out, row)
    print(f"N6_REPLAY_COMPLETE {name}", flush=True)


if __name__ == "__main__":
    main()
