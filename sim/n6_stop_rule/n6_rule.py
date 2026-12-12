'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n6-rule-revision-1'])

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Callable

import numpy as np
import rfx.ringdown as rd
from rfx.errors import RfxRefusal
from rfx.ringdown._pencil import IdentificationMemoryRefused
from rfx.measurement.ringdown_tail import plain_dft, completion_tail


RFX_COMMIT = _public_input('n6-rule-revision-1')
RFX_RINGDOWN_SHA256 = "3d95a786666585b72cc550766dd94c1e7013dd34f19791ee1f7ef00d7a55c934"
FLOOR = 6.64
STEP4_IDENTIFICATIONS = 4
BASEBAND_MAX = 0.4e9
BASEBAND_OFFSET = 0.2e9


@dataclass(frozen=True)
class Channels:
    'Numerical simulation or post-processing.'

    indices: tuple[int, ...]
    observable: Callable | None = None
    freq_max: float = BASEBAND_MAX
    mixer_hz: float = 0.0
    normalize_witness: bool = False


@dataclass(frozen=True)
class Check:
    """One identification, in seconds and inverse seconds, including failures."""

    phase: int
    n_record: int
    record_s: float
    window: tuple[float, float]
    witness_window: tuple[float, float] | None
    alpha_id: float | None
    witness_name: str
    witness_value: float
    witness_pass: bool
    candidate_poles: tuple
    consecutive: int
    note: str
    witness_raw: float = math.nan
    observable_peak: float | None = None


@dataclass(frozen=True)
class Replay:
    """All checks and the stop, or its explicit failure condition.

    alpha_id is defined only at a successful stop; the individual checks
    retain defined estimates on failed replays for the part-(b) fallback.
    """

    checks: tuple[Check, ...]
    T_stop: float | str
    alpha_id: float | None
    condition: str


def _check_rfx():
    """Refuse a different schedule/witness source rather than silently using it."""
    if hashlib.sha256(Path(rd.__file__).read_bytes()).hexdigest() != RFX_RINGDOWN_SHA256:
        raise RuntimeError(f"N-6 requires rfx at {RFX_COMMIT}")


def mixer_for_read_frequencies(read_frequencies):
    """Return the band centre of the design-loop study, refusing a span greater than 0.2 GHz."""
    frequencies = np.asarray(read_frequencies, dtype=float)
    if (frequencies.ndim != 1 or not frequencies.size
            or not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0)):
        raise ValueError("read frequencies must be a nonempty positive frequency vector")
    low, high = float(min(frequencies)), float(max(frequencies))
    if high - low > BASEBAND_OFFSET:
        raise RfxRefusal("read frequencies span more than 0.2 GHz")
    return (low + high) / 2 - BASEBAND_OFFSET


def _evaluate(series, dt, frequencies, n, source_end, channels, spec):
    """Identify the mixed prefix; report candidate poles at original frequencies.

    rfx's plain DFT of y[k] exp(-2j pi c k dt) at f-c equals the original
    DFT at f on that same clock. The mixed completion omits the mirror pole
    at -f in both witness windows alike, and cannot flag its missing tail.
    """
    series = series[:n] * np.exp(-2j * np.pi * channels.mixer_hz * np.arange(n) * dt)[:, None]
    shifted = np.asarray(frequencies) - channels.mixer_hz
    start = int(round(spec.window_start * n))
    early = int(round(spec.window_start * n / 2))
    candidates, alpha, note = (), None, ""
    name, value, witness_window = "WE", math.nan, (early * dt, n * dt)
    raw, peak = math.nan, None
    try:
        model = rd.identify(series[:n], dt, start, n, freq_max=channels.freq_max)
        candidates = tuple(p._replace(f_hz=p.f_hz + channels.mixer_hz,
                                      q=math.pi * abs(p.f_hz + channels.mixer_hz) / p.decay_per_s)
                           for p in model.poles()
                           if math.isfinite(p.decay_per_s) and p.decay_per_s > 0
                           and any(abs(p.f_hz + channels.mixer_hz - f) <= 5 * p.decay_per_s / (2 * math.pi)
                                   for f in frequencies))
        alpha = min((p.decay_per_s for p in candidates), default=None)
    except RfxRefusal:
        raise
    except (ValueError, np.linalg.LinAlgError) as exc:
        return alpha, candidates, name, value, witness_window, f"identification failed: {exc}", raw, peak
    if channels.normalize_witness:
        completed = plain_dft(series, dt, shifted) + completion_tail(model, n - 1, shifted)
        observable = completed if channels.observable is None else channels.observable(completed)
        peak = float(np.max(np.abs(observable)))
        if not math.isfinite(peak) or peak <= 0:
            raise RfxRefusal("main completion observable peak must be positive and finite")
    try:
        if early * dt < source_end:
            raise ValueError("source is on in WE's window")
        value = float(rd.early_start_witness(
            series, dt, shifted, n, spec.window_start,
            freq_max=channels.freq_max, observable=channels.observable).value)
    except IdentificationMemoryRefused as exc:
        note = f"WE cannot be formed: {_memory_note(exc)}"
        name = "W2"
    except RfxRefusal:
        raise
    except (ValueError, np.linalg.LinAlgError) as exc:
        note = f"WE cannot be formed: {exc}"
        name = "W2"
    if name == "W2":
        witness_window = (start * dt, int(round(spec.split * n)) * dt)
        try:
            value = float(rd.two_window_witness(
                series, dt, shifted, n, start,
                freq_max=channels.freq_max, observable=channels.observable).value)
        except IdentificationMemoryRefused as w2_exc:
            note += f"; W2 cannot be formed: {_memory_note(w2_exc)}"
        except RfxRefusal:
            raise
        except (ValueError, np.linalg.LinAlgError) as w2_exc:
            note += f"; W2 cannot be formed: {w2_exc}"
    if alpha is None:
        note = "; ".join(filter(None, (note, "no candidate pole")))
    raw = value
    if peak is not None:
        value /= peak
    return alpha, candidates, name, value, witness_window, note, raw, peak


def _memory_note(exc):
    """Keep the exact allocation bytes and stage in a refusal's record."""
    return f"stage {exc.stage}, needed_bytes={exc.needed_bytes}, bound_bytes={exc.bound_bytes}; {exc}"


def replay(record, dt, source_end, read_frequencies, channels, max_steps, *, memory_bound_bytes):
    """Apply the required byte bound for this replay, restoring it on all exits."""
    if (isinstance(memory_bound_bytes, (bool, np.bool_))
            or not isinstance(memory_bound_bytes, (int, float, np.integer, np.floating))
            or not math.isfinite(memory_bound_bytes) or memory_bound_bytes <= 0):
        raise ValueError("memory_bound_bytes must be positive and finite")
    original = rd.IDENTIFY_MEMORY_BOUND_BYTES
    rd.IDENTIFY_MEMORY_BOUND_BYTES = memory_bound_bytes
    try:
        return _replay(record, dt, source_end, read_frequencies, channels, max_steps)
    finally:
        rd.IDENTIFY_MEMORY_BOUND_BYTES = original


def _replay(record, dt, source_end, read_frequencies, channels, max_steps):
    """Apply steps 1-4 to a stored prefix; return every check and its decision.

    channels is a Channels object or a sequence of column indices. The
    available record is capped by max_steps. Geometric checks use rfx's chunk
    boundaries; step 4 uses the requested length rounded to one sample.
    """
    _check_rfx()
    data = np.asarray(record)
    dt, source_end = float(dt), float(source_end)
    frequencies = np.asarray(read_frequencies, dtype=float)
    if data.ndim != 2 or not np.all(np.isfinite(data)):
        raise ValueError("record must be a finite sample-by-channel array")
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(source_end) or source_end < 0:
        raise ValueError("dt must be positive and source_end nonnegative, in seconds")
    if frequencies.ndim != 1 or not frequencies.size or not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0):
        raise ValueError("read_frequencies must be a nonempty positive frequency vector")
    if isinstance(max_steps, bool) or int(max_steps) != max_steps or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    channels = channels if isinstance(channels, Channels) else Channels(tuple(channels))
    if not channels.indices or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                                   or i < 0 or i >= data.shape[1] for i in channels.indices):
        raise ValueError("channels must select existing columns")
    ref, mixer = float(channels.freq_max), float(channels.mixer_hz)
    shifted = frequencies - mixer
    if (ref != BASEBAND_MAX or not math.isfinite(mixer) or np.any(shifted <= 0)
            or np.any(shifted > ref) or ref >= 0.5 / dt or np.any(frequencies >= 0.5 / dt)):
        raise ValueError("0.4 GHz freq_max must cover the shifted read bins below Nyquist")
    series = data[:, channels.indices]
    limit = min(len(series), int(max_steps))
    spec = rd.RingdownSpec()
    first = rd._first_check_record(math.ceil(source_end / dt), spec.window_start, rd.STOP_CHUNK)
    schedule = rd._StopSchedule(first)
    checks = []

    def evaluate(n, phase):
        'Numerical simulation or post-processing.'
        try:
            alpha, poles, name, value, window, note, raw, peak = _evaluate(
                series, dt, frequencies, n, source_end, channels, spec)
        except IdentificationMemoryRefused as exc:
            return failure(f"main window [{round(spec.window_start * n)}, {n}): {_memory_note(exc)}")
        passed = alpha is not None and math.isfinite(value) and value <= spec.witness_tol
        native = schedule.record(n, n * dt, dict(
            sources_off=True, we=value, we_ok=passed,
            tau_own_s=math.nan if alpha is None else 1 / alpha), 0.0)
        check = Check(phase, n, n * dt, (round(spec.window_start * n) * dt, n * dt),
                      window, alpha, name, value, passed, poles, native.consecutive, note, raw, peak)
        checks.append(check)
        return check

    def failure(condition):
        """Return an explicit non-stop while preserving every identification."""
        return Replay(tuple(checks), "not stopped", None, condition)

    while True:
        n = math.ceil(schedule.next / rd.STOP_CHUNK) * rd.STOP_CHUNK
        if n > limit:
            return failure("record end before two consecutive passes")
        check = evaluate(n, 3)
        if isinstance(check, Replay):
            return check
        if check.consecutive >= rd.STOP_CONSECUTIVE:
            target = FLOOR / check.alpha_id
            if target <= check.record_s:
                return Replay(tuple(checks), check.record_s, check.alpha_id, "stopped at step 3")
            break
    for attempt in range(STEP4_IDENTIFICATIONS):
        n = math.ceil(target / dt)
        if n > limit:
            return failure("step 3 requests T_stop beyond record end" if attempt == 0
                           else "step 4 requests T_stop beyond record end")
        check = evaluate(n, 4)
        if isinstance(check, Replay):
            return check
        if check.witness_pass and check.alpha_id * check.record_s >= FLOOR:
            return Replay(tuple(checks), check.record_s, check.alpha_id, "stopped at step 4")
        target = (FLOOR / check.alpha_id if check.witness_pass
                  else rd.STOP_GROWTH * check.record_s)
    return failure("step 4 did not pass after three repeats (four identifications)")


def next_length(previous_alpha_id, factor=1.05, *, recent_alpha_ids=(), start_alpha=None):
    """Return the simulation time of the next design in seconds, with earlier estimates as fallback.

    None and NaN mean undefined. With no defined history, the start design
    uses 6.64/start_alpha without the factor.
    """
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be positive and finite")
    for alpha in (previous_alpha_id, *reversed(tuple(recent_alpha_ids))):
        if alpha is None or math.isnan(float(alpha)):
            continue
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("defined alpha_id must be positive and finite")
        return factor * FLOOR / alpha
    if start_alpha is None or not math.isfinite(start_alpha) or start_alpha <= 0:
        raise ValueError("a positive finite start_alpha is required without defined history")
    return FLOOR / start_alpha
