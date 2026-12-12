"""N-6 evaluation mechanics with A5b's fixed candidate set in the CPU worker.

The witness still uses the complete identified model as N-6 does; selection
of the slowest pole uses original frequencies and the frozen target window.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import math

import numpy as np
import n6_rule as inherited
from n6_rule import rd, RfxRefusal, IdentificationMemoryRefused, plain_dft, completion_tail, _memory_note
from a5b_common import candidate


def _evaluate(series, dt, frequencies, n, source_end, channels, spec, window):
    'Simulation input or numerical reduction.'
    series = series[:n] * np.exp(-2j * np.pi * channels.mixer_hz * np.arange(n) * dt)[:, None]
    shifted = np.asarray(frequencies) - channels.mixer_hz
    start = int(round(spec.window_start * n))
    early = int(round(spec.window_start * n / 2))
    candidates, alpha, note = (), None, ""
    name, value, witness_window = "WE", math.nan, (early * dt, n * dt)
    raw, peak = math.nan, None
    try:
        model = rd.identify(series[:n], dt, start, n, freq_max=channels.freq_max)
        shifted_poles = (p._replace(f_hz=p.f_hz + channels.mixer_hz,
                                     q=math.pi * abs(p.f_hz + channels.mixer_hz) / p.decay_per_s)
                         for p in model.poles() if p.decay_per_s > 0)
        candidates = tuple(p for p in shifted_poles if candidate(p, frequencies, window))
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

