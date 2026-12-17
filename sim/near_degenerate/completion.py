"""Complete port spectra with frozen poles or re-identification along a direction."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit

from dataclasses import asdict
import json
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import cavity_scene
import records as rc
from rfx.ringdown import RingdownSpec, identify, complete_spectra
from rfx.ringdown import _jax as product
from rfx.measurement.ringdown_resolution import completion_poles

PIN = cavity_scene.PIN
ETA = 1e-6
BAR = 0.01


def identify_record(y, dt, settings):
    n = len(y)
    return identify(
        y,
        dt,
        int(round(settings["window_start"] * n)),
        n,
        **{k: settings[k] for k in ("freq_max", "guard", "sv_rel", "unit_tol")},
    )


def stamped_s(channels, dt, freqs, z0):

    phase = jnp.exp(-2j * jnp.pi * jnp.asarray(freqs)[:, None] * dt * jnp.array([1.0, 0.5]))
    c = channels * phase
    return (c[:, 0] - z0 * c[:, 1]) / (c[:, 0] + z0 * c[:, 1])


def frozen(y, dy, dt, freqs, z0, settings):
    model = identify_record(y, dt, settings)
    poles, keep = completion_poles(model, len(y), settings["unit_tol"])
    if len(poles) > 128:
        raise ValueError("product traced pole budget exceeded")
    s0 = jnp.asarray(poles, dtype=jnp.complex128)
    mask = jnp.asarray(np.where(keep, 1, 2), dtype=jnp.float64)
    arg = jnp.asarray(poles[None, :] * dt - 2j * np.pi * freqs[:, None] * dt)
    n0 = int(round(settings["window_start"] * len(y)))

    def completed(a):
        c = product.completion(a, dt, freqs, n0, s0, mask, arg)
        return stamped_s(c, dt, freqs, z0)

    def objective(a):
        s = completed(a)
        return jnp.mean(jnp.abs(s) ** 2), s

    (j, s), (df, _) = jax.jvp(objective, (jnp.asarray(y),), (jnp.asarray(dy),))
    if s.dtype != jnp.complex128:
        raise ValueError("completion is not complex128")
    return np.asarray(s), float(df), len(poles)


def response(y, dt, freqs, z0, settings):
    model = identify_record(y, dt, settings)
    c = complete_spectra(y, dt, freqs, model, len(y), unit_tol=settings["unit_tol"])
    c *= np.exp(-2j * np.pi * freqs[:, None] * dt * np.array([1.0, 0.5]))
    s = rc.poles.completion_s11(c, z0)
    return float(np.mean(abs(s) ** 2)), len(model.s)


def perturbed(y, dy, stored_plus, stored_minus, h, dt, freqs, z0, settings):
    plus, minus, step = y + ETA * dy, y - ETA * dy, ETA
    jp, kp = response(plus, dt, freqs, z0, settings)
    jm, km = response(minus, dt, freqs, z0, settings)
    return (jp - jm) / (2 * step), [kp, km]


def settings_for(pred, metas):

    design = cavity_scene.build(pred["params"])
    spec = RingdownSpec()
    settings = dict(asdict(spec), freq_max=max(design.sim._freq_max, float(np.max(design.freqs))))
    expected = dict(asdict(RingdownSpec()), freq_max=max(pred["params"]["band_hz"]) * 1.1)
    checks = {
        "settings_equal_program_A": settings == expected,
        "source_pin": all(m["rfx_commit"] == PIN for m in metas),
        "channels": ["port0.V_port", "port0.I"],
        "record_channels": ["V", "I"],
        "stamps": [metas[0]["voltage_stamp_steps"], metas[0]["current_stamp_steps"]],
        "h": abs(metas[1]["s"]),
        "field_float64": all(set(m["field_dtypes"].values()) == {"float64"} for m in metas),
        "series_float64": all(m["series_dtypes"] == {"V": "float64", "I": "float64"} for m in metas),
        "spec": asdict(spec),
        "effective": settings,
    }
    print(json.dumps(checks, indent=2), flush=True)
    assert checks["settings_equal_program_A"] and checks["source_pin"]
    assert checks["field_float64"] and checks["series_float64"]
    assert checks["stamps"] == [1.0, 0.5] and checks["h"] == 1e-4
    assert [m["s"] for m in metas] == [0.0, 1e-4, -1e-4, 2e-4, -2e-4]
    assert len(design.sim._ports) == 1 if hasattr(design.sim, "_ports") else True
    assert spec.identification_probes == ()

    return settings, checks
