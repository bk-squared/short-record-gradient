"""Acquire five float64 port records and check the time and frequency conventions."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit

from contextlib import contextmanager
import json
import hashlib
from pathlib import Path
import sys
import time
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
import cavity_scene as scene
import poles

SHIFTS = (0.0, 1e-4, -1e-4, 2e-4, -2e-4)


def stem(s):
    return "origin_" + format(s, "+.8f")


@contextmanager
def observe_fields(inventory):
    """Read dtype metadata at result assembly, without changing product code."""
    from rfx.measurement.graded_result import assemble_graded_result

    previous = sys.getprofile()

    def observe(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call" and frame.f_code is assemble_graded_result.__code__:
            state = frame.f_locals["final"]["fdtd"]
            inventory.update(
                {k: str(getattr(state, k).dtype) for k in ("ex", "ey", "ez", "hx", "hy", "hz")}
            )

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(previous)


def require_float64(field_dtypes, series_dtypes):
    if (
        set(field_dtypes) != {"ex", "ey", "ez", "hx", "hy", "hz"}
        or set(field_dtypes.values()) != {"float64"}
        or series_dtypes != {"V": "float64", "I": "float64"}
    ):
        raise ValueError("smoke (a): field state and port series must be float64")


def inloop_check(host, reference):
    """Worst-bin relative convention gate, without a denominator floor."""
    import numpy as np

    host, reference = np.asarray(host), np.asarray(reference)
    if host.shape != reference.shape or host.shape != (21,):
        raise ValueError("expected 21 in-loop S11 bins")
    delta = np.abs(host - reference)
    relative = np.divide(delta, np.abs(reference), out=np.full(21, np.inf), where=np.abs(reference) > 0)
    relative[(reference == 0) & (delta == 0)] = 0
    error = float(relative.max())
    passed = bool(np.isfinite(error) and error <= 1e-9)
    return dict(max_relative_error=error if np.isfinite(error) else None, passed=passed)


def timed_forward(forward, eps, field_dtypes):
    """Compile once, then time only the synchronized compiled execution."""
    import jax

    start = time.perf_counter()
    with observe_fields(field_dtypes):
        compiled = jax.jit(forward).lower(eps).compile()
    compile_s = time.perf_counter() - start
    start = time.perf_counter()
    result = compiled(eps)
    jax.block_until_ready(result)
    return result, compile_s, time.perf_counter() - start


def cumulative_s11(v, i, dt, freqs, z0, steps):
    """One cumulative pass per bin, O(n * bins), bounded working memory."""
    times = np.arange(len(v), dtype=np.float64)
    result = np.empty((len(steps), len(freqs)), dtype=np.complex128)
    for k, freq in enumerate(freqs):
        omega_dt = 2 * np.pi * float(freq) * dt
        vh = np.cumsum(v * np.exp(-1j * (times + 1.0) * omega_dt))[steps - 1]
        ih = np.cumsum(i * np.exp(-1j * (times + 0.5) * omega_dt))[steps - 1]
        result[:, k] = (vh - z0 * ih) / (vh + z0 * ih)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite S11")
    return result


def write(path, data):
    Path(path).write_text(json.dumps(poles.safe(data), indent=2, allow_nan=False) + "\n")


def record(design, n, out):
    """CPU port records; compile once for the five shifts."""
    if any(d.platform != "cpu" for d in jax.devices()):
        raise RuntimeError("CPU only")
    out.mkdir(parents=True, exist_ok=False)
    baseline = design.epsilon(design.theta0)

    def forward(eps):
        r = design.sim.forward(
            eps_override=eps,
            n_steps=n,
            port_s11_freqs=design.freqs,
            checkpoint=False,
            emit_time_series=True,
        )
        rec = r.sparam_time_records[0]
        return rec["V_port"], rec["I"], rec["V"], r.s_params[0, 0], r.dt

    inventory = {}
    previous = sys.getprofile()

    def observe(frame, event, value):
        if previous is not None:
            previous(frame, event, value)
        if event == "return" and frame.f_code.co_name == "update_e" and hasattr(value, "ex"):
            inventory.update(
                {k: str(getattr(value, k).dtype) for k in ("ex", "ey", "ez", "hx", "hy", "hz")}
            )

    sys.setprofile(observe)
    try:
        first, compile_s, execution_s = timed_forward(forward, baseline, inventory)
    finally:
        sys.setprofile(previous)
    compiled = jax.jit(forward).lower(baseline).compile()
    records, metadata = [], []
    for shift in SHIFTS:
        eps = design.epsilon(design.theta0 + np.float64(shift))
        delta = np.asarray(eps - baseline).copy()
        leaves = delta[design.indices].copy()
        delta[design.indices] = 0
        if np.max(abs(delta)) != 0 or np.max(abs(leaves - shift)) > 1e-12:
            raise ValueError("shift changed non-block cells")
        start = time.perf_counter()
        r = first if shift == 0 else compiled(eps)
        jax.block_until_ready(r)
        elapsed = execution_s if shift == 0 else time.perf_counter() - start
        v, i, vm, s11, dt = map(np.asarray, r)
        require_float64(inventory, dict(V=str(v.dtype), I=str(i.dtype)))
        if not np.isfinite(v).all() or not np.isfinite(i).all():
            raise ValueError("nonfinite record")
        rec = dict(
            V=v,
            I=i,
            V_mid=vm,
            inloop_s11=s11,
            dt=dt,
            s=np.float64(shift),
            realized_shift=leaves,
            freqs=np.asarray(design.freqs),
        )
        np.savez(out / (stem(shift) + ".npz"), **rec)
        host = cumulative_s11(v, i, float(dt), rec["freqs"], 50.0, np.array([n]))[0]
        meta = dict(
            n=n,
            s=shift,
            dt=float(dt),
            impedance=50.0,
            voltage_stamp_steps=1.0,
            current_stamp_steps=0.5,
            field_dtypes=inventory,
            series_dtypes=dict(V=str(v.dtype), I=str(i.dtype)),
            compile_s=compile_s if shift == 0 else 0.0,
            execution_s=elapsed,
            steps_per_second=n / elapsed,
            rfx_commit=scene.PIN,
            jax_version=jax.__version__,
            platform="cpu",
            outside_shift_max_abs=float(np.max(abs(delta))),
            leaf_count=len(leaves),
            realized_shift=float(leaves.mean()),
            inloop_check=inloop_check(host, s11),
            design=design.selection,
        )
        write(out / (stem(shift) + ".json"), meta)
        records.append(rec)
        metadata.append(meta)
        print(
            f"record {out.name} {shift:+g}: {elapsed:.3f}s, compile {meta['compile_s']:.3f}s", flush=True
        )
    return records, metadata


def choose_long(freqs, dt, desired_s=200e-9, minimum_s=0.0):
    """Choose an actual sampled length outside every forbidden interval.

    For m>=10 adjacent +/-5% intervals overlap. Search all remaining gaps;
    if desired is impossible, explicitly return the last legal shorter gap.
    Float32-realized spacings are all checked, not just the nominal spacing.
    """
    spacings = np.unique(np.diff(freqs))
    candidates = []

    def legal(n):
        x = 2 * n * dt / 3 * spacings
        m = np.rint(x)
        return bool(np.all(abs(x - m) > 0.05 * m))

    wanted = int(np.ceil(desired_s / dt))
    minimum = int(np.ceil(minimum_s / dt))
    if legal(wanted) and wanted >= minimum:
        candidates.append(wanted)
    for df in spacings:
        for m in range(10):
            lo = 1.05 * m
            hi = 0.95 * (m + 1)
            if hi <= lo:
                continue
            for x in ((lo + hi) / 2, lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75):
                n = int(round(1.5 * x / (df * dt)))
                if n >= minimum and legal(n):
                    candidates.append(n)
    if not candidates:
        raise ValueError("no legal T_L above minimum")
    later = [n for n in candidates if n >= wanted]
    n = min(later) if later else max(candidates)
    return n, dict(
        requested_s=desired_s,
        realized_s=n * dt,
        shorter_than_requested=n < wanted,
        spacing_hz=spacings,
        tooth_coordinates=2 * n * dt / 3 * spacings,
        rule="outside +/-5% of every m/df; intervals overlap for m>=10",
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())
