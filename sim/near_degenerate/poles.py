"""Match poles across windows and compute tail contributions."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit
import numpy as np


def reflected_tail(r, z0, inc):
    return (r[..., 0] - z0 * r[..., 1]) / (2 * np.asarray(inc))


def missing_slow_poles(long_s, row_s):
    return [k for k, sk in enumerate(long_s) if nearest(sk, row_s) is None]


def completion_s11(channels, z0):
    return (channels[:, 0] - z0 * channels[:, 1]) / (channels[:, 0] + z0 * channels[:, 1])


def shares(r, dr, sref, dref, dj):
    ws = np.max(np.abs(r), axis=1) / np.max(np.abs(sref))
    wu = np.abs(2 * np.mean(np.real(np.conj(sref) * dr + np.conj(r) * dref), axis=1)) / abs(dj)
    return ws, wu


def clusters(s, T, active):
    """Undirected union of eligible pair edges, then connected components."""
    s = np.asarray(s)
    dist = np.abs(s[:, None] - s[None, :]) * (T / 2) / (2 * np.pi)
    edges = (dist < 1) & (np.asarray(active)[:, None] | np.asarray(active)[None, :])
    np.fill_diagonal(edges, False)
    components, unseen = [], set(range(len(s)))
    while unseen:
        todo = [min(unseen)]
        component = set()
        while todo:
            k = todo.pop()
            if k in component:
                continue
            component.add(k)
            todo.extend(j for j in np.flatnonzero(edges[k]) if j not in component)
        unseen -= component
        components.append(sorted(component))
    delta, ell = np.ones(len(s)), np.ones(len(s), dtype=int)
    for comp in components:
        for k in comp:
            ell[k] = len(comp)
            if len(comp) > 1:
                delta[k] = min(1.0, min(dist[k, j] for j in comp if j != k))
    return components, delta, ell


def same_pole(a, b):
    alpha = -complex(a).real
    return (
        abs(complex(a).imag - complex(b).imag) <= 0.1 * alpha
        and abs(complex(a).real - complex(b).real) <= 0.1 * alpha
    )


def nearest(a, poles):
    candidates = [k for k, b in enumerate(poles) if same_pole(a, b)]
    return min(candidates, key=lambda k: abs(a - poles[k])) if candidates else None


def persistent_poles(windows):
    """Track one-to-one nearest matches; retain long or consecutive appearances."""
    tracks = []
    for wi, poles in enumerate(windows):
        pairs = sorted(
            (abs(t["s"] - p), ti, pi)
            for ti, t in enumerate(tracks)
            for pi, p in enumerate(poles)
            if same_pole(t["s"], p)
        )
        used_t, used_p = set(), set()
        for _, ti, pi in pairs:
            if ti in used_t or pi in used_p:
                continue
            used_t.add(ti)
            used_p.add(pi)
            tracks[ti].update(s=poles[pi], latest=wi, pole_index=pi)
            tracks[ti]["appearances"].append(wi)
        for pi, p in enumerate(poles):
            if pi not in used_p:
                tracks.append(dict(s=p, latest=wi, pole_index=pi, appearances=[wi]))
    last = len(windows) - 1
    kept, dropped = [], []
    for t in tracks:
        a = t["appearances"]
        keep = last in a or any(y == x + 1 for x, y in zip(a, a[1:]) if y < last)
        (kept if keep else dropped).append(t)
    return kept, dropped


def safe(x):
    if isinstance(x, dict):
        return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return safe(x.tolist())
    if isinstance(x, np.generic):
        return safe(x.item())
    if isinstance(x, complex):
        return [safe(x.real), safe(x.imag)]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def window_tails(table, dt, n, freqs, stamps):
    """c_ref is at each channel's stamped first slot, never at t=0.

    Model c is its slot-n_ref value. Thus the pole exponential advances by
    n-n_ref, while the DFT exponential uses n+stamp. dc_ref is the central
    difference of these window residues; its secular term uses n-n_ref too.
    """
    r = np.empty((len(table), len(freqs), 2), complex)
    dr = np.empty_like(r)
    for k, p in enumerate(table):
        s = p["s"]
        q = (s - 2j * np.pi * np.asarray(freqs)) * dt
        den = -np.expm1(q)
        advance = n - p["n_ref"]
        for j, stamp in enumerate(stamps):
            base = (
                dt * np.exp(s * dt * advance - 2j * np.pi * np.asarray(freqs) * dt * (n + stamp)) / den
            )
            c = p["c_ref"][j]
            r[k, :, j] = base * c
            dr[k, :, j] = base * (p["dc_ref"][j] + c * p["ds"] * dt * (advance + np.exp(q) / den))
    return r, dr


def window_visibility(table, y, dt, n):
    win = y[n // 2 : n]
    rms = np.sqrt(np.mean(abs(win) ** 2, axis=0))
    rms = np.where(rms > 0, rms, 1.0)
    total = np.sum(abs(win / rms) ** 2)
    energy = []
    for p in table:
        clock = (np.arange(n // 2, n) - p["n_ref"]) * dt
        term = np.exp(p["s"] * clock[:, None]) * p["c_ref"]
        energy.append(np.sum(abs(term / rms) ** 2) / total)
    energy = np.asarray(energy)
    return energy, np.sqrt(energy)
