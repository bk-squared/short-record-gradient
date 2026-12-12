'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n7b-meep-input-1', 'n7b-meep-input-2'])

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np


def in_arc(x, y):
    """Select the closed 150 to 210 degree arc about the origin."""
    return 150 <= np.degrees(np.arctan2(y, x)) % 360 <= 210


def ring_epsilon(x, y, p=0., parameter="p1"):
    """Assign the selected logarithmic permittivity perturbation on the ring."""
    if not 4.5 <= np.hypot(x, y) <= 5.5:
        return 1.
    return 11.56 * np.exp(p if parameter == "p2" or in_arc(x, y) else 0.)


def layout(g):
    'Numerical simulation or post-processing.'
    y = 5.5 + g + .5
    return dict(bus_y=y, cell=[24., 2*(y+.5+4)], source=[-8., -y],
                reference=[-5.5, -y], through=[8., -y], drop=[-8., y])


def source_end(start_time, fwidth, cutoff=5.):
    """Return the end of Meep's truncated Gaussian pulse."""
    return start_time + 2*cutoff/fwidth


def write(path, data):
    """Write finite JSON by atomic replacement."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def parse_args(argv=None):
    """Parse acquisition settings and restrict bus-only source centres."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bus-only", action="store_true")
    parser.add_argument("--fcen", type=float, default=.13)
    parser.add_argument("--gap", type=float, default=.2)
    parser.add_argument("--root", type=Path, default=Path(_public_input('n7b-meep-input-1')))
    args = parser.parse_args(argv)
    if args.bus_only and args.fcen not in (.12, .13, .14):
        parser.error("--bus-only requires --fcen 0.12, 0.13 or 0.14")
    return args


def main():
    """Acquire c2 or one p=0 calibration record, with provenance and mode powers."""
    import meep as mp

    args = parse_args()
    assert mp.__version__ == "1.34.0", mp.__version__
    assert np.__version__ == "1.26.4", np.__version__
    assert args.gap in (.1, .15, .2, .25, .3)
    job = os.environ["JOB_ID"]
    name = "c2" if args.bus_only else f"g{args.gap:g}"
    if args.fcen != .13:
        name += f"-fc{args.fcen:g}"
    out = args.root / (name + "-" + job)
    out.mkdir(parents=True, exist_ok=True)
    pos = layout(args.gap)
    vec = lambda xy: mp.Vector3(*xy)
    material = mp.Medium(epsilon=11.56)
    geometry = [mp.Block(size=mp.Vector3(mp.inf, 1, mp.inf), center=mp.Vector3(0, sign*pos["bus_y"]), material=material)
                for sign in (-1, 1)]
    if not args.bus_only:
        geometry.extend([mp.Cylinder(5.5, material=material), mp.Cylinder(4.5, material=mp.air)])
    source = mp.GaussianSource(args.fcen, fwidth=.06)
    te = source_end(source.start_time, .06, source.cutoff)
    assert np.isclose(te, source.start_time + 2*source.cutoff*source.width)
    sim = mp.Simulation(cell_size=vec(pos["cell"]), geometry=geometry, boundary_layers=[mp.PML(2)],
        resolution=20, sources=[mp.EigenModeSource(source, center=vec(pos["source"]),
            size=mp.Vector3(0, 5), direction=mp.X, eig_band=1, eig_parity=mp.ODD_Z,
            eig_match_freq=True)])
    mode_monitor = sim.add_mode_monitor(.155, .01, 101,
        mp.ModeRegion(center=vec(pos["through"]), size=mp.Vector3(0, 5)))
    sim.init_sim()
    t, fields = [], []
    points = [vec(pos[k]) for k in ("reference", "through", "drop")]

    def record(s):
        """Append all signed point fields at each distinct native time."""
        now = float(s.meep_time())
        if not t or now > t[-1]:
            t.append(now)
            fields.append([float(np.real(s.get_field_point(mp.Ez, point))) for point in points])

    record(sim)
    started = time.monotonic()
    sim.run(record, until=te+3000)
    wall = time.monotonic()-started
    times, values = np.asarray(t), np.asarray(fields)
    dt = float(sim.fields.dt)
    assert np.allclose(np.diff(times), dt, rtol=1e-8, atol=dt*1e-7)
    assert np.isfinite(values).all() and np.max(abs(values[:, 0])) > 0
    coefficients = sim.get_eigenmode_coefficients(mode_monitor, [1, 2], eig_parity=mp.ODD_Z)
    freq = np.asarray(mp.get_flux_freqs(mode_monitor))
    powers = abs(coefficients.alpha)**2
    lines, first = inspect.getsourcelines(mp.GaussianSource)
    meta = dict(job=job, name=name, gap=args.gap, p=0., bus_only=args.bus_only,
        meep_version=mp.__version__, numpy_version=np.__version__, source_commit=os.environ["N7_SOURCE_COMMIT"],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source=dict(frequency=args.fcen, fwidth=.06, cutoff=source.cutoff, start_time=source.start_time,
            end=te, definition=[dict(line=first+i, text=line.strip()) for i, line in enumerate(lines)
            if any(k in line for k in ("self.width =", "self.cutoff =", "self.start_time =", "gaussian_src_time("))]),
        positions=pos, realized=dict(cell=list(sim.cell_size), resolution=20,
            cell_counts=[int(round(v*20)) for v in pos["cell"]],
            dielectric_array_shape=list(sim.get_array(component=mp.Dielectric).shape), gap_cells=args.gap*20),
        samples=len(t), dt=dt, final_time=t[-1], run_wall_s=wall, seconds_per_step=wall/(len(t)-1),
        mode_frequencies=freq.tolist(), mode_power=powers.tolist(),
        mode_share_definition="sum_direction(abs(alpha_band2)^2)/sum_band_direction(abs(alpha)^2)",
        log=_public_input('n7b-meep-input-2')+job+".log")
    np.savez(out/"record.npz", t=times, ez=values, dt=dt, mode_frequencies=freq,
             mode_alpha=coefficients.alpha, meep_version=mp.__version__, numpy_version=np.__version__,
             metadata_json=json.dumps(meta))
    write(out/"metadata.json", meta)
    write(args.root/(name+".json"), dict(directory=str(out), **meta))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
