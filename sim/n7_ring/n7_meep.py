"""Meep Basics tutorial: Modes of a Ring Resonator, after-sources reproduction."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n7-meep-input-1', 'n7-meep-input-2'])

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np


TUTORIAL_URL = "https://meep.readthedocs.io/en/latest/Python_Tutorials/Basics/#modes-of-a-ring-resonator"
PAGE = dict(url=TUTORIAL_URL, modes=[(.118, 81), (.147, 316), (.175, 1677)])
RUN_T = dict(url=TUTORIAL_URL, modes=[(.118102, 80.68), (.147163, 316.46), (.175247, 1678.55)])


def compare_modes(modes, source_end):
    """Match page modes within 5e-3 and apply the inclusive tutorial bar."""
    comparisons, matched = [], set()
    for (f, q), (tf, tq) in zip(PAGE["modes"], RUN_T["modes"]):
        k = min(range(len(modes)), key=lambda i: abs(modes[i]["f"]-f)) if modes else None
        row = dict(page_f=f, page_Q=q, run_T_f=tf, run_T_Q=tq)
        if k is None or abs(modes[k]["f"]-f) > 5e-3:
            row.update(f=None, Q=None, matched=False, passed=False)
        else:
            m = modes[k]
            row.update(**m, matched=True, alpha0=float(np.pi*m["f"]/m["Q"]),
                       delta_f=m["f"]-f, delta_Q=m["Q"]-q, absolute_f=abs(m["f"]-f), relative_Q=abs(m["Q"]/q-1),
                       delta_f_run_T=m["f"]-tf, delta_Q_run_T=m["Q"]-tq,
                       passed=bool(f-5e-4 <= m["f"] <= f+5e-4 and q*.99 <= m["Q"] <= q*1.01))
            matched.add(k)
        comparisons.append(row)
    complete = all(r["matched"] for r in comparisons)
    return dict(comparisons=comparisons, comparator_passed=all(r["passed"] for r in comparisons),
                unmatched_modes=[m for k,m in enumerate(modes) if k not in matched],
                reference_duration=source_end+16/min(r["alpha0"] for r in comparisons) if complete else None)


def run_duration(reference_duration, override):
    """Replace the reproduced duration only when an override is supplied."""
    return reference_duration if override is None else override


def write(path, data):
    """Write finite JSON atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    """Record every native Ez sample and stop on the fixed comparator gate."""
    import meep as mp

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["reproduce", "run"])
    parser.add_argument("--duration", type=float)
    parser.add_argument("--p", type=float, default=0.0)
    parser.add_argument("--name", default="nominal")
    parser.add_argument("--root", type=Path, default=Path(_public_input('n7-meep-input-1')))
    args = parser.parse_args()
    assert mp.__version__ == "1.34.0", mp.__version__
    assert np.__version__ == "1.26.4", np.__version__
    job = os.environ["JOB_ID"]
    out = args.root / ("reproduction-" + job if args.mode == "reproduce" else args.name + "-" + job)
    out.mkdir(parents=True, exist_ok=True)
    provenance = dict(meep_version=mp.__version__, numpy_version=np.__version__, job=job,
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      source_commit=os.environ["N7_SOURCE_COMMIT"])
    print(json.dumps(provenance), flush=True)
    if args.mode == "run":
        reproduction = json.loads((args.root / "reproduction.json").read_text())
        if not reproduction["comparator_passed"]:
            raise RuntimeError("tutorial Meep comparator failed")
        duration = run_duration(reproduction["reference_duration"], args.duration)
    source = mp.GaussianSource(0.15, fwidth=0.1)
    source_lines, first_line = inspect.getsourcelines(mp.GaussianSource)
    quoted = [dict(line=first_line + i, text=line.strip()) for i, line in enumerate(source_lines)
              if any(word in line for word in ("self.width =", "self.cutoff =", "self.start_time =", "self.start_time + 2", "gaussian_src_time("))]
    tp = source.start_time + source.cutoff * source.width
    source_end = source.start_time + 2 * source.width * source.cutoff
    geometry = [mp.Cylinder(radius=2, material=mp.Medium(epsilon=11.56 * np.exp(args.p))),
                mp.Cylinder(radius=1)]
    point = mp.Vector3(1.1, 0)
    sim = mp.Simulation(cell_size=mp.Vector3(16, 16), boundary_layers=[mp.PML(2)],
                        geometry=geometry, sources=[mp.Source(source, component=mp.Ez, center=point)],
                        resolution=10)
    sim.init_sim()
    t, y = [float(sim.meep_time())], [float(np.real(sim.get_field_point(mp.Ez, point))) ]

    def record(s):
        """Append one signed field value at each distinct native time."""
        now = float(s.meep_time())
        if now > t[-1]:
            t.append(now)
            y.append(float(np.real(s.get_field_point(mp.Ez, point))))

    start = time.monotonic()
    if args.mode == "reproduce":
        harminv = mp.Harminv(mp.Ez, point, 0.15, 0.1)
        sim.run(mp.after_sources(harminv), record, until_after_sources=300)
    else:
        sim.run(record, until=duration)
    wall = time.monotonic() - start
    times, values = np.asarray(t), np.asarray(y)
    dt = float(sim.fields.dt)
    assert np.allclose(np.diff(times), dt, rtol=1e-8, atol=dt * 1e-7)
    assert np.isfinite(values).all() and np.max(abs(values)) > 0
    meta = dict(**provenance, p=args.p, origin="run start", mesh=[list(sim.cell_size), sim.resolution],
                excitation=[0.15, 0.1, list(point)], epsilon=11.56 * float(np.exp(args.p)),
                duration_override=args.duration, requested_duration=duration if args.mode == "run" else None,
                dt=dt, samples=len(t), final_time=t[-1], run_wall_s=wall,
                steps_per_s=(len(t) - 1) / wall, source_t_p=tp, source_end=source_end,
                source_definition=dict(file=inspect.getsourcefile(mp.GaussianSource), lines=quoted,
                    cpp_url="https://github.com/NanoComp/meep/blob/v1.34.0/src/sources.cpp#L78-L82",
                    cpp_line="peak_time = 0.5 * (st + et);", formula="t_p=start_time+cutoff*width=(start_time+end_time)/2"),
                realized=dict(cell=list(sim.cell_size), resolution=sim.resolution,
                              epsilon_array_shape=list(sim.get_array(component=mp.Dielectric).shape)),
                log=_public_input('n7-meep-input-2') + job + ".log")
    np.savez(out / "record.npz", t=times, ez=values, dt=dt,
             meep_version=mp.__version__, numpy_version=np.__version__, metadata_json=json.dumps(meta))
    if args.mode == "reproduce":
        modes = [dict(f=float(m.freq), Q=float(m.Q), alpha=float(-2 * np.pi * m.decay), amplitude=float(abs(m.amp)))
                 for m in harminv.modes]
        comparison = compare_modes(modes, source_end)
        passed = comparison["comparator_passed"]
        meta.update(**comparison, modes=modes, tutorial=PAGE, run_T=RUN_T,
                    historical_call="sim.run(mp.after_sources(mp.Harminv(mp.Ez, mp.Vector3(r + 0.1), fcen, df)), until_after_sources=300)",
                    reference_formula="source_end+16/min(pi*f_measured/Q_measured) over three matched modes")
        write(out / "reproduction.json", meta)
        write(args.root / "reproduction.json", meta)
        print(json.dumps(meta), flush=True)
        if not passed:
            raise SystemExit("STOP: declared reproduction check failed")
    else:
        write(out / "metadata.json", meta)
        write(args.root / (args.name + ".json"), dict(directory=str(out), **meta))
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
