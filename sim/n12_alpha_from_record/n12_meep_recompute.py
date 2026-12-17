'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
from pathlib import Path
import time
import resource

import numpy as np

from n12_records import external_rows
from native_stops.n1_analyse import write

TIME = 1e-3/299792458.


def build_cavity(q, resolution, theta, builder=None):
    'Numerical simulation or post-processing.'
    if builder is None:
        from xm_meep import build as builder
    return builder(q, resolution, theta)


def run(out, label, q, theta, frequency, end_time):
    'Numerical simulation or post-processing.'
    import meep as mp
    import meep.adjoint as mpa
    from autograd import numpy as npa
    from xm_meep import MON
    sim, region = build_cavity(q, 2, theta)
    samples = []
    field = mpa.FourierFields(sim, mp.Volume(center=MON, size=mp.Vector3()), mp.Ez)
    def sample(s):
        """Retain the native clock and signed field without envelope processing."""
        samples.append((s.meep_time(), s.get_field_point(mp.Ez, MON)))
    opt = mpa.OptimizationProblem(simulation=sim,
        objective_functions=lambda e: npa.sum(npa.abs(e)**2), objective_arguments=[field],
        design_regions=[region], frequencies=[frequency*TIME], decay_by=1e-30,
        minimum_run_time=end_time/TIME, maximum_run_time=end_time/TIME, step_funcs=[sample])
    start = time.monotonic()
    try:
        opt([np.full(13*12, theta)], need_gradient=False)
        native = complex(np.asarray(opt.results_list[0]).squeeze())
        versions = dict(meep_version=mp.__version__, numpy_version=np.__version__)
        trace = np.asarray(samples, complex)
        np.savez(out/(label+'.npz'), time_meep=trace[:, 0].real, Ez=trace[:, 1], **versions)
        metadata = dict(label=label, origin='run start',mesh=[list(sim.cell_size),sim.resolution],excitation=[list(sim.sources[0].center),float(sim.fields.last_source_time())],q_d=q, theta=theta, E=native,
            forward_end_meep=float(sim.meep_time()), source_end_meep=float(sim.fields.last_source_time()),
            frequency_hz=frequency, wall_s=time.monotonic()-start, verdict='', **versions)
        write(out/(label+'.json'), metadata)
    finally:
        sim.reset_meep()


def main():
    """Recompute only the two missing nominal and central-difference references."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    import meep as mp
    if (mp.__version__, np.__version__) != ('1.34.0', '1.26.4'):
        raise RuntimeError('Meep 1.34.0 and NumPy 1.26.4 are required')
    start = time.monotonic()
    for q in (300, 1000):
        _, rows = external_rows(args.frozen, 'meep', q)
        alpha = rows[0]['x']/rows[0]['T_s']
        h, f = rows[0]['h'], rows[0]['frequency_hz']
        out = args.out/f'meep_q{q}'
        out.mkdir(parents=True, exist_ok=True)
        for label, theta in (('nominal', .5), ('plus', .5+h), ('minus', .5-h)):
            run(out, label, q, theta, f, 22.3/alpha)
        write(out/'meta.json', dict(q_d=q, alpha_ref_per_s=alpha, frequency_hz=f, h=h,
            reference_length_alpha_T=22.3, reference_pole_source='frozen Fig. 4(a)', verdict=''))
    write(args.out/'meep_usage.json', dict(wall_s=time.monotonic()-start,
        cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, verdict=''))


if __name__ == '__main__':
    main()
