"""Read the native uniform-lane Ca without executing a time step."""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import json
from pathlib import Path

import numpy as np
import n13a_coeffs as coeffs


def scalar(value):
    """Record a binary value without losing its native scalar representation."""
    return dict(value=float(value), repr=repr(value), float_hex=float(value).hex())


def formula(epsilon, sigma, dt):
    """Form the independent float64 material formula from realized operands."""
    epsilon, sigma, dt = (np.float64(x) for x in (epsilon, sigma, dt))
    eta = sigma * dt / (np.float64(2) * epsilon * np.float64(coeffs.EPS_0))
    ca = (np.float64(1) - eta) / (np.float64(1) + eta)
    return dict(eta=float(eta), Ca_f=float(ca),
                deficit_steps=float((np.float64(1) - ca) / np.float64(2**-24)),
                decay_f=float(eta / dt), EPS_0=scalar(coeffs.EPS_0),
                formula='eta=sigma*dt/(2*epsilon_r*EPS_0); Ca_f=(1-eta)/(1+eta); '
                        'deficit_steps=(1-Ca_f)/2**-24; decay_f=eta/dt')


def ca_values(values, dt, reference):
    """Count native Ca values and compute deficits, decay and signed float64 ulps."""
    distinct, counts = np.unique(values, return_counts=True)
    rows = []
    for ca, count in zip(distinct, counts):
        wide, dt64 = np.float64(ca), np.float64(dt)
        decay = (np.float64(1) - wide) / ((np.float64(1) + wide) * dt64)
        row = dict(scalar(ca), count=int(count),
                   deficit_steps=float((np.float64(1) - wide) / np.float64(2**-24)),
                   decay=float(decay), decay_relative_difference=float(decay / reference['decay_f'] - 1))
        if values.dtype == np.float64:
            ca_f = np.float64(reference['Ca_f'])
            row['Ca_minus_Ca_f_float64_ulps'] = float((wide - ca_f) / np.spacing(ca_f))
        rows.append(row)
    return rows


def stamped_cells(fill, sigma_lumped, eps_lumped):
    """Mark cells with any nonzero native lumped part, without subtracting it."""
    stamped = np.zeros_like(fill)
    for value in (*sigma_lumped, *eps_lumped):
        if value is not None:
            stamped |= value != 0
    return stamped


def edge_masks(fill, component, active, sigma_lumped, eps_lumped):
    """Partition bulk, own-port, port-adjacent, inactive, wall and beyond edges."""
    interior = fill.copy()
    adjacent = stamped_cells(fill, sigma_lumped, eps_lumped)
    own = np.zeros_like(fill)
    for value in (sigma_lumped[component], eps_lumped[component]):
        if value is not None:
            own |= value != 0
    for axis in range(3):
        if axis == component:
            continue
        previous = np.zeros_like(fill)
        dst, src = [slice(None)] * 3, [slice(None)] * 3
        dst[axis], src[axis] = slice(1, None), slice(None, -1)
        previous[tuple(dst)] = interior[tuple(src)]
        interior &= previous
        adjacent |= np.take(adjacent, np.maximum(np.arange(fill.shape[axis]) - 1, 0), axis=axis)
    indices = np.indices(fill.shape)
    beyond = indices[component] == fill.shape[component] - 1
    bulk = ~(own | adjacent)
    return dict(interior_fill_bulk=interior & active & bulk,
                port_edge=own, port_adjacent=~own & adjacent,
                inactive_fill=interior & ~active & bulk,
                wall_plane=~(interior | beyond) & bulk, beyond_hi=beyond & bulk)


def readout(arm):
    """Build once and report native materials, dt and all coefficient edge classes."""
    import jax
    snapshot = coeffs.build_scene(arm, coeffs.EPS_FILL)
    dt, fill = snapshot['grid_dt'], snapshot['fill']
    sigma_lumped, eps_lumped = snapshot['sigma_lumped'], snapshot['eps_lumped']
    unstamped = fill & ~stamped_cells(fill, sigma_lumped, eps_lumped)
    eps = np.unique(snapshot['eps_r'][unstamped])
    sigma = np.unique(snapshot['sigma'][unstamped])
    if len(eps) != 1 or len(sigma) != 1:
        raise coeffs.Refused('readout requires one realized fill material')
    reference = formula(eps[0], sigma[0], dt)
    components = {}
    for axis, name in enumerate(('ex', 'ey', 'ez')):
        ca = snapshot['actual'][0][axis]
        components[name] = {
            label: dict(count=int(mask.sum()), values=ca_values(ca[mask], dt, reference))
            for label, mask in edge_masks(fill, axis, snapshot['active'][axis],
                                          sigma_lumped, eps_lumped).items()}
    return dict(arm=arm, jax_enable_x64=bool(jax.config.jax_enable_x64),
                grid=dict(type=snapshot['build']['grid']['type']),
                **{key: snapshot['build'][key] for key in
                   ('dt_operand_type', 'dt_effective_dtype', 'device_name')},
                grid_dt=dict(scalar(dt), python_type=f'{type(dt).__module__}.{type(dt).__qualname__}'),
                coefficient_dtypes={name: [str(v.dtype) for v in family]
                                    for name, family in zip(('Ca', 'Cb'), snapshot['actual'])},
                realized_fill=dict(epsilon_r=scalar(eps[0]), sigma_S_per_m=scalar(sigma[0])),
                time_steps_executed=0, formula=reference, components=components,
                decay_formula='(1-Ca)/((1+Ca)*dt); relative_difference=decay/decay_f-1',
                ulp_formula='(Ca-Ca_f)/spacing(Ca_f), float64')


def main():
    """Write one new JSON file and print a completion marker without readout values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('A', 'A32'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = readout(args.arm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('N13_CA_READOUT_COMPLETE')


if __name__ == '__main__':
    main()
