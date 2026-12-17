"""Round 38 optimum: the paper's spline rule (r32_tables / round34 read_optimum): cubic spline (not-a-knot) of the objective over u on
24001 points, mapped to delta/alpha by the spline of delta/alpha over u. J_T minimised; equal-ripple: min|S21,T|^2 maximised.
Shift = delta*_k - delta*_6.6. Facts only."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import json, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/circular"))
    H = parser.parse_args().root
    res = {}
    for solver in ["rfx", "openems", "meep"]:
        S = sorted(json.load(open(H/solver/'points.json')), key=lambda r: r['u'])
        u = np.array([r['u'] for r in S]); da = np.array([r['delta_over_alpha'] for r in S]); sd = CubicSpline(u, da); ug = np.linspace(u[0], u[-1], 24001)
        res[solver] = dict(n=len(S), reproduce_max_rel=max(r['reproduce_max_rel'] for r in S))
        for name, key, sgn in (('J_T', 'J', 1), ('equal_ripple', 'minS21sq', -1)):
            d = {}
            for k in ('1.0', '1.5', '2.0', '3.0', '4.6', '6.6'):
                y = sgn*np.array([r[key][k] for r in S]); g = CubicSpline(u, y)(ug); j = int(np.argmin(g)); js = int(np.argmin(y))
                d[k] = dict(delta_star=float(sd(ug[j])), bracketed=bool(j not in (0, len(ug)-1) and js not in (0, len(y)-1)))
            for k in d: d[k]['shift'] = d[k]['delta_star']-d['6.6']['delta_star']
            res[solver][name] = d
            print(solver, name, ' '.join(f"{k}:{v['shift']:+.4f}{'' if v['bracketed'] else '(unbracketed)'}" for k, v in d.items()))
    json.dump(res, open(H/'optimum.json', 'w'), indent=1)


if __name__ == "__main__":
    main()
