"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import math
from pathlib import Path

from n10_records import write_json


def complex_array(value):
    """Decode model/residue pairs without changing their returned order."""
    import numpy as np
    if isinstance(value, dict):
        return complex(value['re'], value['im'])
    return np.asarray([complex_array(item) for item in value])


def checked(a, b, difference, tolerance):
    """Keep the two values and the actual test alongside each verdict component."""
    import numpy as np
    difference = np.asarray(difference)
    return dict(A=a, B=b, difference=difference, tolerance=tolerance,
                passed=bool(np.all(np.isfinite(difference)) and np.all(difference <= tolerance)))


def window_quantities(a, b):
    """Compare one common physical window; eigenvalue indices are only reported."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    ma, mb = a['model'], b['model']
    ta, tb = a['tm110'], b['tm110']
    sa, sb = complex_array(ma['s']), complex_array(mb['s'])
    rows, columns = linear_sum_assignment(abs(sa[:, None] - sb[None, :]))
    paired = [dict(A_index=int(i), B_index=int(j), distance_per_s=float(abs(sa[i]-sb[j])))
              for i, j in zip(rows, columns)]
    count_a = int(sum((sa.imag > 0) & (sa.imag < 2*np.pi*12e9)))
    count_b = int(sum((sb.imag > 0) & (sb.imag < 2*np.pi*12e9)))
    rank = checked(ma['rank'], mb['rank'], abs(mb['rank']-ma['rank']), 0)
    count = checked(count_a, count_b, abs(count_b-count_a), 0)
    q1 = dict(rank=rank, kept_in_band=count, paired_poles=paired,
              selected_indices=[ta['index'], tb['index']],
              selection='same pilot seed through comparator.track_poles; q2/q3 judge f/alpha',
              passed=rank['passed'] and count['passed'])
    halfwidth = ta['f_hz'] / (2*ta['Q'])
    q2 = checked(ta['f_hz'], tb['f_hz'], abs(tb['f_hz']-ta['f_hz']), 1e-3*halfwidth)
    q3 = checked(ta['alpha_per_s'], tb['alpha_per_s'],
                 abs(tb['alpha_per_s']/ta['alpha_per_s']-1), 1e-4)
    ca, cb = complex_array(ta['residues']), complex_array(tb['residues'])
    residue = checked(ca, cb, abs(cb-ca), 1e-3*abs(ca))
    shares = checked(a['nonresonant_share'], b['nonresonant_share'],
                     abs(np.asarray(b['nonresonant_share'])-a['nonresonant_share']), 1e-3)
    q5 = dict(residues=residue, nonresonant_share=shares,
              passed=residue['passed'] and shares['passed'])
    indicators = {}
    for name in ('n_growing_discarded', 'n_invalid', 'n_guard_dropped'):
        indicators[name] = checked(ma[name], mb[name], abs(mb[name]-ma[name]), 0)
    ga = float(max(ma['growing_amplitude'], default=0))
    gb = float(max(mb['growing_amplitude'], default=0))
    growth = checked(ga, gb, abs(gb-ga), .1*abs(ga))
    growth['both_below_1e_6'] = ga < 1e-6 and gb < 1e-6
    growth['passed'] |= growth['both_below_1e_6']
    indicators['largest_growing_amplitude'] = growth
    q6 = dict(indicators=indicators, fields_compared_B_C_instead=[],
              passed=all(item['passed'] for item in indicators.values()))
    return dict(q1=q1, q2=q2, q3=q3, q5=q5, q6=q6,
                decimation={row.get('route', route): dict(factors=model['factors'],
                                                        n_decimated=model['n_decimated'])
                            for row, route, model in ((a, 'A', ma), (b, 'B', mb))})


def pair_comparison(first, second):
    """Read two common windows; do not assign a top-level scientific verdict."""
    quantities = {}
    for i, (a, b) in enumerate(zip(first, second), 1):
        for key in ('record_sha256', 'seed', 'target_hz', 'window_steps', 'dt_s'):
            if a[key] != b[key]:
                raise ValueError(f'comparison windows disagree at {key}')
        quantities[f'window{i}'] = window_quantities(a, b)
    ratios = [abs(rows[1]['tm110']['alpha_per_s']/rows[0]['tm110']['alpha_per_s']-1)
              for rows in (first, second)]
    q4 = checked(*ratios, abs(ratios[1]-ratios[0]), 1e-4)
    q4['window_check_passes'] = [value <= .0025 for value in ratios]
    q4['window_check_tolerance'] = .0025
    q4['passed'] &= q4['window_check_passes'][0] == q4['window_check_passes'][1]
    quantities['q4'] = q4
    return quantities


def compare(a, b, c=None, *, attribution=None):
    """Only B against A on the comparison windows determines equivalence."""
    ab = pair_comparison(a, b)
    misses = sorted({key for group in (ab['window1'], ab['window2'])
                     for key, value in group.items() if key.startswith('q') and not value['passed']}
                    | ({'q4'} if not ab['q4']['passed'] else set()))
    for rows in (a, b):
        if rows[0]['record_sha256'] != rows[1]['record_sha256']:
            raise ValueError('two windows must use the same saved record')
    report = dict(record_sha256=a[0]['record_sha256'], seed=a[0]['seed'], target_hz=a[0]['target_hz'],
                  B_against_A=ab, misses=misses,
                  verdict='equivalent' if not misses else 'miss at ' + ', '.join(misses))
    if c is not None:
        report['reported_only'] = dict(C_against_A=pair_comparison(a, c),
                                       C_against_B=pair_comparison(b, c))
    if attribution is not None:
        aa, bb, cc = (attribution[route] for route in 'ABC')
        report['attribution_reported_only'] = dict(B_against_A=pair_comparison(aa, bb),
                                                  C_against_A=pair_comparison(aa, cc),
                                                  C_against_B=pair_comparison(bb, cc))
    return report


def main():
    """Read separately computed route JSONs, including the corrected C windows."""
    p = argparse.ArgumentParser()
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()

    def read(prefix, route):
        return [json.loads((a.directory / f'{prefix}{i}_{route}.json').read_text()) for i in (1, 2)]

    report = compare(read('compare', 'A'), read('compare', 'B'))
    write_json(a.out, report)
    print('N10_COMPARISON', report['verdict'], flush=True)


if __name__ == '__main__':
    main()
