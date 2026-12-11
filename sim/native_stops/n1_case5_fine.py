"""Read case 5's unchanged measurement at native samples around stored stops."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
from pathlib import Path

import numpy as np

import n1_cases45 as cases

CRITERIA = tuple(f'energy {db} dB' for db in (-30, -40, -50, -60)) + ('port signal',)


def window_times(times, stop, alpha):
    """Select the inclusive native window and add the exact stop once."""
    times = np.asarray(times)
    selected = times[np.abs(alpha * (times - stop)) <= .3]
    return [(float(t), bool(np.any(selected == t)))
            for t in np.unique(np.append(selected, stop))]


def relative_difference(value, reference):
    """Compare a reproduced epsilon_g with its stored nonzero value."""
    return float(abs(value - reference) / abs(reference))


def departure_extrema(rows):
    """Locate both measured departure extrema, retaining their physical times."""
    values = [row['departure_from_estimate'] for row in rows]
    return {name: {key: rows[index][key] for key in
                   ('time_s', 'alpha_T', 'departure_from_estimate')}
            for name, index in (('min', int(np.argmin(values))),
                                ('max', int(np.argmax(values))))}


def fine_measurements(measure, nominal, alpha, reference, stored):
    """Call the existing measure at each requested time; assign no verdict."""
    if alpha is None:
        raise ValueError('case 5 identification did not supply alpha')
    windows = []
    for criterion in CRITERIA:
        stop = next(row for row in stored['stops'] if row['criterion'] == criterion)
        T = stop['bracket']['upper']['time_s'] if criterion.startswith('energy') else stop['event']['time_s']
        rows = [dict(measure(t), is_port_sample=is_sample)
                for t, is_sample in window_times(nominal['u_time'], T, alpha)]
        reproduced = next(row for row in rows if row['time_s'] == T)
        windows.append(dict(criterion=criterion, stored_stop=stop, stop=reproduced,
                            stop_epsilon_g_relative_difference=relative_difference(
                                reproduced['epsilon_g'], stop['epsilon_g']),
                            rows=rows, departure_extrema=departure_extrema(rows)))
        print(f'Completed {criterion}', flush=True)
    curve = [measure(row['time_s']) for row in stored['curve']]
    differences = [relative_difference(row['epsilon_g'], old['epsilon_g'])
                   for row, old in zip(curve, stored['curve'])]
    return dict(alpha_per_s=alpha, reference=reference, windows=windows,
                curve=curve, stored_curve=stored['curve'],
                curve_epsilon_g_relative_differences=differences,
                curve_max_epsilon_g_relative_difference=max(differences),
                corrected_prediction=stored['corrected_prediction'])


def main():
    """Refuse an existing output folder and read the original case-5 route."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--case5', type=Path, required=True)
    parser.add_argument('--stored', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    stored = cases.read(args.stored)['case5']
    if len(stored['curve']) != 161:
        raise ValueError('expected the stored 161-point curve')
    def reader(measure, nominal, alpha, reference):
        return fine_measurements(measure, nominal, alpha, reference, stored)
    result = cases.case5_analysis(args.case5, args.out, measurement_reader=reader)
    if 'windows' not in result:
        raise RuntimeError(f'case 5 measurement unavailable: {result.get("status")}')
    result['inputs'] = cases.provenance([args.stored, args.case5 / 'meta.json',
        args.case5 / 'comparator.json', args.case5 / 'nominal/_openems_stdout.log'] +
        [args.case5 / label / name
         for label in ('nominal', 'h_plus', 'h_minus', 'half_plus', 'half_minus')
         for name in ('record.json', 'port_record.npz')])
    cases.n1.write(args.out / 'fine.json', result)


if __name__ == '__main__':
    main()
