"""A5: interpolate a stored domain-energy crossing when available."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import math
from common import ROOT, result, missing


def energy_crossing(times, energies, alpha_mean):
    if len(times) != len(energies) or len(times) < 2 or any(e <= 0 for e in energies):
        raise ValueError('positive energy samples and matching time required')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('increasing time required')
    peak = max(energies)
    start = energies.index(peak)
    db = [10*math.log10(e/peak) for e in energies]
    for i in range(start+1, len(times)):
        if db[i] <= -30:
            fraction = (-30-db[i-1])/(db[i]-db[i-1])
            return alpha_mean*(times[i-1]+fraction*(times[i]-times[i-1]))
    return None


def run():
    return result('A5', 'domain energy down 30 dB at mean alpha*T ≈3.5', None, None,
                  'not stored', [_public_sim / 'two_pole_circular/r32_meep.py', _public_sim / 'two_pole_circular/r32_rfx.py',
                                 _public_sim / 'two_pole_square/r28_tp2_solve.py'], [],
                  'Round32 end_port_energy_db is port energy, not domain energy. No domain-energy series was found; no port-energy substitution. Synthetic helper interpolates 10log10(E/Epeak) linearly in time after the global peak.',
                  [missing('two_pole_square and round32_results: filenames energy/domain/trace/raw_record and energy/domain fields in run/point metadata and producers; native_stops code and stored n1-native-stops/case1,case4,cont1 listings (case1 only meta.json/comparator.json; case4 board_1 records are the single-pole cavity).',
                           'The circular two-pole round32 long runs must supply a saved spatial-field/domain-energy trace plus mean alpha. Stored port traces cannot reconstruct domain energy. If spatial snapshots were not saved, a new acquisition with domain-energy recording would be required; none was launched.')])
