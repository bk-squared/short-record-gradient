"""A6: recover the stored cavity reference witness and state missing endpoints."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from common import FIG, ROOT, read_json, result, missing


def run():
    path = ROOT / 'round18_results/cavity/summary.json'
    data = read_json(path)
    value = data['reference']['difference_12tau_16tau_relative']
    values = {'board_1': None, 'board_2_stored_12_vs_16_relative': value,
              'board_2_stored_absolute_difference': data['derivative_gate']['absolute_floor'],
              'board_2_prefix_tau_s': data['reference']['slowest_tau_s']}
    return result('A6', '3.6e-5', values, {'board_1': None, 'board_2': f'{value:.1e}', 'board_2_component_verdict': 'differs'},
                  'not stored', [path, _public_sim / 'table1/mm_round17.py', _public_sim / 'end_criteria/comparator.py', FIG / 'H_board1_h_tables.json', FIG / 'H_board2_h_tables.json'],
                  {'board_2': 'summary.reference.difference_12tau_16tau_relative; derivative_gate.absolute_floor; reference.slowest_tau_s'},
                  'Stored comparator formula is exactly |g12-g16|/|g16|. Prefixes use the slowest identified read-mode tau (262.8806957132335 ns), at TM110; no cavity repeat spread. This recovers an existing computed witness, not a new endpoint calculation. The complex g12/g16 pair is absent from these JSONs.',
                  [missing('H_board{1,2}_h_tables.json: H-a..H-e keys and per-bin floor fields; round18_results/cavity summary.json, reference_before_ladder.json; round12_results method_C.json; stored n1-native-stops/case4/inputs/board_1 file listing.',
                           'Re-analyse each board reference.npz at TM110, truncating at 12 and 16 times that board TM110 tau and exporting both complex gradients. Board_1 lacks a stored 12/16 witness; board_2 has the stated stored scalar witness but not its complex endpoints.')])
