"""A2: identify stored complex TM110 extrapolation comparisons and band gaps."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from common import FIG, ROOT, csv_rows, result, missing


def run():
    path = FIG / 'd1_tm110_gradients.csv'
    rows = [r for r in csv_rows(path) if r['board'] == '2' and r['method'] == 'P+F'
            and r['parameter'] == 'ln_eps_r' and 26 <= float(r['T_ns']) < 27]
    values = []
    for row in rows:
        gx = complex(float(row['gradient_real']), float(row['gradient_imag']))
        gr = complex(float(row['reference_real']), float(row['reference_imag']))
        values.append({'T_ns': float(row['T_ns']), 'TM110_relative_error': abs(gx-gr)/abs(gr)})
    return result('A2', 'S11 ≤0.05 dB, ≤0.5 deg; band gradient ≤1%; TM110 0.5%', values,
                  {'TM110_percent': [f"{100*v['TM110_relative_error']:.1f}%" for v in values],
                   'band_magnitude_db': None, 'band_phase_deg': None, 'band_gradient_relative': None},
                  'not stored', [path, FIG / 'H_board2_h_tables.json'], [r['csv_line'] for r in rows],
                  'TM110 formula |gx-gr|/|gr|. H tables store aggregate metrics for product/lane_multichannel, not the P+F complex band spectra required here; no route substitution.',
                  [missing('Fig.6 inputs H_board{1,2}_h_tables.json and d1_tm110_gradients.csv; round21b_results (s11_gradient_curve.csv, check.json); round6*_results (completion*.csv/json): complex band S11/gradient, phase, P+F at steps 27578.',
                           'Re-analyse the stored H board_2 27578-step record plus reference.npz with the original three-probe P+F completion; export per-bin complex Sx,Sref,gx,gref. Source family acc-hd-smoke-20260930T101719Z/H/board_2. No solver acquisition is needed if those records remain.')])
