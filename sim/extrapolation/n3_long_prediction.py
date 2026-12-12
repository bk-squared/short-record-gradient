'Predict identification memory from measured input sizes.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n3-long-prediction-input-1', 'n3-long-prediction-input-2', 'n3-long-prediction-input-3', 'n3-long-prediction-input-4', 'n3-long-prediction-input-5', 'n3-memory-probe-record'])
import hashlib
import json
import sys
from pathlib import Path

M = {7868: 108, 10491: 151, 13113: 192, 15736: 234, 20981: 317, 26226: 401, 27578: 423, 55156: 863}
M_LONG = 2183
LONG = 137889
LIMIT = 192 * 2**30


def load(base, arm, steps):
    for folder in ('per-rung/results', 'results'):
        path = base / folder / f'{arm}_rung_{steps}.json'
        if path.exists():
            return path, json.loads(path.read_text())
    raise FileNotFoundError(arm, steps)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(points):
    n = len(points)
    sx = sum(m * m for m, _ in points)
    sxx = sum((m * m) ** 2 for m, _ in points)
    sy = sum(p for _, p in points)
    sxy = sum(m * m * p for m, p in points)
    c = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - c * sx) / n
    return a, c, max(abs(a + c * m * m - p) for m, p in points)


def main_fit_prediction(item):
    """Apply the 1.5-window ratio to the quadratic term or matched envelope."""
    if 'fit_a_bytes' in item:
        return int(item['fit_a_bytes'] + item['fit_c_bytes'] * M_LONG**2 / 2.25)
    return int(item['predicted_peak_bytes'] / 2.25)


def predict(BASE, OUT):
    """Read memory and rank metadata only and write the two predictions per arm."""
    rows, arms, receipts = [], {}, []
    for level in (80, 60, 40, 30, 20):
        for seed in range(5):
            arm = f'noise_{level}_seed{seed}'
            points, basis = [], []
            if arm == 'noise_80_seed0':
                for steps in (27578, 55156):
                    receipt = json.loads((BASE / 'memory-probe' / _public_input('n3-memory-probe-record') / f'rung-{steps}'
                                          / 'receipt.json').read_text())
                    points.append((M[steps], receipt['ru_maxrss_bytes']))
                    basis.append(BASE / 'memory-probe' / _public_input('n3-memory-probe-record') / f'rung-{steps}' / 'receipt.json')
            for steps, m in M.items():
                if arm == 'noise_80_seed0':
                    break
                path, rung = load(BASE, arm, steps)
                if rung['decimation'] != [7, 3] or rung['rank'] < m - 8:
                    raise ValueError((arm, steps, rung['rank'], rung['decimation']))
                points.append((m, rung['peak_host_bytes']))
                basis.append(path)
            a, c, residual = fit(points)
            rows.append(dict(arm=arm, n_points=len(points), predicted=a + c * M_LONG**2, max_residual=residual))
            arms[arm] = dict(steps=LONG, predicted_peak_bytes=int(a + c * M_LONG**2), fit_a_bytes=a, fit_c_bytes=c,
                             max_residual_bytes=residual, basis=[_public_input('n3-long-prediction-input-2') + str(b.relative_to(BASE.parent)) for b in basis])
            receipts.extend(dict(path=_public_input('n3-long-prediction-input-5') + str(b.relative_to(BASE.parent)), sha256=digest(b)) for b in basis)
            arm = f'noise_matched_{level}_seed{seed}'
            path, rung = load(BASE, arm, 55156)
            predicted = rung['peak_host_bytes'] * (M_LONG / 863) ** 2
            rows.append(dict(arm=arm, n_points=1, predicted=predicted, max_residual=None))
            arms[arm] = dict(steps=LONG, predicted_peak_bytes=int(predicted), basis=[_public_input('n3-long-prediction-input-3') + str(path.relative_to(BASE.parent))],
                             basis_peak_bytes=rung['peak_host_bytes'])
            receipts.append(dict(path=_public_input('n3-long-prediction-input-4') + str(path.relative_to(BASE.parent)), sha256=digest(path)))

    probe_points, probe_measurements = [], []
    for steps in (27578, 55156):
        path = BASE / 'memory-probe' / _public_input('n3-memory-probe-record') / f'rung-{steps}' / 'stages.json'
        stage = next(row for row in json.loads(path.read_text()) if row['stage'] == 'late.fit')
        peak = stage['peak_rss_bytes']
        probe_points.append((M[steps], peak))
        probe_measurements.append(dict(steps=steps, pencil_M=M[steps], main_fit_peak_bytes=peak,
                                       path=_public_input('n3-long-prediction-input-1') + str(path.relative_to(BASE.parent)),
                                       field='late.fit.peak_rss_bytes', sha256=digest(path)))
        receipts.append(dict(path=probe_measurements[-1]['path'], sha256=digest(path)))
    probe_a, probe_c, _ = fit(probe_points)
    probe_check = dict(measurements=probe_measurements, fit_a_bytes=probe_a, fit_c_bytes=probe_c,
                       pencil_M=M_LONG, predicted_peak_bytes=int(probe_a + probe_c * M_LONG**2),
                       admission_basis=False)
    for row in rows:
        item = arms[row['arm']]
        item['main_fit_predicted_peak_bytes'] = main_fit_prediction(item)
        print(f"{row['arm']:24s} main {item['main_fit_predicted_peak_bytes'] / 2**30:.6f} GiB  "
              f"whole {item['predicted_peak_bytes'] / 2**30:.6f} GiB")
    OUT.write_text(json.dumps(dict(
        arms=arms, limit_bytes=LIMIT, probe_receipts=receipts, main_fit_probe_check=probe_check,
        computation=("default-threshold arms: least squares peak_host_bytes = a + c*M**2 over each arm's own rungs "
                     "at decimation [7, 3], M 108-863 (noise_80_seed0 uses the two separate-process probe receipts); "
                     "whole-process predicted_peak_bytes = a + c*2183**2; main_fit_predicted_peak_bytes = "
                     "a + c*2183**2/2.25. Matched arms: whole-process envelope = peak_host_bytes(55156) * "
                     "(2183/863)**2; main-fit = predicted_peak_bytes/2.25. The check window is 1.5 times the main "
                     "window, hence the quadratic ratio 2.25. Integer bytes truncate each prediction. "
                     "Independent check only, never admission: measured main-fit peaks in stages.json at "
                     "late.fit.peak_rss_bytes are 4799463424 and 15624298496 bytes at M=423 and 863; "
                     "their fitted a + c*M**2 at M=2183 is recorded in main_fit_probe_check. "
                     "The receipts carry whole-process ru_maxrss_bytes, not main-fit peaks.")), indent=1) + '\n')


if __name__ == '__main__':
    predict(Path(sys.argv[1]), Path(sys.argv[2]))
