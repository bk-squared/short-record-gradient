"""Complete each of the three Meep traces at the stored and intermediate times."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runs', type=Path, default=Path('runs'))
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'meep_2d'))
import round6_common as r6

S = args.runs
args.output.parent.mkdir(parents=True, exist_ok=True)
stream = args.output.open('w', newline='')
out = csv.writer(stream)
out.writerow('q_d,T_ns,T_over_tau,stored_time,gradient_error,stored_gradient_error,value_error,poles,failure'.split(','))
for q in (300, 1000, 3000):
    d = S / ('meep-new' if q == 3000 else 'meep-old')
    b = next(x for x in json.loads((d / 'completion_references.json').read_text())['boards'] if x['q_d'] == q)
    stored = {float(r['T_s']): float(r['completed_gradient_error']) for r in csv.DictReader(open(d / 'completion.csv')) if int(float(r['q_d'])) == q}
    if q == 3000:
        p = np.load(S / 'meep-new/reference_h3e-05.npz')
        tr = [np.load(S / 'meep-stage5/q3000_reference_traces.npz')['trace'], p['trace_plus'], p['trace_minus']]
    else:
        p = np.load(S / f'meep-stage4/q{q}_reference_modes.npz')
        tr = [p[k] for k in ('trace', 'trace_plus', 'trace_minus')]
    f, tau, h = b['frequency_hz'], b['tau_s'], b['h']
    ref = [r6.trace_spectrum(t, f) for t in tr]
    gref = (ref[1] - ref[2]) / (2 * h)
    floor = min(b['reference']['T_floor_s'], *stored)
    worst = 0
    for T in sorted(set(np.linspace(floor, tau, 45)) | set(stored)):
        try:
            v = [r6.complete_trace(t, f, T) for t in tr]
            g = (v[1][0] - v[2][0]) / (2 * h)
            row = [abs(g - gref) / abs(gref), stored.get(T, ''), abs(v[0][0] - ref[0]) / abs(ref[0]), v[0][2]['poles'], '']
            worst = max(worst, row[0])
        except Exception as e:
            row = ['', stored.get(T, ''), '', '', repr(e)[:200]]
        out.writerow([q, T * 1e9, T / tau, T in stored, *row])
        if T in stored:
            print('control', q, f'{T*1e9:.2f} ns', row[0], stored[T], flush=True)
    print(q, f'from {floor*1e9:.2f} to {tau*1e9:.1f} ns, largest sensitivity error {worst:.3g}', flush=True)
stream.close()
