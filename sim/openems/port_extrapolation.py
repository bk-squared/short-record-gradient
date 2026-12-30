"""Extrapolated S11 of the openEMS cavity from its port voltage and current only, against the full record."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rfx.ringdown import complete_spectra, identify

IMPEDANCE = 50.0
FREQ_MAX = 12e9
DECAY_TIMES = np.round(np.arange(0.200, 1.0005, 0.005), 3)
FIELDS = ('alpha_T', 'T_ns', 'samples', 'poles', 'largest_magnitude_error_db', 'largest_phase_error_deg',
          'largest_direct_magnitude_error_db')


def reflection(spectra):
    return (spectra[:, 0] - IMPEDANCE * spectra[:, 1]) / (spectra[:, 0] + IMPEDANCE * spectra[:, 1])


def errors(value, reference):
    ratio = value / reference
    return float(abs(20 * np.log10(abs(ratio))).max()), float(abs(np.degrees(np.angle(ratio))).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    alpha = json.loads(args.reference.read_text())['alpha_per_s']
    with np.load(args.record) as z:
        times, frequencies = np.column_stack([z['u_time'], z['i_time']]), z['freqs_hz']
        y = np.column_stack([z['voltage'], z['current']])
    frequencies = frequencies[(frequencies >= 5.5e9) & (frequencies <= 10.5e9)]
    dt = float(np.median(np.diff(times[:, 0])))
    stamps = np.exp(-2j * np.pi * frequencies[:, None] * times[0])
    kernel = np.exp(-2j * np.pi * frequencies[:, None] * dt * np.arange(len(y)))
    reference = reflection(dt * (kernel @ y) * stamps)
    rows = []
    for multiple in DECAY_TIMES:
        n = int(round(multiple / alpha / dt))
        model = identify(y[:n], dt, n // 2, n, freq_max=FREQ_MAX, guard=.9, sv_rel=1e-6, unit_tol=1e-6)
        completed = reflection(complete_spectra(y[:n], dt, frequencies, model, n, unit_tol=1e-6) * stamps)
        magnitude, phase = errors(completed, reference)
        direct, _ = errors(reflection(dt * (kernel[:, :n] @ y[:n]) * stamps), reference)
        rows.append(dict(zip(FIELDS, (repr(float(multiple)), repr(n * dt * 1e9), n, len(model.s),
                                      repr(magnitude), repr(phase), repr(direct)))))
        print(f'{multiple:.3f}/alpha: {len(model.s)} poles, {magnitude:.5f} dB, {phase:.4f} deg; direct {direct:.2f} dB',
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
