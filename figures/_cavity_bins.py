"""Read the cavity frequency grid fixed before the finite-duration comparisons."""
import json
from pathlib import Path
import numpy as np


def resonance_index(board, indices):
    data = Path(__file__).resolve().parents[1] / 'data'
    spec = json.loads((data / f'cavity_bins_{board}.json').read_text())
    parts = [5.5e9 + 20e6 * np.arange(251)]
    parts.extend(m['f_hz'] + np.linspace(-5, 5, 61) * m['halfwidth_hz'] for m in spec['modes'])
    frequencies = np.unique(np.concatenate(parts))
    frequencies = frequencies[(frequencies >= 5.5e9) & (frequencies <= 10.5e9)]
    assert len(frequencies) == spec['count']
    resonance = min(spec['modes'], key=lambda m: abs(m['f_hz'] - 6.08e9))['f_hz']
    selected = int(np.argmin(abs(frequencies[np.asarray(indices)] - resonance)))
    assert selected == (30 if board == 1 else 29)
    assert indices[selected] == 60
    return selected
