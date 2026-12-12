"""Show the stored band curves beside the uncompleted intermediate record.

All 434 physical-frequency samples are compared with the full-record reference.
Panel a spans the top; panel b separates signed magnitude and phase errors;
panels c/d show sensitivity magnitude and band-normalized sensitivity error.
P+F is red, P blue and the uncompleted record grey; stored completions are used.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['fig-b1pf-band-input-1'])
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from recompute_b1pf import PARAMETERS, clean, producer, reference_dft

LABELS = {'reference': 'full record (16/α, plain DFT)',
          'P+F': '26 ns + pole completion (ports + 3 probes)',
          'P': '26 ns + pole completion (ports only)',
          'no_completion': '26 ns record, no completion'}
STYLES = {'reference': dict(color='black', ls='-', lw=1.1),
          'P+F': dict(color='red', ls='--', lw=1.0, marker='o', ms=2, markevery=29),
          'P': dict(color='blue', ls=':', lw=1.0),
          'no_completion': dict(color='#757575', ls='-.', lw=.8)}


def complex_array(value):
    """Decode the writer's nested real/imaginary objects."""
    if isinstance(value, dict):
        return complex(value['real'], value['imag'])
    return np.array([complex_array(v) for v in value])


def response_errors(s, reference):
    """Return signed magnitude-ratio dB and principal phase-ratio degrees."""
    ratio = np.asarray(s) / np.asarray(reference)
    return 20 * np.log10(abs(ratio)), np.degrees(np.angle(ratio))


def gradient_error_percent(g, reference):
    """Normalize each parameter by its largest reference magnitude over bins."""
    reference = np.asarray(reference)
    return 100 * abs(np.asarray(g) - reference) / np.max(abs(reference), axis=-1, keepdims=True)


def point(values, frequencies, index=None):
    """Retain the original zero-based bin and signed value at a marked point."""
    index = int(np.argmax(abs(values))) if index is None else int(index)
    return dict(bin_index=index, frequency_hz=float(frequencies[index]), value=float(values[index]))


def compute(args):
    """Check hashes, decode stored completions, and DFT only the short record."""
    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=args.inputs, check=True)
    stored = json.loads(args.stored.read_text())
    f = np.asarray(stored['per_bin']['frequency_hz'])
    folder = args.inputs / 'board_2'
    np.testing.assert_array_equal(f, np.loadtxt(folder / 'bins_hz.txt'))
    if f.shape != (434,):
        raise ValueError('Expected all 434 frozen bins')
    sr = complex_array(stored['per_bin']['reference_s'])
    gr = complex_array(stored['per_bin']['reference_gradients'])
    curves = {}
    checks = {}
    for name in ('P+F', 'P'):
        method = stored['methods'][name]
        s, g = complex_array(method['s']), complex_array(method['gradients'])
        db, deg = response_errors(s, sr)
        percent = gradient_error_percent(g, gr)
        curves[name] = dict(s=s, gradients=g, magnitude_error_db=db,
                            phase_error_deg=deg, gradient_error_percent=percent)
        values = dict(magnitude_db=point(db, f), phase_deg=point(deg, f),
                      **{p: point(percent[j] / 100, f) for j, p in enumerate(PARAMETERS)})
        for key, measured in values.items():
            expected = method['reductions']['all'][key]
            difference = abs(abs(measured['value']) / expected['value'] - 1)
            if difference > 1e-6 or measured['bin_index'] != expected['bin_index']:
                raise ValueError(f'Stored reduction mismatch: {name} {key}: {measured} vs {expected}')
            checks[name + ' ' + key] = dict(relative_difference=difference, passed=True)
        tm = stored['TM110_bin_index']
        for j, p in enumerate(PARAMETERS):
            difference = abs(percent[j, tm] / 100 / method['TM110']['gradient_band_relative'][j] - 1)
            if difference > 1e-6:
                raise ValueError(f'Stored TM110 mismatch: {name} {p}')
            checks[name + ' TM110 ' + p] = dict(relative_difference=difference, passed=True)
    with producer(args.producer_archive):
        with np.load(folder / 'record_27578.npz') as z:
            if z['y'].shape != (27578, 5):
                raise ValueError('Unexpected short-record shape')
            dt = json.loads((folder / 'plan.json').read_text())['dt']
            s, g = reference_dft(z['y'], [z['dy0'], z['dy1']], dt, f)
    db, deg = response_errors(s, sr)
    curves['no_completion'] = dict(s=s, gradients=g, magnitude_error_db=db,
                                   phase_error_deg=deg, gradient_error_percent=gradient_error_percent(g, gr))
    for curve in curves.values():
        curve['magnitude_db'] = 20 * np.log10(abs(curve['s']))
        curve['gradient_magnitude'] = abs(curve['gradients'])
    pf = curves['P+F']
    marked = dict(magnitude_db=point(pf['magnitude_error_db'], f),
                  phase_deg=point(pf['phase_error_deg'], f),
                  ln_eps_r_percent=point(pf['gradient_error_percent'][0], f),
                  TM110_ln_eps_r_percent=point(pf['gradient_error_percent'][0], f, tm))
    raw = curves['no_completion']
    maxima = dict(magnitude_db=point(raw['magnitude_error_db'], f),
                  phase_deg=point(raw['phase_error_deg'], f),
                  **{p + '_percent': point(raw['gradient_error_percent'][j], f)
                     for j, p in enumerate(PARAMETERS)})
    return dict(frequency_hz=f, reference=dict(s=sr, gradients=gr, magnitude_db=20*np.log10(abs(sr)),
                gradient_magnitude=abs(gr)), curves=curves, marked_points=marked,
                no_completion_maxima=maxima, reduction_checks=checks, parameters=PARAMETERS,
                gradient_error_formula='100*abs(g-g_ref)/max_bins(abs(g_ref)), separately per parameter',
                stated_bound_percent=.83, labels=LABELS,
                provenance=dict(stored_sha256=hashlib.sha256(args.stored.read_bytes()).hexdigest(),
                    input_manifest_sha256=hashlib.sha256((args.inputs/'SHA256SUMS').read_bytes()).hexdigest(),
                    producer_archive_sha256=hashlib.sha256(args.producer_archive.read_bytes()).hexdigest()))


def render(data, output):
    """Draw every bin without smoothing; mark the four specified P+F points."""
    from ieee_style import use_pubstyle, DCOL_W
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    use_pubstyle()
    fig = plt.figure(figsize=(DCOL_W, 9.1), layout='constrained')
    grid = fig.add_gridspec(3, 2, height_ratios=[1, .85, 1])
    a = fig.add_subplot(grid[0, :])
    bm, bp = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    c, d = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    x = data['frequency_hz'] / 1e9
    for name, curve in [('reference', data['reference']), *data['curves'].items()]:
        style = STYLES[name]
        a.plot(x, curve['magnitude_db'], label=LABELS[name], **style)
        c.plot(x, curve['gradient_magnitude'][0], **style)
        if name == 'reference':
            continue
        bm.plot(x, curve['magnitude_error_db'], **style)
        bp.plot(x, curve['phase_error_deg'], **style)
        for j in range(2):
            ds = {k: v for k, v in style.items() if k != 'ls'}
            d.plot(x, curve['gradient_error_percent'][j], ls='-' if j == 0 else '--', **ds)
    a.legend(loc='lower left', fontsize=8)
    a.set_ylabel(r'$|S_{11}|$ (dB)')
    bm.set_ylabel(r'$20\log_{10}|S_x/S_{ref}|$ (dB)')
    bp.set_ylabel(r'$\arg(S_x/S_{ref})$ (deg)')
    bm.set_yscale('symlog', linthresh=.02)
    bp.set_yscale('symlog', linthresh=.07)
    for ax in (bm, bp):
        ax.axhline(0, color='#757575', lw=.5)
    c.set(yscale='log', ylabel=r'$|\partial S_{11}/\partial\ln\epsilon_r|$')
    d.set(yscale='log', ylabel='Sensitivity error (% of band max.)')
    d.axhline(data['stated_bound_percent'], color='#757575', lw=.7, ls=':')
    d.text(.98, data['stated_bound_percent'], 'stated bound: 0.83 %', transform=d.get_yaxis_transform(),
           ha='right', va='bottom', fontsize=8)
    d.legend(handles=[Line2D([], [], color='black', ls=style, label=label)
                     for style, label in [('-', r'$\ln\epsilon_r$'), ('--', r'$\ln\sigma$')]],
             loc='upper right', fontsize=8)
    for ax, key, unit, offset in [(bm, 'magnitude_db', 'dB', (-8, 24)),
                                 (bp, 'phase_deg', '°', (-8, -34)),
                                 (d, 'ln_eps_r_percent', '%', (-8, -30)),
                                 (d, 'TM110_ln_eps_r_percent', '%', (12, 22))]:
        p = data['marked_points'][key]
        px, py = p['frequency_hz']/1e9, p['value']
        ax.plot(px, py, 'o', color='red', ms=4, mfc='white', zorder=8)
        label = 'TM110: ' if key.startswith('TM110') else 'max: '
        ax.annotate(label + f'{abs(py):.4g} {unit}', (px, py), xytext=offset,
                    textcoords='offset points', ha='left' if offset[0] > 0 else 'right',
                    fontsize=8, arrowprops=dict(arrowstyle='-', color='black', lw=.6),
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1))
    for ax, tag in [(a, '(a)'), (bm, '(b) magnitude'), (bp, '(b) phase'), (c, '(c)'), (d, '(d)')]:
        ax.text(.015, .97, tag, transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1))
        ax.set_xlabel('Frequency (GHz)')
        ax.set_xlim(x[0], x[-1])
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    """Produce the PNG and the full plotted-array JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path(_public_input('fig-b1pf-band-input-1')))
    parser.add_argument('--stored', type=Path, default=Path(__file__).with_name('recompute_b1pf.json'))
    parser.add_argument('--producer-archive', type=Path, default=Path('producer.tar'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.png'))
    args = parser.parse_args()
    data = compute(args)
    render(data, args.output)
    args.output.with_suffix('.json').write_text(json.dumps(clean(data), indent=2, allow_nan=False)+'\n')
    print(json.dumps(clean({k: data[k] for k in ('marked_points', 'no_completion_maxima', 'reduction_checks')}), indent=2))


if __name__ == '__main__':
    main()
