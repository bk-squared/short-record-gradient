"""Plot stored step-3 curves: python fig_step3_two_mesh.py <png>; save a JSON sidecar."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['fig-step3-two-mesh-input-1', 'mesh-record-1', 'mesh-record-2'])

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

INPUT_ROOT = Path(_public_input('fig-step3-two-mesh-input-1'))
INPUTS = (
    ('0.5 mm', _public_input('mesh-record-1')),
    ('0.25 mm', _public_input('mesh-record-2')),
)
MODES = ('TM210', 'TM120')
COLOURS = ('tab:blue', 'tab:orange')
MARKERS = ('o', 's')
NOT_JUDGED = '0.125 mm: not judged (noise floor 1.4–1.8× the tested level)'


def read_meshes(root=INPUT_ROOT):
    """Read the two named JSON files, retaining each mode's stored samples and Q."""
    modes = {name: [] for name in MODES}
    for label, filename in INPUTS:
        path = Path(root) / 'centre2-step3' / filename
        data = json.loads(path.read_text())
        for name in MODES:
            mode = data['modes'][name]
            rows = [dict(x=p['x'], x_n=p['x_n'], error=p['error'],
                         estimate=(1 + p['x_n']) * math.exp(-p['x_n']), rho=p['rho'])
                    for p in mode['curve']]
            modes[name].append(dict(mesh=label, input_path=str(path), rows=rows,
                                    frequency_hz=mode['curve'][0]['frequency_hz'],
                                    Q_L=mode['identified_Q']))
    return modes


def summarize(meshes):
    """Return inclusive alpha*T 1–5 ranges and absolute two-mesh differences; first ties win."""
    if len(meshes) != 2:
        raise ValueError('exactly two meshes required')
    table = []
    judged = []
    for mesh in meshes:
        rows = [r for r in mesh['rows'] if 1 <= r['x'] <= 5]
        if not rows:
            raise ValueError('no samples in alpha*T 1–5')
        judged.append({r['x']: r['rho'] for r in rows})
        row = dict(mesh=mesh['mesh'], frequency_ghz=mesh['frequency_hz'] / 1e9,
                   Q_L=mesh['Q_L'], rho_min=min(r['rho'] for r in rows),
                   rho_max=max(r['rho'] for r in rows))
        row['text'] = (f"{row['mesh']}: f = {row['frequency_ghz']:.7f} GHz, "
                       f"Q_L = {row['Q_L']:.1f}, "
                       f"ρ = {row['rho_min']:.4f}–{row['rho_max']:.4f} (αT 1–5)")
        table.append(row)
    if set(judged[0]) != set(judged[1]):
        raise ValueError('meshes must have the same judged x samples')
    differences = [dict(x=x, difference=abs(judged[0][x] - judged[1][x]))
                   for x in sorted(judged[0])]
    largest = max(differences, key=lambda p: p['difference'])
    largest['text'] = (f"largest difference {largest['difference']:.4f} "
                       f"at αT {largest['x']:g}")
    return dict(table=table, largest_difference=largest, not_judged=NOT_JUDGED)


def draw_two_mesh(png):
    """Save the specified two-by-two figure and every plotted row, without refitting."""
    modes = read_meshes()
    report = {name: dict(meshes=meshes, **summarize(meshes))
              for name, meshes in modes.items()}
    fig = plt.figure(figsize=(15, 10), layout='constrained')
    grid = fig.add_gridspec(3, 2, height_ratios=(3.3, 3.3, 1.1))
    for column, name in enumerate(MODES):
        upper = fig.add_subplot(grid[0, column])
        lower = fig.add_subplot(grid[1, column])
        text_ax = fig.add_subplot(grid[2, column])
        text_ax.set_axis_off()
        meshes = modes[name]
        summary = report[name]
        lower.fill_between([1, 5], .96, 1.04, color='tab:blue', alpha=.09,
                           label=r'bar, $\alpha T$ 1–5')
        lower.axvspan(5, 8, color='0.93', label='no bar')
        lower.axhline(1, color='0.35', lw=.7)
        for mesh, colour, marker in zip(meshes, COLOURS, MARKERS):
            rows = mesh['rows']
            for ax, key in ((upper, 'error'), (lower, 'rho')):
                ax.plot([r['x'] for r in rows], [r[key] for r in rows],
                        color=colour, marker=marker, markersize=3.5, lw=1,
                        label=mesh['mesh'])
        rows = meshes[0]['rows']
        upper.plot([r['x'] for r in rows], [r['estimate'] for r in rows],
                   'k--', lw=1.3, label=r'$(1+\alpha T)e^{-\alpha T}$', zorder=5)
        upper.set_yscale('log')
        upper.set_ylabel(name + r' sensitivity error $\varepsilon_g$ (dimensionless)')
        lower.set_ylabel(name + r': $\rho = \varepsilon_g/[(1+\alpha T)e^{-\alpha T}]$'
                         + '\n(dimensionless)')
        values = [.96, 1.04] + [r['rho'] for m in meshes for r in m['rows']]
        span = max(values) - min(values)
        lower.set_ylim(min(values) - .12 * span, max(values) + .18 * span)
        largest = summary['largest_difference']
        x = largest['x']
        endpoints = [next(r['rho'] for r in m['rows'] if r['x'] == x) for m in meshes]
        lower.annotate('', xy=(x, min(endpoints)), xytext=(x, max(endpoints)),
                       arrowprops=dict(arrowstyle='|-|', lw=1.2, color='black'), zorder=6)
        lower.annotate(largest['text'], xy=(x, sum(endpoints) / 2),
                       xytext=(.05, .83), textcoords='axes fraction', fontsize=9,
                       arrowprops=dict(arrowstyle='->', lw=.8))
        for ax in (upper, lower):
            ax.set_xlim(1, 8)
            ax.set_xlabel(r'$\alpha T$ (dimensionless)')
            ax.grid(alpha=.18)
            ax.legend(loc='lower left' if ax is upper else 'lower right', fontsize=8)
        for y, text in zip((.85, .52, .19),
                           [summary['not_judged']] + [r['text'] for r in summary['table']]):
            text_ax.text(0, y, text, fontsize=9, va='center')
    png = Path(png)
    fig.savefig(png, dpi=180)
    plt.close(fig)
    png.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({name: {k: v for k, v in summary.items() if k != 'meshes'}
                      for name, summary in report.items()}, indent=2))
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('png', type=Path)
    draw_two_mesh(parser.parse_args().png)
