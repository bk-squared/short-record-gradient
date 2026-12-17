"""Plot stored TM110 curves: python fig_three_mesh.py <png>; write a JSON sidecar."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['fig-three-mesh-input-1', 'mesh-record-1', 'mesh-record-2', 'mesh-record-3'])

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

INPUT_ROOT = Path(_public_input('fig-three-mesh-input-1'))
INPUTS = (
    ('0.5 mm', _public_input('mesh-record-1')),
    ('0.25 mm', _public_input('mesh-record-2')),
    ('0.125 mm', _public_input('mesh-record-3')),
)
COLOURS = ('tab:blue', 'tab:orange', 'tab:green')
MARKERS = ('o', 's', '^')


def read_meshes(root=INPUT_ROOT):
    """Read only the three stored analyses and retain their TM110 samples and poles."""
    meshes = []
    for label, folder in INPUTS:
        path = Path(root) / folder / 'analysis.json'
        data = json.loads(path.read_text())
        rows = [dict(x=p['x'], x_n=p['x_n'], error=p['TM110']['error'],
                     estimate=p['estimate'], rho=p['TM110']['rho']) for p in data['curve']]
        meshes.append(dict(mesh=label, input_path=str(path), rows=rows,
                           mode=data['modes']['TM110']))
    return meshes


def summarize(meshes):
    """Summarize inclusive requested alpha*T 1–5; use stored rho, with first ties kept."""
    table = []
    judged = []
    for mesh in meshes:
        rows = [r for r in mesh['rows'] if 1 <= r['x'] <= 5]
        if not rows:
            raise ValueError('no samples in alpha*T 1–5')
        judged.append({r['x']: r['rho'] for r in rows})
        mode = mesh['mode']
        table.append(dict(mesh=mesh['mesh'], frequency_ghz=mode['frequency_hz'] / 1e9,
                          alpha_1e6_per_s=mode['alpha_per_s'] / 1e6, Q_L=mode['Q_L'],
                          rho_min=min(r['rho'] for r in rows),
                          rho_max=max(r['rho'] for r in rows)))
    if any(set(curve) != set(judged[0]) for curve in judged):
        raise ValueError('meshes must have the same judged x samples')
    spreads = [dict(x=x, spread=max(c[x] for c in judged) - min(c[x] for c in judged))
               for x in sorted(judged[0])]
    marked = max((dict(mesh=m['mesh'], x=r['x'], rho=r['rho'])
                  for m in meshes for r in m['rows'] if 1 <= r['x'] <= 5),
                 key=lambda p: abs(p['rho'] - 1))
    return dict(table=table, largest_spread=max(spreads, key=lambda p: p['spread']),
                marked_point=marked)


def draw_three_mesh(png):
    """Save both panels, the pole/range table, and all plotted samples without refitting."""
    meshes = read_meshes()
    report = dict(meshes=meshes, **summarize(meshes))
    fig = plt.figure(figsize=(12, 6.8), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(4, 1.45))
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1])
    table_ax = fig.add_subplot(grid[1, :])
    table_ax.set_axis_off()
    right.fill_between([1, 5], .96, 1.04, color='tab:blue', alpha=.09,
                       label=r'bar, $\alpha T$ 1–5')
    right.axvspan(5, 8, color='0.93', label='no bar')
    right.axhline(1, color='0.35', lw=.7)
    for mesh, colour, marker in zip(meshes, COLOURS, MARKERS):
        rows = mesh['rows']
        x = [r['x'] for r in rows]
        for ax, key in ((left, 'error'), (right, 'rho')):
            ax.plot(x, [r[key] for r in rows], color=colour, marker=marker,
                    markersize=3.5, lw=1, label=mesh['mesh'])
    rows = meshes[0]['rows']
    left.plot([r['x'] for r in rows], [r['estimate'] for r in rows],
              'k--', lw=1.3, label=r'$(1+\alpha T)e^{-\alpha T}$', zorder=5)
    left.set_yscale('log')
    left.set_ylabel(r'TM110 sensitivity error $\varepsilon_g$ (dimensionless)')
    right.set_ylabel(r'$\rho = \varepsilon_g/[(1+\alpha T)e^{-\alpha T}]$ (dimensionless)')
    values = [.96, 1.04] + [r['rho'] for m in meshes for r in m['rows']]
    span = max(values) - min(values)
    right.set_ylim(min(values) - .12 * span, max(values) + .18 * span)
    point = report['marked_point']
    right.plot(point['x'], point['rho'], 'o', ms=10, mfc='none', mec='black', mew=1.2,
               zorder=6)
    right.annotate(f"{point['mesh']}, " + rf"$\alpha T={point['x']:g}$"
                   + '\n' + rf"$\rho={point['rho']:.4f}$",
                   (point['x'], point['rho']), xytext=(.45, .73),
                   textcoords='axes fraction', fontsize=9,
                   arrowprops=dict(arrowstyle='->', lw=.8))
    for ax, letter in ((left, '(a)'), (right, '(b)')):
        ax.set_xlim(1, 8)
        ax.set_xlabel(r'$\alpha T$ (dimensionless)')
        ax.text(.02, .97, letter, transform=ax.transAxes, va='top')
        ax.grid(alpha=.18)
        ax.legend(loc='lower left' if ax is left else 'lower right', fontsize=8)
    cells = [[r['mesh'], f"{r['frequency_ghz']:.7f}", f"{r['alpha_1e6_per_s']:.5f}",
              f"{r['Q_L']:.1f}", f"{r['rho_min']:.4f}–{r['rho_max']:.4f}"]
             for r in report['table']]
    table = table_ax.table(cellText=cells, colLabels=[
        'Mesh', 'f (GHz)', r'$\alpha$ ($10^6$ s$^{-1}$)', r'$Q_L$',
        r'$\rho$ min–max, $\alpha T$ 1–5'], cellLoc='center', bbox=[0, .23, 1, .75])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    spread = report['largest_spread']
    table_ax.text(.5, .04, f"Largest three-mesh spread: {spread['spread']:.4f} at "
                  + rf"$\alpha T={spread['x']:g}$ (1–5)", ha='center', fontsize=10)
    png = Path(png)
    fig.savefig(png, dpi=180)
    plt.close(fig)
    png.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('table', 'largest_spread', 'marked_point')},
                     indent=2))
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", type=Path)
    draw_three_mesh(parser.parse_args().png)
