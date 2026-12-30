"""Render response letter Fig. R1 from reduced numerical data."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
PAIRS = ('over', 'under', 'half', 'double')
ARMS = tuple(f'{arm}_{pair}' for arm in ('a1', 'b') for pair in PAIRS)
OPTIMA = (2.5719204770715587, 1.3340143222034984)
COLORS = ('#b24c35', '#287a92', '#8a6198', '#4b8150')


def read_csv(path):
    """Read stored values without coercing Boolean strings."""
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def objective(centre, delta, duration):
    """Evaluate the two-mode objective with bins shifted by the design center in half-widths."""
    centre, delta = np.broadcast_arrays(centre, delta)
    omega = np.array([0., 1., -1.]) - centre[..., None]
    response = np.zeros_like(omega, dtype=complex)
    for sign in (1, -1):
        denominator = 1 + 1j * (omega - sign * delta[..., None])
        response += sign * (-np.expm1(-denominator * duration)) / denominator
    return -np.log(np.abs(response) ** 2).sum(axis=-1)


def ring_pair(table):
    """Choose the pair with the largest absolute signed shift residual."""
    return max((row for row in table if row['pair'] in PAIRS and row['arm'].startswith('a1_')),
               key=lambda row: abs(row['shift_minus_1p238']))


def build_figure(paths, table):
    """Build the four declared panels from stored paths and endpoints."""
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8,
                         'mathtext.fontset': 'dejavuserif', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.4), gridspec_kw={'width_ratios': (1.7, 1)})
    fig.subplots_adjust(left=.085, right=.975, bottom=.19, top=.95, wspace=.48, hspace=.44)
    levels = np.geomspace(.01, 30, 13)
    cmap = LinearSegmentedColormap.from_list('greyblue', ['#fafbfc', '#e5ebef', '#b4c5d2', '#7996ad'])
    ranked = ring_pair(table)
    by_arm = {row['arm']: row for row in table}
    for panel, (prefix, duration, optimum, group) in enumerate(zip(('a1', 'b'), (1, 6.6), OPTIMA, ('A1', 'B'))):
        ax, ends = axes[panel]
        c, d = np.meshgrid(np.linspace(-2.6, 2.6, 241), np.linspace(.3, 3.45, 241))
        values = objective(c, d, duration)
        values -= values.min()
        ax.contourf(c, d, values, levels=levels, cmap=cmap, norm=LogNorm(.01, 30), extend='both')
        ax.contour(c, d, values, levels=levels, colors='#8595a1', linewidths=.22, alpha=.55)
        ends.plot(0, optimum, '*', mfc='none', mec='k', ms=9, mew=.8, zorder=2)
        submitted_end = by_arm[f'submitted_{group}']
        ends.plot(submitted_end['end_centre_halfwidths'], submitted_end['end_delta_over_alpha'],
                  's', mfc='none', mec='k', ms=5, mew=.8, zorder=3)
        ends.annotate('closed form', (0, optimum),
                      xytext=(-.09, optimum + .029), fontsize=7,
                      arrowprops={'arrowstyle': '-', 'lw': .5})
        ends.annotate('submitted', (submitted_end['end_centre_halfwidths'], submitted_end['end_delta_over_alpha']),
                      xytext=(-.09, optimum - .031), fontsize=7,
                      arrowprops={'arrowstyle': '-', 'lw': .5})
        for pair, color in zip(PAIRS, COLORS):
            name = f'{prefix}_{pair}'
            rows, end = paths[name], by_arm[name]
            x = [2 * float(row['centre_minus_fc_linewidths']) for row in rows]
            y = [float(row['delta_over_alpha']) for row in rows]
            ax.plot(x, y, '.-', color=color, lw=.65, ms=1.7, gid=f'path:{name}')
            if pair in ('over', 'under'):
                ax.plot(x[0], y[0], '^', mfc='white', mec=color, ms=4, zorder=5)
                ax.annotate('start', (x[0], y[0]), xytext=(6 if pair == 'under' else -8, 8),
                            ha='left' if pair == 'under' else 'right',
                            textcoords='offset points', fontsize=6)
            ax.plot(end['end_centre_halfwidths'], end['end_delta_over_alpha'], 'o', color=color, ms=3.5)
            ends.plot(end['end_centre_halfwidths'], end['end_delta_over_alpha'], 'o',
                      mfc=color, mec='k', mew=.4, ms=5 if panel == 0 else 4, zorder=4)
        submitted = paths[f'submitted_{group}']
        ax.plot([2 * float(row['centre_minus_fc_linewidths']) for row in submitted],
                [float(row['delta_over_alpha']) for row in submitted], 'k--', lw=.7)
        shared = submitted[0]
        shared_xy = (2 * float(shared['centre_minus_fc_linewidths']), float(shared['delta_over_alpha']))
        ax.plot(*shared_xy, '^', mfc='white', mec='k', ms=4, zorder=6)
        ax.annotate('start (submitted; step limit ×0.5, ×2)', shared_xy,
                    xytext=(.04, .11), textcoords='axes fraction', fontsize=6,
                    arrowprops={'arrowstyle': '-', 'lw': .5})
        ax.plot(submitted_end['end_centre_halfwidths'], submitted_end['end_delta_over_alpha'], 'ks', ms=3)
        ax.plot(0, optimum, 'k*', ms=6)
        ring = by_arm[f'{prefix}_{ranked["pair"]}']
        ends.plot(ring['end_centre_halfwidths'], ring['end_delta_over_alpha'], 'o',
                  mfc='none', mec=COLORS[PAIRS.index(ranked['pair'])], ms=10, mew=.8, zorder=5)
        ends.set(xlim=(-.1, .1), ylim=(optimum - .04, optimum + .04), xticks=(-.1, 0, .1),
                 xlabel='center offset (half-widths)', ylabel=r'split $\delta/\bar\alpha$')
        if panel == 0:
            ends.text(.97, .05, rf'ringed: shift ${1.238 + ranked["shift_minus_1p238"]:.3f}\bar\alpha$',
                      transform=ends.transAxes, fontsize=7, va='bottom', ha='right',
                      color=COLORS[PAIRS.index(ranked['pair'])])
        ax.set(xlim=(-2.6, 2.6), ylim=(.3, 3.45), xlabel=r'center offset from $f_c$ (half-widths)',
               ylabel=r'split $\delta/\bar\alpha$')
        for col, target in enumerate((ax, ends)):
            target.text(0, 1.04, rf'({"abcd"[2 * panel + col]}) {"paths" if col == 0 else "ends"}, $\bar\alpha T = {duration:g}$',
                        transform=target.transAxes)
    handles = [Line2D([], [], color=color, marker='.', lw=.7, label=label) for color, label in zip(
        COLORS, ('start over-coupled', 'start under-coupled', 'step limit ×0.5', 'step limit ×2'))]
    handles += [Line2D([], [], color='k', ls='--', marker='s', ms=3, label='submitted'),
                Line2D([], [], color='0.4', ls='', marker='o', ms=3.5,
                       label='mean of last 10 (80 or 120)'),
                Line2D([], [], color='k', ls='', marker='*', mfc='none', ms=9, label='closed-form optimum')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=7, frameon=False,
               columnspacing=1, handlelength=1.5, bbox_to_anchor=(.5, .015))
    return fig


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "out")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2] / "data" / "letter" / 'r1'

    table = read_csv(root / "ends.csv")
    paths = {}
    for row in table:
        for k in ("end_centre_halfwidths", "end_delta_over_alpha", "shift_minus_1p238"):
            if row[k]:
                row[k] = float(row[k])
        name = row["arm"]
        paths[name] = read_csv(root / (name + ".csv"))
        last = 120 if name in ("a1_half", "b_over", "b_under", "b_half") else 80
        if int(paths[name][-1]["iteration"]) != last:
            raise ValueError(f"{name} must end at iteration {last}")
    fig = build_figure(paths, table)

    for suffix in ("png", "pdf"):
        fig.savefig(args.out / f"R1.{suffix}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
