"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from n10_arm import atomic_json, mark, record_partial_blocks
from n10_arm_b_reidentify import run_child


def compare(alpha, frequency, stored):
    """Simulation input or post-processing routine."""
    differences = {name: float(abs(value / stored[name] - 1))
                   for name, value in (('alpha_win', alpha), ('f_win', frequency))}
    return dict(relative=differences, bar=1e-9,
                drawn=all(value <= 1e-9 for value in differences.values()))


def block_rms(values):
    """Drop the partial block and return RMS for consecutive 1000 samples."""
    values = np.asarray(values)
    count = len(values) // 1000
    return np.sqrt(np.mean(np.abs(values[:count * 1000].reshape(count, 1000)) ** 2, axis=1))


def conjugate_partner(s, index):
    """Return the nearest conjugate pole index and distance; reject self-pairing."""
    distances = np.abs(np.asarray(s) - np.conj(s[index]))
    partner = int(np.argmin(distances))
    if partner == index:
        raise ValueError('nearest conjugate pole is itself')
    return partner, float(distances[partner])


def pole_term(model, poles, channel, indices, alpha=None):
    """Sum the residue terms of the given poles at the model's own reference sample."""
    total = 0
    for pole in np.atleast_1d(poles):
        s = model.s[pole] if alpha is None else -alpha + 1j * model.s[pole].imag
        total = total + model.c[pole, channel] * np.exp(s * (np.asarray(indices) - model.n_ref) * model.dt)
    return total


def series(model, y, low, high, pole, channel, alpha):
    """Predict in bounded chunks and reduce only complete sample blocks."""
    names = ('record', 'prediction', 'residual', 'tm110', 'expectation')
    result = {name: [] for name in names}
    result['time_s'] = []
    capacity = (2**27 - 1) // max(len(model.s), model.c.shape[1], 1)
    if capacity < 1000:
        raise ValueError('model too large for one bounded RMS block')
    chunk = min(64000, capacity // 1000 * 1000)
    stop = low + (high - low) // 1000 * 1000
    for start in range(low, stop, chunk):
        indices = np.arange(start, min(start + chunk, stop))
        prediction = model.predict(indices)[:, channel]
        record = y[indices, channel]
        values = (record, prediction, record - prediction,
                  pole_term(model, pole, channel, indices),
                  pole_term(model, pole, channel, indices, alpha))
        for name, value in zip(names, values):
            result[name].extend(block_rms(value).tolist())
        centres = indices.reshape(-1, 1000).mean(axis=1) * model.dt
        result['time_s'].extend(centres.tolist())
    return result


def child(args):
    """Repeat identify_child route B without changing any identification behavior."""
    started = time.monotonic()
    import rfx
    import rfx.ringdown as rd
    from comparator import track_poles
    from n10_identify import CURRENT, FREQ_MAX, require_partial, partial_only, set_identify_memory_bound
    from n10_prelim import port_signals
    from n10_scene import build
    marker = Path(rfx.__file__).resolve().parent.parent / 'N10_RFX_SHA'
    if not marker.read_text().strip().startswith(CURRENT):
        raise ValueError('wrong identification tree')
    with np.load(args.figure_record, allow_pickle=False) as record:
        raw, dt = record['raw'], float(record['dt'])
    scene = build('0p25')
    if dt != scene[1]['dt_s'] or raw.dtype != np.float32:
        raise ValueError('record clock or dtype differs')
    y = port_signals(raw, scene)
    low, high = (len(raw) + 1) // 2, len(raw)
    seed = json.loads(args.prelim.read_text())['windows']['primary']
    set_identify_memory_bound()
    _, nd = rd._identification_plan(high - low, dt, FREQ_MAX, 4)
    with record_partial_blocks() as blocks, partial_only():
        require_partial((nd, 4), high - low)
        model = rd._identify(y, dt, low, high, freq_max=FREQ_MAX, svd='partial')
    indices, tracking = track_poles(np.array([-seed['alpha_per_s'] + 2j*np.pi*seed['f_hz']]), model.s)
    pole_index = int(indices[0])
    pole = complex(model.s[pole_index])
    frequency, alpha = pole.imag / (2*np.pi), -pole.real
    if not 5e9 < frequency < 7.5e9 or alpha <= 0:
        raise RuntimeError('no passive TM110 near anchor')
    comparator = compare(alpha, frequency, json.loads(args.stored.read_text()))
    readout = json.loads(args.readout.read_text())
    row, = [row for row in readout['rows'] if row['iteration'] == args.iteration]
    if row['status'] != 'identified' or not np.isfinite(row['alpha_per_s']) or row['alpha_per_s'] <= 0:
        raise ValueError('positive finite identified readout alpha required')
    reference = row['alpha_per_s']
    result = dict(iteration=args.iteration, drawn=comparator['drawn'], comparator=comparator,
                  alpha_win=alpha, f_win=frequency, alpha_16tau=reference,
                  r_win=abs(alpha / reference - 1), rank=model.rank,
                  n_window=model.n_window, n_decimated=model.n_decimated,
                  model_poles=len(model.s), singular_values=model.singular_values[:64].tolist(),
                  window_steps=[low, high], tracking=tracking, rfx_commit=marker.read_text().strip(),
                  identify_memory_bound_bytes=rd.IDENTIFY_MEMORY_BOUND_BYTES, **blocks)
    if result['drawn']:
        channel = int(np.argmax(np.abs(model.c[pole_index])))
        partner, distance = conjugate_partner(model.s, pole_index)
        result.update(tm110_index=pole_index, tm110_partner_index=partner,
                      partner_distance=distance, channel=channel,
                      residue_row=[[float(z.real), float(z.imag)] for z in model.c[pole_index]],
                      series=series(model, y, low, high, (pole_index, partner), channel, reference))
    result.update(wall_s=time.monotonic() - started,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                  (1 if sys.platform == 'darwin' else 1024))
    atomic_json(args.figure_result, result)


def coordinate(arm, out, prelim, readout, stored_dir, iterations, runner=run_child):
    """Resume parseable records and checkpoint each sequential fresh process."""
    out.mkdir(parents=True, exist_ok=True)
    new_tree = Path(os.environ['N10_CURRENT_TREE'])
    old_tree = Path(os.environ['N10_OLD_TREE'])
    paths = [str(new_tree)] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                              if p and p not in (str(old_tree), str(new_tree))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), JAX_PLATFORMS='cpu')
    rows = []
    for k in iterations:
        result = out / f'figure_B_{k:03d}.json'
        log = result.with_suffix('.log')
        try:
            value = json.loads(result.read_text())
        except (OSError, ValueError):
            command = [sys.executable, '-u', str(Path(__file__).resolve()),
                       '--figure-record', str(arm / f'gradient_B_{k:03d}.npz'),
                       '--figure-result', str(result), '--prelim', str(prelim),
                       '--readout', str(readout), '--stored', str(stored_dir / f'identify_B_{k:03d}.json'),
                       '--iteration', str(k)]
            status = runner(command, env, log)
            try:
                if status:
                    lines = log.read_text().splitlines()
                    raise RuntimeError(next((line for line in reversed(lines) if line.strip()), f'child exit {status}'))
                value = json.loads(result.read_text())
            except (OSError, ValueError, RuntimeError) as exc:
                value = dict(iteration=k, status='not identified', identification_error=str(exc))
        rows.append(value)
        atomic_json(out / 'summary.json', dict(rows=rows))
        mark('CHECKPOINT_MARK', int(time.time()))
    return rows


def main():
    """Dispatch the isolated identifier or the two-record coordinator."""
    parser = argparse.ArgumentParser()
    for name in ('figure-record', 'figure-result', 'prelim', 'readout', 'stored', 'arm', 'out', 'stored-dir'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--iteration', type=int, choices=(10, 70))
    parser.add_argument('--iterations', type=int, nargs='+', choices=(10, 70), default=(10, 70))
    args = parser.parse_args()
    required = ('figure_result', 'prelim', 'readout', 'stored', 'iteration') if args.figure_record else ('arm', 'out', 'prelim', 'readout', 'stored_dir')
    if any(getattr(args, name) is None for name in required):
        parser.error('missing required mode arguments')
    if args.figure_record:
        child(args)
    else:
        rows = coordinate(args.arm, args.out, args.prelim, args.readout, args.stored_dir, args.iterations)
        if any(row.get('status') == 'not identified' for row in rows):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
