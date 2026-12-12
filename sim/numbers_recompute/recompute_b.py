"""Recompute B arithmetic from the staged records; stop at a failed self-check."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['recompute-b-revision-1', 'recompute-b-input-2', 'recompute-b-revision-3'])
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np


EXPECTED_TM110 = 0.005102652795673775
EXPECTED_WITNESS = 7.807839488425002e-05


def band_errors(s, sr, g, gr, mode):
    """Return the four B1 reductions over every supplied frequency bin."""
    s, sr, g, gr = [np.asarray(x, dtype=np.complex128) for x in (s, sr, g, gr)]
    magnitude_db = np.abs(20 * np.log10(np.abs(s / sr)))
    return dict(magnitude_db=float(np.max(magnitude_db)),
                phase_deg=float(np.max(np.abs(np.degrees(np.angle(s / sr))))),
                gradient_band_relative=float(np.max(np.abs(g - gr)) / np.max(np.abs(gr))),
                gradient_TM110_relative=float(abs(g[mode] - gr[mode]) / abs(gr[mode])))


def prefix_dft(y, dt, freqs, ends, chunk=4096):
    """Compute dt sum y[n] exp(-2 pi i f n dt) for each exclusive prefix end."""
    y = np.asarray(y)
    if y.ndim == 1:
        y = y[:, None]
    if any(e < 0 or e > len(y) for e in ends):
        raise ValueError('prefix outside record')
    w = -2 * np.pi * np.asarray(freqs, dtype=np.float64) * float(dt)
    acc = np.zeros((len(w), y.shape[1]), dtype=np.complex128)
    result = {}
    pos = 0
    for end in sorted(set(ends)):
        while pos < end:
            stop = min(pos + chunk, end)
            kernel = np.exp(1j * np.outer(w, np.arange(pos, stop, dtype=np.float64)))
            acc = acc + kernel @ y[pos:stop].astype(np.complex128)
            pos = stop
        result[end] = acc * dt
    return result


def complex_pair(value):
    return [float(value.real), float(value.imag)]


def choose_definition(candidates, target, relative_tolerance=1e-6):
    'Numerical simulation or post-processing.'
    matches = [name for name, value in candidates.items()
               if abs(value / target - 1) <= relative_tolerance]
    if len(matches) > 1:
        raise ValueError('multiple prefix definitions reproduce the target')
    return matches[0] if matches else None


def producer_worker(inputs, archived, output, b2_only=False):
    """Call the pinned producer in isolation, stopping at the first failed check."""
    if b2_only:
        return round18_worker(inputs, archived, output)
    sys.path[:0] = [str(archived / 'validation/research/fdtd_acc'), str(archived)]
    import h_analyse as ha
    import jax
    result = dict(status='running', B1=None, B2=None,
                  producer_revision=_public_input('recompute-b-revision-1'), jax_version=jax.__version__,
                  reimplemented_producer_functions=[])

    def save(status):
        result['status'] = status
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        return 0 if status == 'completed' else 1

    if not b2_only:
        folder = inputs / 'board_2'
        plan = json.loads((folder / 'plan.json').read_text())
        freqs = np.loadtxt(folder / 'bins_hz.txt')
        mode = int(np.argmin(abs(freqs - plan['identification']['selected']['f_hz'])))
        fmode = freqs[mode:mode+1]
        result.update(frequency_bins=len(freqs), TM110_bin_index=mode,
                      TM110_frequency_hz=float(freqs[mode]))
        with np.load(folder / 'reference.npz') as ref, np.load(folder / 'product_27578.npz') as product:
            sr_mode, gr_mode, _ = ha.plain(ref, plan['reference_steps'], plan['dt'], fmode)
            candidates = {name: float(abs(product[name][mode] - gr_mode[0, 0]) / abs(gr_mode[0, 0]))
                          for name in ('g0', 'ge0', 'plain_g0')}
            result['B1_self_check'] = dict(expected=EXPECTED_TM110, relative_tolerance=1e-9,
                                          candidates=candidates, reference_gradient=complex_pair(gr_mode[0, 0]))
            passing = [k for k, v in candidates.items() if abs(v / EXPECTED_TM110 - 1) <= 1e-9]
            if not passing:
                return save('stopped: no product array reproduces B1 TM110 self-check')
            if passing != ['g0']:
                return save('stopped: TM110 matching array conflicts with producer completion selection')
            sr, gr, _ = ha.plain(ref, plan['reference_steps'], plan['dt'], freqs)
            result['B1'] = band_errors(product['s'], sr, product['g0'], gr[0], mode)
            result['B1_per_bin'] = dict(frequency_hz=freqs.tolist(),
                reference_s=[complex_pair(v) for v in sr],
                product_s=[complex_pair(v) for v in product['s']],
                reference_g0=[complex_pair(v) for v in gr[0]],
                product_g0=[complex_pair(v) for v in product['g0']])

    def witness(board):
        folder = inputs / board
        plan = json.loads((folder / 'plan.json').read_text())
        fs = np.loadtxt(folder / 'bins_hz.txt')
        k = int(np.argmin(abs(fs - plan['identification']['selected']['f_hz'])))
        if board == 'board_2':
            summary = json.loads((Path(__file__).parents[1] / 'round18_results/cavity/summary.json').read_text())
            slow = summary['reference']['slowest_tau_s']
            origin = 'round18_results/cavity/summary.json:reference.slowest_tau_s'
        else:
            slow = max(1 / pole['decay_per_s'] for pole in plan['identification']['poles']
                       if pole['decay_per_s'] > 0)
            origin = 'board_1/plan.json:identification.poles[*].decay_per_s (largest inverse positive decay)'
        definitions = dict(plan=(plan['reference_witness_steps'], plan['reference_steps']),
                           identified_slowest_tau=tuple(int(np.floor(m * slow / plan['dt'])) + 1 for m in (12, 16)))
        answer = dict(bin_index=k, frequency_hz=float(fs[k]), slowest_tau_s=slow, tau_source=origin,
                      definitions={})
        with np.load(folder / 'reference.npz') as ref:
            values = {n: ha.plain(ref, n, plan['dt'], fs[k:k+1])[1][:, 0]
                      for n in sorted({n for pair in definitions.values() for n in pair})}
            for name, (n12, n16) in definitions.items():
                answer['definitions'][name] = dict(steps_12=n12, steps_16=n16)
                for j, label in enumerate(('ln_eps_r', 'ln_sigma')):
                    g12, g16 = values[n12][j], values[n16][j]
                    answer['definitions'][name][label] = dict(g12=complex_pair(g12), g16=complex_pair(g16),
                                                             relative=float(abs(g12-g16)/abs(g16)))
            for name, (_, n16) in definitions.items():
                direct = values[n16]
                answer['definitions'][name]['accumulator_vs_g16'] = {
                    label: float(abs(ref[f'accumulator_g{j}'].reshape(-1)[k] - direct[j]) / abs(direct[j]))
                    for j, label in enumerate(('ln_eps_r', 'ln_sigma'))}
        return answer

    board2 = witness('board_2')
    result['B2_self_check_board_2'] = board2
    candidates = {name: value['ln_eps_r']['relative']
                  for name, value in board2['definitions'].items()}
    result['B2_target'] = dict(value=EXPECTED_WITNESS, relative_tolerance=1e-6)
    chosen = choose_definition(candidates, EXPECTED_WITNESS)
    result['B2_chosen_definition'] = chosen
    if chosen is None:
        return save('stopped: neither board 2 prefix definition reproduces required witness')
    result['B2'] = dict(board_2=board2, board_1=witness('board_1'))
    return save('completed')


def round18_prefix_gradients(y, dy, dt, frequency, ends):
    'Numerical simulation or post-processing.'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from s11_analyse import dft, wire
    f = np.array([frequency])
    return {n: wire(*spectra, f, dt)[1][0]
            for n, spectra in dft(y[:, :2], dy[:, :2], dt, f, set(ends)).items()}


def round18_worker(inputs, archived, output):
    'Numerical simulation or post-processing.'
    sys.path[:0] = [str(archived / 'validation/research/fdtd_acc'), str(archived),
                   str(Path(__file__).resolve().parents[1])]
    import h_analyse as ha
    import jax
    from comparator import reference_check
    here = Path(__file__).resolve().parent
    result = dict(status='running', producer='s11_analyse.dft, s11_analyse.wire, comparator.reference_check',
                  numpy_version=np.__version__, jax_version=jax.__version__,
                  previous_h_analyse_path=json.loads((here / 'recompute_b2_h_analyse.json').read_text()),
                  B2={}, B2_target=dict(value=EXPECTED_WITNESS, relative_tolerance=1e-6))

    def save(status):
        result['status'] = status
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        return 0 if status == 'completed' else 1

    for board in ('board_2', 'board_1'):
        folder = inputs / board
        plan = json.loads((folder / 'plan.json').read_text())
        bins = np.loadtxt(folder / 'bins_hz.txt')
        frequency = plan['identification']['selected']['f_hz']
        k = int(np.argmin(abs(bins - frequency)))
        if board == 'board_2':
            summary = json.loads((here.parent / 'round18_results/cavity/summary.json').read_text())
            slow = summary['reference']['slowest_tau_s']
            source = 'round18_results/cavity/summary.json:reference.slowest_tau_s'
        else:
            slow = plan['tau_s']
            source = 'board_1/plan.json:tau_s (round 18 has no board 1 poles)'
        n12, n16 = (int(np.floor(q * slow / plan['dt'])) + 1 for q in (12, 16))
        answer = dict(frequency_hz=frequency, nearest_bin_index=k, nearest_bin_hz=float(bins[k]),
                      tau_s=slow, tau_source=source, steps_12=n12, steps_16=n16,
                      input_selection="s11_analyse.inputs('C') channels 0-1, folder changed to staged " + board)
        result['B2'][board] = answer
        with np.load(folder / 'reference.npz') as ref:
            for j, label in enumerate(('ln_eps_r', 'ln_sigma')):
                values = round18_prefix_gradients(ref['y'], ref[f'dy{j}'], plan['dt'], frequency, (n12, n16))
                g12, g16 = values[n12], values[n16]
                ratio = reference_check(np.array([-1 / slow]), [(len(ref['y']) - 1) * plan['dt']],
                                        g12, g16)['difference_12tau_16tau_relative']
                answer[label] = dict(g12=complex_pair(g12), g16=complex_pair(g16), relative=ratio,
                    accumulator_vs_g16=float(abs(ref[f'accumulator_g{j}'].reshape(-1)[k] - g16) / abs(g16)))
                if board == 'board_2' and j == 0:
                    check = abs(ratio / EXPECTED_WITNESS - 1)
                    result['B2_self_check'] = dict(relative_difference_from_target=check, passed=check <= 1e-6)
                    if check > 1e-6:
                        return save('stopped: round 18 board 2 self-check failed')
            if board == 'board_1':
                earlier_slow = max(1 / pole['decay_per_s'] for pole in plan['identification']['poles']
                                   if pole['decay_per_s'] > 0)
                definitions = dict(plan=(plan['reference_witness_steps'], plan['reference_steps']),
                    identified_slowest_tau=tuple(int(np.floor(q * earlier_slow / plan['dt'])) + 1 for q in (12, 16)))
                earlier = dict(tau_s=earlier_slow,
                    tau_source='board_1/plan.json:identification.poles[*].decay_per_s (largest inverse positive decay)',
                    frequency_hz=float(bins[k]), definitions={})
                values = {n: ha.plain(ref, n, plan['dt'], bins[k:k+1])[1][:, 0]
                          for n in sorted({n for pair in definitions.values() for n in pair})}
                for name, (a, b) in definitions.items():
                    row = dict(steps_12=a, steps_16=b)
                    for j, label in enumerate(('ln_eps_r', 'ln_sigma')):
                        g12, g16 = values[a][j], values[b][j]
                        row[label] = dict(g12=complex_pair(g12), g16=complex_pair(g16),
                            relative=float(abs(g12-g16)/abs(g16)),
                            accumulator_vs_g16=float(abs(ref[f'accumulator_g{j}'].reshape(-1)[k] - g16) / abs(g16)))
                    earlier['definitions'][name] = row
                answer['earlier_h_analyse_path'] = earlier
    return save('completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path(_public_input('recompute-b-input-2')))
    parser.add_argument('--producer-archive', type=Path)
    parser.add_argument('--b2-only', action='store_true')
    args = parser.parse_args()
    output = Path(__file__).with_name('recompute_b2.json') if args.b2_only else Path(__file__).with_suffix('.json')
    result = dict(status='running', B1=None, B2=None)

    def save():
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)

    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=args.inputs, check=True)
    result['input_manifest_sha256'] = hashlib.sha256((args.inputs / 'SHA256SUMS').read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='recompute-b-') as temporary:
        temporary = Path(temporary)
        archive = temporary / 'producer.tar'
        if args.producer_archive is None:
            with archive.open('wb') as stream:
                subprocess.run(['git', 'archive', _public_input('recompute-b-revision-3'), 'validation/research/fdtd_acc', 'rfx'],
                               stdout=stream, check=True)
        else:
            archive = args.producer_archive
        result['producer_archive_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
        extracted = temporary / 'producer'
        extracted.mkdir()
        with tarfile.open(archive) as bundle:
            bundle.extractall(extracted, filter='data')
        worker_output = temporary / 'result.json'
        worker = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--producer-worker',
                                 str(args.inputs), str(extracted), str(worker_output)]
                                + (['--b2-only'] if args.b2_only else []))
        if worker_output.exists():
            result.update(json.loads(worker_output.read_text()))
        else:
            result['status'] = 'stopped: producer process failed before a result'
        save()
        return worker.returncode


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--producer-worker':
        raise SystemExit(producer_worker(*map(Path, sys.argv[2:5]), b2_only='--b2-only' in sys.argv[5:]))
    raise SystemExit(main())
