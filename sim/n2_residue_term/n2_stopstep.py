'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n2-stopstep-input-1', 'n2-stopstep-input-2'])
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize_scalar

from n2_cause_check import ROOT, count_cut, grid_minimum, load_spectra


def reference_steps(tau, dt):
    'Numerical simulation or post-processing.'
    return math.ceil(17 * tau / dt) + 1


def definitions(path, names, namespace):
    """Execute only named unchanged functions, retaining their source hashes."""
    source = path.read_text()
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise RuntimeError(f'missing definitions in {path}')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                definitions={n.name: ast.get_source_segment(source, n) for n in nodes})


def frozen_identification(folder):
    """Load the archived acquisition harminv and the unchanged E1 identifier."""
    with tarfile.open(folder / 'acquisition-complete-20261201.tar') as archive:
        members = [m for m in archive.getmembers() if m.name.endswith('rfx/harminv.py') and m.isfile()]
        if len(members) != 1:
            raise RuntimeError('expected one acquisition harminv.py')
        data = archive.extractfile(members[0]).read()
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / 'frozen_harminv.py'
        path.write_bytes(data)
        spec = importlib.util.spec_from_file_location('rfx.harminv', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        sys.path.insert(0, str(_public_sim / 'cavity_rfx'))
        import e1_completion as ec
        ec.NYQUIST_GUARD = .9
    return ec, dict(archive=str(folder / 'acquisition-complete-20261201.tar'),
                    member=members[0].name, sha256=hashlib.sha256(data).hexdigest(),
                    e1_sha256=hashlib.sha256(Path(ec.__file__).read_bytes()).hexdigest())


def law_rows(spectra, pairs, h, pole, rungs):
    """Re-form main's original law rows with fixed records and fixed FD steps."""
    f, alpha = pole['frequency_hz'], pole['alpha_per_s']
    grads = [(spectra(p, [f])[0] - spectra(m, [f])[0]) / (2 * step)
             for (p, m), step in zip(pairs, [h, h / 2])]
    floor = float(abs(grads[0] - grads[1]) / abs(grads[1]))
    rows = []
    for mult in rungs:
        T = mult / alpha
        g = (spectra(pairs[0][0], [f], T)[0] - spectra(pairs[0][1], [f], T)[0]) / (2 * h)
        error = float(abs(g - grads[0]) / abs(grads[0]))
        estimate = float((1 + mult) * np.exp(-mult))
        rows.append(dict(T_over_tau=mult, T_s=T, measured=error, estimate=estimate,
                         ratio=error / estimate, floor=floor))
    return rows


def main():
    """Write A–D, all sizing spectra, and provenance in the output folder."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(_public_input('n2-stopstep-input-1')))
    parser.add_argument('--out', type=Path, default=Path(_public_input('n2-stopstep-input-2')))
    args = parser.parse_args()
    folder = args.root / 'openems'
    records, metadata = {}, {}
    for label in ('tutorial', 'nominal', 'h_plus', 'h_minus', 'half_plus', 'half_minus'):
        with np.load(folder / label / 'port_record.npz') as data:
            records[label] = {k: data[k] for k in ('u_time', 'i_time', 'voltage', 'current')}
        metadata[label] = json.loads((folder / label / 'record.json').read_text())
    meta = json.loads((folder / 'meta.json').read_text())
    dt = float(metadata['tutorial']['solver']['dt_s'])
    spectra, sources = load_spectra()
    frequencies = np.linspace(1e9, 3e9, 401)
    stored = np.genfromtxt(ROOT / 'round14_results/comparator/comparator_spectrum.csv', delimiter=',', names=True)
    np.testing.assert_array_equal(stored['f_hz'], frequencies)
    expected = stored['S_re'] + 1j * stored['S_im']
    equality = float(max(abs(spectra(count_cut(records['nominal'], 283), frequencies) - expected)))
    print('NOMINAL_STORED_MAX_COMPLEX_DIFFERENCE', equality, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if equality > 1e-12:
        (args.out / 'stopstep.json').write_text(json.dumps(dict(nominal_stored_max_complex_difference=equality, conclusion=''), indent=2) + '\n')
        raise RuntimeError('nominal first 283 samples do not reproduce stored curve; stop')
    ec, identification = frozen_identification(args.root)
    namespace = dict(np=np, ec=ec)
    sources['pole'] = definitions(ROOT / 'o2_openems.py', ['pole'], namespace)
    old = SimpleNamespace(spectra=spectra, pole=namespace['pole'])
    namespace = dict(np=np, old=old, minimize_scalar=minimize_scalar)
    sources['resonance_dip'] = definitions(Path(__file__).with_name('n2_openems_patch.py'), ['resonance_dip'], namespace)
    dip = namespace['resonance_dip']
    rung_namespace = dict(np=np)
    tree = ast.parse((ROOT / 'round5_common.py').read_text())
    assignments = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUNGS' for t in n.targets)]
    exec(compile(ast.Module(body=assignments, type_ignores=[]), 'round5_common.py', 'exec'), rung_namespace)
    rungs = rung_namespace['RUNGS']
    reference = meta['reference']
    h = float(meta['h'])
    pairs = [(records['h_plus'], records['h_minus']), (records['half_plus'], records['half_minus'])]
    baseline = law_rows(spectra, pairs, h, reference, rungs)
    n_run = int(metadata['nominal']['solver']['timesteps'])
    pilots, references, laws = [], [], []
    for count in (282, 283, 284, 293):
        pilot = old.pole(count_cut(records['tutorial'], count), 'patch')
        n = reference_steps(pilot['tau_s'], dt)
        pilots.append(dict(sample_count=count, **pilot, n=n, delta_n=n - n_run))
        ref = old.pole(records['nominal'], 'patch', pilot['window_s'])
        references.append(dict(sample_count=count, **ref, differences_from_stored={
            key: ref[key] - reference[key] for key in ('frequency_hz', 'alpha_per_s', 'Q')}))
        rows = law_rows(spectra, pairs, h, ref, rungs)
        laws.append(dict(sample_count=count, rows=rows, delta_R=[r['ratio'] - b['ratio'] for r, b in zip(rows, baseline)]))
    max_delta = max(abs(p['delta_n']) for p in pilots)
    cut_step = n_run - max_delta
    cut_count = cut_step // 38 + 1
    f = reference['frequency_hz']
    gradient = (spectra(pairs[0][0], [f])[0] - spectra(pairs[0][1], [f])[0]) / (2 * h)
    gradient_cut = (spectra(count_cut(pairs[0][0], cut_count), [f])[0] - spectra(count_cut(pairs[0][1], cut_count), [f])[0]) / (2 * h)
    bound = dict(max_abs_delta_n=max_delta, n_run=n_run, requested_cut_step=cut_step,
                 last_sample_step=(cut_count - 1) * 38, samples_per_channel=cut_count,
                 gradient=[float(gradient.real), float(gradient.imag)],
                 gradient_cut=[float(gradient_cut.real), float(gradient_cut.imag)],
                 relative_change=float(abs(gradient_cut - gradient) / abs(gradient)),
                 rule='central difference of h_plus and h_minus at stored reference frequency, first floor((n-delta_n)/38)+1 samples per channel')
    sweep, traces = [], []
    for count in range(238, 792):
        cut = count_cut(records['nominal'], count)
        S = spectra(cut, frequencies)
        _, refined = dip(cut, frequencies, S)
        step = (count - 1) * 38
        sweep.append(dict(sample_count=count, step=step, **grid_minimum(frequencies, S),
                          refined_dip_hz=refined,
                          refined_depth_db=float(20 * np.log10(abs(spectra(cut, [refined])[0]))),
                          marker={10716: 'stored_10716', 11096: 'rerun_11096', 29982: 'last_sample_le_30000'}.get(step, '')))
        traces.append(dict(sample_count=count, S_re=S.real.tolist(), S_im=S.imag.tolist()))
    selected = [r for r in sweep if 10716 <= r['step'] <= 30000]
    ranges = {key: dict(min=min(r[key] for r in selected), max=max(r[key] for r in selected))
              for key in ('minimum_frequency_hz', 'minimum_depth_db', 'refined_dip_hz', 'refined_depth_db')}
    result = dict(conclusion='', dt_s=dt, h=h, reference=reference,
                  stop_steps={k: v['solver']['timesteps'] for k, v in metadata.items()},
                  nominal_stored_max_complex_difference=equality, sources=sources, identification=identification,
                  A=pilots, B=references, C=dict(baseline=baseline, variants=laws, through_n=bound,
                  max_abs_delta_R_per_rung=[dict(T_over_tau=mult, max_abs_delta_R=max(abs(v['delta_R'][i]) for v in laws)) for i, mult in enumerate(rungs)]),
                  D=dict(frequency_hz=frequencies.tolist(), cuts=sweep, traces=traces,
                         marked=[r for r in sweep if r['marker']], ranges_10716_to_30000=ranges))
    with (args.out / 'stopstep.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    with (args.out / 'stopstep.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)
    summary = {k: v for k, v in result.items() if k not in ('D', 'sources')}
    summary['D'] = dict(marked=result['D']['marked'], ranges_10716_to_30000=ranges)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
