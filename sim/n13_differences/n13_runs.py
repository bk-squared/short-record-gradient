'Numerical simulation or post-processing.'

from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n13-runs-input-1', 'n13-runs-input-2', 'n13-runs-input-3', 'n13-runs-input-4', 'n13-runs-input-5', 'n13-runs-input-6'])

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def metadata(path):
    """Require a stored JSON object; never invent missing base settings."""
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'not a metadata object: {path}')
    return value


def positive(value):
    """Reject absent, nonfinite or nonpositive run settings."""
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('run setting must be finite and positive')
    return value


def reserve(out):
    """Create a fresh output directory, refusing even an earlier partial run."""
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=False)


def ring_settings(root):
    'Numerical simulation or post-processing.'
    plus, minus = (metadata(root / f'{tag}.json') for tag in ('plus', 'minus'))
    reproduction = metadata(root / 'reproduction.json')
    if not reproduction['comparator_passed']:
        raise ValueError('N-7 reproduction gate failed')
    duration = positive(plus['requested_duration'])
    if duration != positive(minus['requested_duration']):
        raise ValueError('N-7 pair durations differ')
    if plus['p'] != 1e-5 or minus['p'] != -1e-5:
        raise ValueError('unexpected N-7 base perturbations')
    return duration


def main(argv=None):
    'Numerical simulation or post-processing.'
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cavity = commands.add_parser('meep-cavity')
    cavity.add_argument('--q', type=int, choices=(300, 1000), required=True)
    cavity.add_argument('--base', type=Path, default=Path(_public_input('n13-runs-input-1')))
    cavity.add_argument('--out', type=Path)
    high = commands.add_parser('meep-q2827')
    high.add_argument('--base', type=Path, default=Path(_public_input('n13-runs-input-2')))
    high.add_argument('--out', type=Path)
    ring = commands.add_parser('meep-ring')
    ring.add_argument('--root', type=Path, default=Path(_public_input('n13-runs-input-3')))
    ring.add_argument('--sign', choices=('plus', 'minus'))
    ring.add_argument('--duration-only', action='store_true')
    ring.add_argument('--driver', type=Path, default=Path(_public_input('n13-runs-input-4')))
    args = parser.parse_args(argv)
    if args.command == 'meep-ring':
        duration = ring_settings(args.root)
        if args.duration_only:
            print(repr(duration))
            return
        if args.sign is None:
            parser.error('meep-ring requires --sign unless --duration-only')
        name = f'n13_2h_{args.sign}'
        target = args.root / f'{name}-{os.environ["JOB_ID"]}'
        if target.exists() or (args.root / f'{name}.json').exists():
            raise FileExistsError(target)
        subprocess.run([sys.executable, '-u', str(args.driver), 'run',
                        '--p=2e-5' if args.sign == 'plus' else '--p=-2e-5',
                        '--duration', repr(duration), '--name', name,
                        '--root', str(args.root)], check=True)
        return
    if args.command == 'meep-cavity':
        base = metadata(args.base / f'meep_q{args.q}' / 'meta.json')
        if base['q_d'] != args.q or base['h'] != 3e-4:
            raise ValueError('unexpected N-12 base row')
        frequency = positive(base['frequency_hz'])
        end = positive(base['reference_length_alpha_T']) / positive(base['alpha_ref_per_s'])
        driver = importlib.import_module('n12_meep_recompute')
        out = args.out or Path(_public_input('n13-runs-input-6'))
        calls = [(out, tag, args.q, theta, frequency, end) for tag, theta in
                 (('plus_half', .5 + 1.5e-4), ('minus_half', .5 - 1.5e-4))]
        reserve(out)
        for call in calls:
            driver.run(*call)
    else:
        base = metadata(args.base / 'meta.json')
        pair = [metadata(args.base / f'{tag}.json') for tag in ('plus', 'minus')]
        if base['h'] != 3e-5 or any(r['rule'] != 'fixed' for r in pair):
            raise ValueError('unexpected N-1 base row')
        if pair[0]['forward_end_meep'] != pair[1]['forward_end_meep']:
            raise ValueError('N-1 base endpoints differ')
        driver = importlib.import_module('n1_case3_meep')
        end = positive(pair[0]['forward_end_meep'])
        if base['frequency_hz'] != driver.F:
            raise ValueError('N-1 frequency differs from unchanged driver')
        out = args.out or Path(_public_input('n13-runs-input-5'))
        reserve(out)
        for tag, theta in (('plus_third', .5 + 1e-5), ('minus_third', .5 - 1e-5)):
            driver.run(out, tag, theta, rule='fixed', setting=None, T=end, record=True)


if __name__ == '__main__':
    main()
