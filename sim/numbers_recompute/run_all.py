'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import importlib
import json
from common import HERE, fingerprint

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=_PublicPath, default=_PublicPath('runs/numbers_recompute.json'))
    output = parser.parse_args().output
    rows = [importlib.import_module(f'a{i}').run() for i in range(1, 12)]
    payload = {'scope': 'Stored records only; no solver acquisition. Missing components retain partial coverage.',
               'rounding': 'Python decimal formatting; full binary64 JSON values retained. Bounds are judged at text precision where specified. No value inferred for an absent record.',
               'items': rows}
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
