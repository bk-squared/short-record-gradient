"""Read stored records and attach exact file and row provenance."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['common-record-root', 'common-figure-data'])
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(_public_input('common-record-root'))
FIG = Path(_public_input('common-figure-data'))


def fingerprint(path):
    path = Path(path)
    return {'file': str(path.relative_to(HERE)) if path.is_relative_to(HERE) else str(path.relative_to(ROOT.parent.parent)),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return [dict(row, csv_line=i) for i, row in enumerate(csv.DictReader(stream), 2)]


def read_json(path):
    return json.loads(Path(path).read_text())


def truth(value):
    return str(value).lower() == 'true'


def result(item, text, values, rounded, verdict, paths, rows, notes='', missing=None):
    return dict(item=item, text_value=text, recomputed=values, rounded=rounded,
                verdict=verdict, inputs=[fingerprint(p) for p in dict.fromkeys(paths)],
                rows_used=rows, notes=notes, not_stored=missing or [])


def missing(search, required):
    return {'searched': search, 'required_reanalysis': required}
