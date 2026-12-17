"""Consume relocated input path arguments without choosing a machine location."""
import argparse
import sys
import json
import os
from pathlib import Path


DEFAULTS = json.loads(Path(__file__).with_name("paths.json").read_text())
REVISIONS = {
    "noport-run-revision-1": "ACC_SOURCE_SHA", "noport-run-revision-2": "IDENT_REV",
    "n3-rung-ident-sha": "IDENT_REV",
    "n8-run-scene-sha": "ACC_SOURCE_SHA", "n13a-coeffs-revision-1": "ACC_SOURCE_SHA",
    "n9-run-revision-1": "ACC_SOURCE_SHA", "n9-analyse-revision-2": "ACC_SOURCE_SHA",
    "n9-analyse-revision-1": "IDENT_REV", "n3-reference-ident-sha": "IDENT_REV",
    "n6-rule-revision-1": "IDENT_REV", "n3-arms-rfx-sha": "EXTRAP_REV",
    "extrap-fd-revision-4": "EXTRAP_REV", "recompute-b1pf-revision-1": "EXTRAP_REV",
    "n10-identify-current-commit": "N10_NEW_REV",
}


def inputs(names):
    parser = argparse.ArgumentParser(add_help=False)
    for name in names:
        parser.add_argument('--' + name, default=argparse.SUPPRESS)
    values, remainder = parser.parse_known_args()
    sys.argv[1:] = remainder
    def read(name):
        attribute = name.replace('-', '_')
        if not hasattr(values, attribute):
            if name in DEFAULTS:
                return DEFAULTS[name]
            if name in REVISIONS and REVISIONS[name] in os.environ:
                return os.environ[REVISIONS[name]]
            if '--help' in sys.argv and name in REVISIONS:
                return REVISIONS[name]
            parser.error('required input path: --' + name)
        return getattr(values, attribute)
    return read


def source_checkout():
    """Read an explicit public rfx checkout, sharing it with child interpreters."""
    import os
    from pathlib import Path
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--rfx-checkout', type=Path)
    values, remainder = parser.parse_known_args()
    sys.argv[1:] = remainder
    path = values.rfx_checkout
    if path is None:
        inherited = os.environ.get('REPRO_RFX_CHECKOUT')
        path = Path(inherited) if inherited else None
    if path is None:
        path = Path('software/rfx-cavity')
    os.environ['REPRO_RFX_CHECKOUT'] = str(path.resolve())
    return path.resolve()
