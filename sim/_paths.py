"""Consume relocated input path arguments without choosing a machine location."""
import argparse
import sys


def inputs(names):
    parser = argparse.ArgumentParser(add_help=False)
    for name in names:
        parser.add_argument('--' + name, default=argparse.SUPPRESS)
    values, remainder = parser.parse_known_args()
    sys.argv[1:] = remainder
    def read(name):
        attribute = name.replace('-', '_')
        if not hasattr(values, attribute):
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
        parser.error('required input path: --rfx-checkout')
    os.environ['REPRO_RFX_CHECKOUT'] = str(path.resolve())
    return path.resolve()
