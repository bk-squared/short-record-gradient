"""Durable forward records, independently verifiable before identification."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import hashlib
import json
from pathlib import Path


def digest(path):
    """Hash the saved bytes, rather than an in-memory array representation."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    """Write finite JSON with complex numbers as explicit real/imaginary pairs."""
    import numpy as np

    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [clean(v) for v in item]
        if isinstance(item, np.ndarray):
            return clean(item.tolist())
        if isinstance(item, np.generic):
            return clean(item.item())
        if isinstance(item, complex):
            return dict(re=item.real, im=item.imag)
        return item

    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')


def save_record(path, result, theta, dt, *, source_end_s, source_peak_s=None, channels=None, **metadata):
    """Close the NPZ and its SHA receipt before returning to any identifier."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.with_suffix('.receipt.json').exists():
        raise FileExistsError(f'refuse to overwrite forward record: {path}')
    payload = dict(raw=result['raw'], S=result['S'], theta=theta, dt=dt, steps=result['steps'],
                   source_end_s=source_end_s)
    if source_peak_s is not None:
        payload['source_peak_s'] = source_peak_s
    if channels is not None:
        payload['channels'] = channels
    np.savez(path, **payload)
    receipt = dict(record=path.name, sha256=digest(path), dt_s=dt, steps=result['steps'],
                   source_end_s=source_end_s, source_peak_s=source_peak_s,
                   solve_s=result.get('solve_s'), device_memory=result.get('device_memory'), **metadata)
    write_json(path.with_suffix('.receipt.json'), receipt)
    return receipt


def record_source_end(path, supplied=None):
    """Read the acquisition clock; require bit-identical optional overrides."""
    import math
    import os
    import struct
    import numpy as np
    with np.load(path, allow_pickle=False) as saved:
        source_end = float(saved['source_end_s'])
    if not math.isfinite(source_end):
        raise ValueError('record source_end_s must be finite')
    for value in (supplied, os.environ.get('N10_SOURCE_END_S')):
        if value is not None and struct.pack('!d', float(value)) != struct.pack('!d', source_end):
            raise ValueError('source_end_s differs from saved record')
    return source_end


def verify_record(path, expected_sha256):
    """Refuse a changed record before loading its arrays."""
    actual = digest(path)
    if actual != expected_sha256:
        raise ValueError(f'record sha256 mismatch: expected {expected_sha256}, got {actual}')
    return actual
