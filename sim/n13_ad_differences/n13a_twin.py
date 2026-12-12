"""Read the two R3 links and their full-record witnesses."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from contextlib import redirect_stdout
import hashlib
import io
import json
import math

import numpy as np

from n13a_runner import Refused, relative


def identification(value):
    'Numerical simulation or post-processing.'
    if value is None:
        raise Refused('twin comparator has no identified TM110')
    result = {key: float(value[key]) for key in ('f_hz', 'decay_per_s', 'Q')}
    if any(not math.isfinite(item) or item <= 0 for item in result.values()):
        raise Refused('invalid twin comparator identification')
    return result


def bulk_readout(readout):
    """Require one bulk Ca/decay value, exactly equal on all three components."""
    rows = []
    for name in ('ex', 'ey', 'ez'):
        bulk = readout['components'][name]['interior_fill_bulk']
        values = bulk['values']
        if bulk['count'] <= 0 or len(values) != 1 or values[0]['count'] != bulk['count']:
            raise Refused('readout requires one interior_fill_bulk value on ' + name)
        row = {key: float(values[0][key]) for key in ('value', 'decay')}
        if not all(math.isfinite(value) for value in row.values()) or row['decay'] <= 0:
            raise Refused('invalid interior_fill_bulk value on ' + name)
        rows.append(row)
    if rows[1:] != rows[:1] * 2:
        raise Refused('readout interior_fill_bulk differs between ex/ey/ez')
    return rows[0]


def twin_values(twin, stored, arm_a, s11, stored_s11, readout_a, readout_twin):
    """Apply each link's own bar, never a sum of the two residuals."""
    twin, stored, arm_a = map(identification, (twin, stored, arm_a))
    bulk_a, bulk_twin = map(bulk_readout, (readout_a, readout_twin))
    predicted = bulk_a['decay'] - bulk_twin['decay']
    alpha, alpha_a = twin['decay_per_s'], arm_a['decay_per_s']
    if alpha + predicted <= 0:
        raise Refused('nonpositive predicted arm A decay')
    link1 = dict(frequency_relative=twin['f_hz'] / stored['f_hz'] - 1,
                 Q_relative=twin['Q'] / stored['Q'] - 1,
                 S11_relative=relative(s11, stored_s11))
    link2 = dict(frequency_relative=arm_a['f_hz'] / twin['f_hz'] - 1,
                 delta_alpha_pred_per_s=predicted,
                 r2=(alpha_a - alpha - predicted) / alpha,
                 Q_form=arm_a['Q'] / (twin['Q'] * alpha / (alpha + predicted)) - 1)
    for link, bars in ((link1, dict(frequency_relative=1e-5, Q_relative=2.5e-4, S11_relative=1e-3)),
                       (link2, dict(frequency_relative=1e-5, r2=2.5e-4))):
        link['checks'] = {key: dict(bar=bar, passed=abs(link[key]) <= bar) for key, bar in bars.items()}
        link['passed'] = all(check['passed'] for check in link['checks'].values())
    return dict(identifications=dict(A32=twin, stored=stored, A=arm_a),
                link1=link1, link2=link2, passed=link1['passed'] and link2['passed'],
                inputs=dict(bulk_A=bulk_a, bulk_A32=bulk_twin),
                formulas=dict(link1='f_A32/f_stored-1; Q_A32/Q_stored-1; abs(S11_A32-S11_stored)/abs(S11_stored)',
                              delta_alpha_pred='bulk_decay_A-bulk_decay_A32',
                              r2='(alpha_A-alpha_A32-delta_alpha_pred)/alpha_A32',
                              Q_form='Q_A/(Q_A32*alpha_A32/(alpha_A32+delta_alpha_pred))-1; descriptive, no bar'))


def full_s11(path, dt, frequency):
    """Use the comparator's dft/wire at the full cut, reading no tangent array."""
    from s11_analyse import dft, wire
    if not math.isfinite(dt) or dt <= 0:
        raise Refused('invalid full-record dt')
    with np.load(path, allow_pickle=False) as saved:
        y = np.asarray(saved['y'][:, :2], np.float64)
    if y.ndim != 2 or y.shape[1] != 2 or len(y) == 0 or not np.all(np.isfinite(y)):
        raise Refused('invalid full record')
    frequencies = np.array([frequency], np.float64)
    with redirect_stdout(io.StringIO()):
        transformed = dft(y, np.zeros_like(y), dt, frequencies, {len(y)})
    s11, _ = wire(*transformed[len(y)], frequencies, dt)
    value = complex(s11[0])
    if not np.isfinite(value):
        raise Refused('undefined full-record S11')
    return value, dict(dt_s=dt, cut=len(y), frequency_hz=frequency)


def compare_twin(ident, nominal, stored, arm_a_ident, readout_a, readout_twin):
    """Read the inputs and return the R3 quantities."""
    paths = dict(twin_ident=ident / 'ident.json', twin_metadata=nominal / 'reference.json',
                 twin_record=nominal / 'reference.npz', stored_plan=stored / 'plan.json',
                 stored_record=stored / 'reference.npz', arm_A_ident=arm_a_ident / 'ident.json',
                 readout_A=readout_a, readout_A32=readout_twin)
    witnesses = {key: dict(path=str(path), sha256=file_sha256(path)) for key, path in paths.items()}
    def read(key):
        return json.loads(paths[key].read_text())
    twin_ident, metadata, plan, a_ident = (read(key) for key in
                                         ('twin_ident', 'twin_metadata', 'stored_plan', 'arm_A_ident'))
    for value, arm, kind in ((twin_ident, 'A32', 'ident'), (metadata, 'A32', 'nominal'),
                             (a_ident, 'A', 'ident')):
        if value['spec']['arm'] != arm or value['spec']['kind'] != kind:
            raise Refused('twin comparator acquisition arm/kind mismatch')
    if metadata['spec']['tangent'] or twin_ident['spec']['tangent']:
        raise Refused('twin comparator requires forward-only A32 records')
    if twin_ident['dt_s'] != metadata['dt_s']:
        raise Refused('twin identification and nominal clocks differ')
    old = identification(plan['identification']['selected'])
    s11, clock = full_s11(paths['twin_record'], metadata['dt_s'], old['f_hz'])
    old_s11, old_clock = full_s11(paths['stored_record'], plan['dt'], old['f_hz'])
    a_readout, twin_readout = read('readout_A'), read('readout_A32')
    if a_readout['arm'] != 'A' or twin_readout['arm'] != 'A32':
        raise Refused('twin comparator readout arm mismatch')
    result = twin_values(twin_ident['identification']['selected'], old,
                         a_ident['identification']['selected'], s11, old_s11, a_readout, twin_readout)
    result['inputs'].update(files=witnesses, twin_full_record=clock, stored_full_record=old_clock)
    return result


def file_sha256(path):
    """Hash a record in bounded chunks without loading its arrays."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
