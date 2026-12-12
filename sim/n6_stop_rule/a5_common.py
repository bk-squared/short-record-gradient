'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
sys.path.insert(0, str(COMMON / 'n6_stop_rule'))
import n6_partb as n6

MAXLR_ELL = math.log(2) / 44
MAXLR_ELL_FORMULA = 'ln(2) / sum(k=0..79, 0.1 + 0.9*0.5*(1 + cos(pi*k/79))) = ln(2)/44'
P2_EVALUATIONS = tuple(range(10, 81, 10))


def adam_step(params, m, v, gradient, iteration, maxlr):
    """Reuse N-5's moments, cosine rates and bounded t0,t1; leave ell unbounded.

    N-5's vector-wide line is ``m = .9 * m + .1 * gradient``; its v,
    trial and lr expressions also act on all three entries. Its final
    ``new = np.array([(blocks[0] + blocks[1]) / 2,
    (blocks[0] - blocks[1]) / 2], np.float32)`` retains two entries only.
    Append the third trial component with the same bias-corrected update.
    """
    bounded, m, v, lr = n6.n5().adam_step(
        np.asarray(params), np.asarray(m), np.asarray(v), np.asarray(gradient), iteration, np.asarray(maxlr))
    ell = float(params[2]) - lr[2] * (m[2] / (1 - .9 ** (iteration + 1))) / (
        np.sqrt(v[2] / (1 - .999 ** (iteration + 1))) + 1e-8)
    return np.asarray([*bounded, ell], np.float32), m, v, lr


def maxlr(frozen):
    """Return revision 4's explicitly chosen component scales."""
    return np.array([.4 * frozen['s_max'], .4 * frozen['u_max'], MAXLR_ELL])


def candidates(row):
    """Read the complete current candidate set, never an identity surrogate."""
    return row.get('candidate_poles', (row.get('check') or {}).get('candidate_poles', []))


def pole_s(pole):
    """Use the original frequency and decay coordinates of the CPU worker."""
    return complex(-pole['decay_per_s'], 2 * math.pi * pole['f_hz'])


def match_pole(previous, current):
    """Require one nearby candidate, no slowest tie, and that match be slowest."""
    poles = sorted(current, key=lambda p: p['decay_per_s'])
    if not poles:
        return None, 'empty candidate set'
    if len(poles) > 1 and poles[1]['decay_per_s'] - poles[0]['decay_per_s'] < 1e-6 * poles[0]['decay_per_s']:
        return None, 'slowest pole tie'
    if previous is None:
        return poles[0], None
    distances = [abs(pole_s(p) - pole_s(previous)) for p in poles]
    nearby = [i for i, d in enumerate(distances) if d <= .01 * abs(pole_s(previous))]
    if len(nearby) != 1:
        return None, 'no unique pole match' if nearby else 'vanished tracked pole'
    if nearby[0] != 0:
        return None, 'matched pole is not current slowest'
    return poles[0], None


def long_decision(row, rerun):
    """Apply L's policy to L and both step-0 designs, using realized duration."""
    check = row.get('check') or {}
    alpha = row.get('alpha_id')
    if row.get('invalid_objective'):
        return None, 'invalid objective'
    if any(g is None or not math.isfinite(g) for g in row['gradient']):
        return None, 'non-finite gradient'
    if any(r['stage'] == 'main' for r in row.get('memory_refusals', [])):
        return None, 'identification memory'
    if not candidates(row):
        return None, 'no candidate'
    if 'identification failed:' in check.get('note', ''):
        return None, 'identification refusal'
    if not check.get('witness_pass'):
        return None, 'witness failed'
    if alpha is None:
        return None, 'undefined alpha'
    if alpha * row['T_s'] < 14:
        return (None, 'alpha below 14 after rerun') if rerun else (16 / alpha, None)
    return None, 'accepted'


def r_failure_kinds(row):
    """Name inherited failures, retaining the check that triggered a cap fallback.

    A fallback's main-memory refusal remains an identification-memory failure.
    Identity changes alone never fail P1.
    """
    if row.get('outcome') in ('accepted', 'stopped at step 3', 'stopped at step 4'):
        return []
    if row.get('outcome') == 'invalid objective':
        return []
    if not row.get('outcome'):
        return []
    if any(r['stage'] == 'main' for r in row.get('memory_refusals', [])):
        return ['identification memory']
    if row.get('checking_failure_kinds'):
        return row['checking_failure_kinds']
    if not candidates(row):
        return ['no candidate']
    if not (row.get('check') or {}).get('witness_pass'):
        return ['witness']
    return ['alpha']
