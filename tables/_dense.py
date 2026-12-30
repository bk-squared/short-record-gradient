"""Simulation times and error envelopes for Section VI and Table III."""
from math import ceil, floor, isfinite
from _checks import load, rows


def dense(name):
    group = rows('extrapolation_dense/' + name + '.csv')
    expected = {'cavity_q5025': 138, 'cavity_q2607': 47, 'cavity_fine': 167, 'settings_dense': 640,
                'cells': 380, 'cells_fine': 72, 'patch': 56, 'meep': 145}
    if len(group) != expected[name] or any(r.get('failure') for r in group):
        raise ValueError('Missing or failed fit in ' + name)
    for r in group:
        for key in ('error_tm110', 'sensitivity_error_tm110', 'error_centre', 'S11_error_db_centre',
                    'frozen_error', 'gradient_error', 'error_both_terms'):
            if key in r and not isfinite(float(r[key])):
                raise ValueError('Nonfinite ' + key + ' in ' + name)
    return group


def cavity(q):
    group = [r for r in dense(f'cavity_q{q}') if r.get('channels', '5') == '5']
    group.extend(r for r in dense('cavity_fine') if int(r['cavity_QL']) == q)
    return sorted(group, key=lambda r: float(r['T_ns']))


def passing_time(group, error, eligible=lambda r: True):
    """First eligible test after the last violation, including all intervening tests."""
    passing = None
    for r in sorted(group, key=lambda r: float(r['T_ns']), reverse=True):
        if not float(r[error]) <= .01 or not abs(float(r.get('S11_error_db_centre', 0))) <= .05:
            break
        if eligible(r):
            passing = float(r['T_ns'])
    if passing is None:
        raise ValueError('No tested time satisfies the accuracy conditions through the final test')
    return passing


def tau(q):
    board = {2607: 'board_1', 5025: 'board_2'}[q]
    return load('table1/cavity_tm110_floor.json')['B2'][board]['tau_s'] * 1e9


def table3():
    t = passing_time(cavity(5025), 'error_tm110')
    yield 'rfx cavity Q5025', tau(5025), ceil(10*t)/10, floor(10*6.64*tau(5025)/t)/10
    controls = {13113, 20981, 27578, 55156, 137889}
    t = passing_time(cavity(2607), 'error_tm110', lambda r: int(r['steps']) in controls)
    yield 'rfx cavity Q2607', tau(2607), t, 6.64*tau(2607)/t
    for q in (3000, 1000, 300):
        g = [r for r in dense('meep') if int(r['q_d']) == q]
        decay = max(float(r['T_ns']) for r in g if float(r['T_over_tau']) == 1)
        t = passing_time(g, 'gradient_error')
        yield 'Meep Qd' + str(q), decay, t, 6.64*decay/t
    ladder = [r for r in rows('table3/patch_completion.csv') if r['gradient_error'] and float(r['offset_halfwidths']) == 0]
    g = dense('patch')
    tests = {float(r['T_s'])*1e9 for r in ladder}
    t = passing_time(g, 'error_centre', lambda r: float(r['T_ns']) in tests)
    decay = float(ladder[0]['T_s'])*1e9 / float(ladder[0]['requested_tau_multiple'])
    yield 'rfx patch', decay, t, 6.64*decay/t


def table_value(label, column):
    return next(r[column] for r in table3() if r[0] == label)


def gain():
    return min(factor for label, decay, t, factor in table3() if 'patch' not in label)


def port_cells():
    group = [r for r in dense('cells') if r['channels'] == 'P']
    group.extend(dict(r, record='d0.5') for r in dense('cells_fine'))
    if any(not isfinite(float(r['pencil_error'])) for r in group):
        raise ValueError('Invalid pencil error')
    return group


def exceptions():
    return [r for r in port_cells() if r['record'] == 'd0.5' and float(r['pencil_error']) > .016]


def shorter_differences():
    """Lower bound from the reverse triangle inequality in units of the reference."""
    group = [r for r in port_cells() if r['record'] == 'd0.5']
    for r in exceptions():
        t = float(r['T_ns'])
        shorter = min((s for s in group if float(s['T_ns']) < t),
                      key=lambda s: abs(float(s['T_ns']) - (t - .5)))
        yield abs(float(r['pencil_error']) - float(shorter['pencil_error']))


def setting_range():
    return [r for r in dense('settings_dense') if r['setting'] not in ('window_0.6', 'sv_rel_1e-08')
            and int(r['steps']) >= 55156]


def parameter(name):
    return {float(r['setting'].split('_')[-1]) for r in setting_range() if r['setting'].startswith(name + '_')}


def noisy(channels):
    group = [r for i in range(4) for r in load(f'extrapolation_dense/b_noise_{i}.json')
             if r['channels'] == channels and r['snr'] is not None]
    if len({(r['snr'], r['seed'], r['steps']) for r in group}) != 250 or any(
            not isfinite(r['decay_error']) for r in group):
        raise ValueError('Incomplete decay-rate comparison')
    return group


def minimum_snr(channels):
    group = noisy(channels)
    end = max(r['steps'] for r in group)
    levels = {r['snr'] for r in group}
    worst = {s: max(r['decay_error'] for r in group if r['steps'] == end and r['snr'] == s) for s in levels}
    return min(s for s in levels if all(worst[k] <= .01 for k in levels if k >= s))
