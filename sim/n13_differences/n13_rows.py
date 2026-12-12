'Numerical simulation or post-processing.'
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n13-rows-record-root'])

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

COMMON = Path(_public_input('n13-rows-record-root'))
sys.path.insert(0, str(COMMON))
sys.path.insert(0, str(COMMON / 'native_stops'))
EMPTY_NOTE = ''
TIME = 1e-3 / 299792458.
ROWS = ('openems_cavity', 'openems_patch', 'meep_q300', 'meep_q1000',
        'meep_q2827', 'tutorial_ring', 'add_drop')
NOTES = dict(b='difference between the reference and its first 90%, or the roundoff of the difference quotient',
             c='difference between references ending at field decay 1e-11 and 1e-13, or that roundoff',
             d='difference between the derivatives at h and h/2')


def read(path):
    """Read an object without changing its provenance."""
    return json.loads(Path(path).read_text())


def fingerprint(path):
    """Hash a source in bounded blocks."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return dict(path=str(path), sha256=h.hexdigest())


@dataclass
class Record:
    """One signed acquisition and its native response function."""
    data: dict
    meta: dict
    clocks: tuple
    response: object
    inputs: list
    evidence: dict

    @property
    def end(self):
        """Return the last time shared by the response channels."""
        return min(float(t[-1]) for t in self.clocks)

    def cuts(self, stop):
        """Return each channel's last native sample at or before stop."""
        indices = [int(np.searchsorted(t, stop, side='right')) - 1 for t in self.clocks]
        if min(indices) < 0:
            raise ValueError('cut precedes a record')
        return [float(t[i]) for t, i in zip(self.clocks, indices)]


def pair_gradient(pair, h, stops):
    """Central difference at two independently specified physical cut times."""
    return (pair[0].response(stops[0]) - pair[1].response(stops[1])) / (2*h)


def reference(pair, h):
    """C5 reference at the shorter physical end, even when native dt differs."""
    stop = min(r.end for r in pair)
    return pair_gradient(pair, h, (stop, stop)), stop


def step_metrics(a, b, g, ref, bar=True):
    'Numerical simulation or post-processing.'
    if abs(b) == 0 or abs(ref) == 0:
        return dict(s=None, epsilon_g=None, bar_B_passed=False if bar else None,
                    undefined='zero smaller-step gradient or reference')
    s = float(abs(a-b)/abs(b))
    epsilon = float(abs(g-ref)/abs(ref))
    return dict(s=s, epsilon_g=epsilon, bar_B_passed=bool(s <= .1*epsilon) if bar else None,
                undefined=None)


def comparator(computed, stored, correction=None):
    """E6/F4/F5 admission; a named manuscript cause must reproduce all ratios."""
    computed, stored = np.asarray(computed, float), np.asarray(stored, float)
    if computed.shape != stored.shape or not computed.size:
        raise ValueError('comparator populations differ or are empty')
    differences = computed-stored
    passed = bool(np.isfinite(differences).all() and np.all(abs(differences) <= .02))
    result = dict(ratios=computed, manuscript_ratios=stored, differences=differences,
                  direct_passed=passed, admitted=passed,
                  status='passed' if passed else 'comparator not validated')
    if not passed and correction is not None:
        corrected = np.asarray(correction['ratios'], float)
        shown = (correction.get('location') == 'manuscript' and bool(correction.get('cause'))
                 and bool(correction.get('evidence')) and corrected.shape == stored.shape
                 and np.isfinite(corrected).all() and np.all(abs(corrected-stored) <= .02))
        result.update(correction=correction, correction_passed=bool(shown), admitted=bool(shown),
                      status='manuscript cause shown; correction required' if shown else 'comparator not validated')
    return result


def same_run(pair, h, stop):
    """C4 conditions with explicit unknowns, sources and per-channel sample cuts."""
    p, m = pair
    e = [r.evidence for r in pair]
    def equal(key):
        return None if any(key not in x for x in e) else e[0][key]['value'] == e[1][key]['value']
    dt = [x.get('dt', {}).get('value') for x in e]
    relative = None if any(x is None for x in dt) else abs(dt[0]-dt[1])/dt[1]
    allowed = relative is not None and (relative == 0 or
              (all(x.get('dt_material_rule', {}).get('value') is True for x in e) and relative <= 2*h))
    cuts = [r.cuts(stop) for r in pair]
    spacing = [max(float(np.median(np.diff(t))) for t in r.clocks) for r in pair]
    cut_gap = max(abs(x-y) for x, y in zip(cuts[0], cuts[1]))
    conditions = dict(mesh_identical=equal('mesh'), dt_allowed=bool(allowed),
                      excitation_identical=equal('excitation'),
                      origin_start=all(x.get('origin', {}).get('value') == 'run start' for x in e),
                      cut_gap_less_than_sample=bool(cut_gap < max(spacing)),
                      T_within_both_records=all(stop <= r.end for r in pair))
    return dict(conditions=conditions, passed=all(x is True for x in conditions.values()),
                dt=dt, relative_dt=relative, relative_dt_limit=2*h, cuts=cuts,
                cut_gap=cut_gap, sample_spacings=spacing, sources=e)


def evidence(meta, path, clocks, supplement=None):
    """Read record, native input/log, then explicitly bound historical-builder evidence."""
    result = {}
    for key, field in (('mesh', 'mesh'), ('excitation', 'excitation')):
        if field in meta:
            result[key] = dict(value=meta[field], source=f'{path}:{field}')
    dt = meta.get('solver_dt_s') or meta.get('solver', {}).get('dt_s') or meta.get('dt')
    if dt and dt > 0:
        result['dt'] = dict(value=float(dt), source=f'{path}:stored solver dt')
    log = path.parent/'_openems_stdout.log'
    if 'dt' not in result and log.exists():
        text = log.read_text()
        values = re.findall(r'(?:time\s*step|timestep)(?:\s*\(s\))?\s*:\s*([\deE+.-]+)', text, re.I)
        valid = [float(x) for x in values if float(x) > 0]
        if valid:
            result['dt'] = dict(value=valid[0], source=f'{log}:time-step line')
    for key in ('origin', 'dt_material_rule', 'sampling_stride', 'precision'):
        if key in meta:
            result[key] = dict(value=meta[key], source=f'{path}:{key}')
    if supplement:
        for key, item in supplement.items():
            source = Path(item['source'])
            if item.get('tier') == 'builder' and not item.get('commit'):
                raise ValueError('builder evidence requires the record builder commit')
            if fingerprint(source)['sha256'] != item['sha256']:
                raise ValueError(f'evidence hash differs: {source}')
            if key not in result:
                result[key] = dict(value=item['value'], source=str(source), sha256=item['sha256'],
                                   locator=item['locator'], commit=item.get('commit'), tier=item.get('tier'))
    if 'dt' not in result and 'sampling_stride' in result:
        stride = result['sampling_stride']['value']
        if not isinstance(stride, int) or stride < 1:
            raise ValueError('sampling stride must be a positive integer')
        result['dt'] = dict(value=float(np.median(np.diff(clocks[0])))/stride,
                            source=f'{path}:time-array spacing / stride {stride}',
                            stride_source=result['sampling_stride'])
    return result


def load_record(root, label, kind, frequency, config):
    """Load solver arrays and import its existing DFT or port-quotient routine."""
    if kind.startswith('openems'):
        path = root/label/'port_record.npz'
        meta_path = root/label/'record.json'
        data = dict(np.load(path))
        clocks = (data['u_time'], data['i_time'])
        if kind == 'openems_cavity':
            from n1_case2_openems import spectra
            response = lambda stop: spectra(data, stop)
        else:
            from o2_openems import spectra
            response = lambda stop: spectra(data, [frequency], stop)[0]
    else:
        meta_path = root/(label+'.json')
        meta = read(meta_path)
        path = Path(meta['directory'])/'record.npz' if kind == 'tutorial_ring' else root/(label+'.npz')
        data = dict(np.load(path))
        if kind == 'tutorial_ring':
            clocks = (data['t'],)
            from n7_ring.n7_analyse import response_curve
            t = data['t']
            padded_t = np.append(t, t[-1]+(t[1]-t[0]))
            values = response_curve(padded_t, np.append(data['ez'], 0), frequency,
                                    np.nextafter(t, np.inf))['E_T']
            response = lambda stop: values[np.searchsorted(t, stop, side='right')-1]
        elif kind in ('meep_q300', 'meep_q1000'):
            native = data['time_meep']
            indices = np.flatnonzero(np.isclose(native, np.rint(native), rtol=0, atol=1e-8))
            if len(indices) < 2 or not np.all(np.diff(indices) == 4):
                raise ValueError('C3 requires integer-time every-fourth-step samples')
            t, y = native[indices], data['Ez'][indices]
            clocks = (t*TIME,)
            from round5_common import dft
            response = lambda stop: dft(t, y, [frequency*TIME], stop/TIME, 1)[0]
        else:
            clocks = (data['time_meep']*TIME,)
            from n1_analyse import integral
            response = lambda stop: integral(clocks[0], data['Ez'].real[:, None], frequency, stop, 1)[0]
    meta = read(meta_path)
    for t in clocks:
        if len(t) < 2 or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
            raise ValueError(f'invalid record clock: {path}')
    extra = config.get('evidence', {}).get(str(meta_path), {})
    ev = evidence(meta, meta_path, clocks, extra)
    if kind.startswith('meep') and 'dt' not in ev:
        ev['dt'] = dict(value=float(np.median(np.diff(data['time_meep'])))*TIME,
                        source=f'{path}:time_meep native every-step spacing in seconds')
    if kind == 'meep_q2827' and 'trace_scale' in config:
        raw_response = response
        scale = complex(*config['trace_scale'])
        response = lambda stop: scale*raw_response(stop)
    return Record(data, meta, clocks, response, [path, meta_path], ev)


def manuscript(config, name, selector):
    """Keep only the manuscript's counted population and its original floor."""
    path = Path(config['figure_data'])/name
    with path.open() as stream:
        raw = [r for r in csv.DictReader(stream) if selector(r) and r['counts'].lower() == 'true']
    if not raw:
        raise ValueError(f'empty manuscript population: {path}')
    rows = [dict(T=float(r['T_s']), x=float(r.get('T_over_tau') or r['tau_multiple']),
                 ratio=float(r['ratio']), manuscript_epsilon=float(r['measured']),
                 floor=float(r['floor']), h=float(r['h']), frequency=float(r['frequency_hz'])) for r in raw]
    return rows, path


def cavity_loader(config, kind, q=None):
    """Load one of the five cavity/patch rows without reading the smaller pair yet."""
    work = Path(config['work'])
    if kind.startswith('openems'):
        patch = kind == 'openems_patch'
        root = work/('n2-residue/openems' if patch else 'n1-native-stops/case2')
        rows, law = manuscript(config, 'openems_law.csv',
                               lambda r: r['structure'] == ('patch' if patch else 'cavity_q1000'))
        tags = ('h_plus', 'h_minus', 'half_plus', 'half_minus') if patch else ('plus', 'minus', 'half_plus', 'half_minus')
        small_root = root
        ends = None if patch else [read(COMMON/'round14_results/1000'/f'h_{s}_record.json')['record_end_s'] for s in ('plus', 'minus')]
        note = 'd'
    else:
        root = work/('n1-native-stops/case3' if q == 2827 else f'n12-alpha/inputs/meep_q{q}')
        small_root = work/f'n13-differences/meep_q{q}'
        rows, law = manuscript(config, 'meep_law_round6_q3000.csv' if q == 2827 else 'meep_law_round5.csv',
                              lambda r: int(r['q_d']) == (3000 if q == 2827 else q))
        tags = ('plus', 'minus', 'plus_third', 'minus_third') if q == 2827 else ('plus', 'minus', 'plus_half', 'minus_half')
        if q == 2827:
            stored = read(COMMON/'round6_results/new/reference.json')
            ends = [stored[s]['forward_end']*TIME for s in ('plus', 'minus')]
            note = 'c'
        else:
            stored = read(COMMON/'round5_results/meep/references.json')
            board = next(b for b in stored['boards'] if b['q_d'] == q)
            ends = np.asarray(board['reference_ends'])*TIME
            note = 'b'
    meta = read(root/'meta.json')
    frequency = meta['frequency_hz']
    if q == 2827:
        config = dict(config, trace_scale=meta['trace_scale'])
    if kind in ('meep_q300', 'meep_q1000'):
        from lm_round5 import harminv_trace
        z = np.load(root/'nominal.npz')
        native = z['time_meep']
        keep = np.isclose(native, np.rint(native), rtol=0, atol=1e-8)
        fit = harminv_trace(np.column_stack((native[keep], z['Ez'][keep])))
        frequency = fit['frequency_meep']/TIME
    h = float(meta['h'])
    pair = [load_record(root, tag, kind, frequency, config) for tag in tags[:2]]
    sources = [root/'meta.json']
    if kind == 'openems_patch':
        sources.extend((root/'comparator.json', root/'source_waveform.npz'))
    elif kind == 'openems_cavity':
        sources.extend(COMMON/'round14_results/1000'/f'h_{s}_record.json' for s in ('plus', 'minus'))
    else:
        sources.append(COMMON/('round6_results/new/reference.json' if q == 2827 else 'round5_results/meep/references.json'))
    return dict(kind=kind, root=root, small_root=small_root, tags=tags, rows=rows,
                frequency=frequency, meta=meta, h=h, small_h=h/(3 if q == 2827 else 2),
                pair=pair, comparator_ends=ends, note=note, law=law, record_config=config, sources=sources)


def load_openems_cavity(config):
    'Numerical simulation or post-processing.'
    return cavity_loader(config, 'openems_cavity')


def load_openems_patch(config):
    'Numerical simulation or post-processing.'
    return cavity_loader(config, 'openems_patch')


def load_meep_q300(config):
    """C1 Meep Q 283, integer-time round-5 route."""
    return cavity_loader(config, 'meep_q300', 300)


def load_meep_q1000(config):
    """C1 Meep Q 942, integer-time round-5 route."""
    return cavity_loader(config, 'meep_q1000', 1000)


def load_meep_q2827(config):
    'Numerical simulation or post-processing.'
    return cavity_loader(config, 'meep_q2827', 2827)


def load_tutorial_ring(config):
    """E4 tutorial ring, Q 1682 mode and 80 requested alphaT samples."""
    root = Path(config['work'])/'n7-ring'
    pointer = read(root/'analysis.json')
    analysis = read(Path(pointer['directory'])/'analysis.json')
    modes = [c for c in analysis['curves'] if c['kind'] == 'resonance']
    mode = min(modes, key=lambda c: abs(c['Q']-1682))
    frequency, alpha = mode['frequency'], mode['alpha']
    pair = [load_record(root, tag, 'tutorial_ring', frequency, config) for tag in ('plus', 'minus')]
    rows = [dict(T=float(x/alpha), x=float(x), ratio=None, manuscript_epsilon=None,
                 floor=None) for x in np.linspace(1, 5, 80)]
    return dict(kind='tutorial_ring', root=root, small_root=root,
                tags=('n13_2h_plus', 'n13_2h_minus', 'plus', 'minus'),
                rows=rows, frequency=frequency, meta=analysis, h=2e-5, small_h=1e-5,
                pair=pair, comparator_ends=None, note=None, law=Path(pointer['directory'])/'analysis.json',
                sources=[root/'analysis.json'])


def load_add_drop(config):
    'Numerical simulation or post-processing.'
    raise FileNotFoundError('the ring add-drop rows need signed port records at h and 2h on both ports, which are not distributed')


def pole_shifts(row, pairs):
    """Identify both signed records at each step through the row's nominal route."""
    kind, meta = row['kind'], row['meta']
    fits = []
    if kind.startswith('openems'):
        if kind == 'openems_patch':
            from n2_residue_term.n2_analyse import fit_record, source_timing
            nominal = load_record(row['root'], 'nominal', kind, row['frequency'], {})
            timing = source_timing(row['root'], meta, 'reference')
            m = dict(meta, source_t_p_s=timing['source_t_p_s'])
            def fit(r):
                d = r.data
                value = fit_record((d['u_time'], d['voltage'], d['i_time'], d['current'], None), m, (0, 4), row['frequency'])
                return dict(frequency=float(value['s'].imag/(2*np.pi)), alpha=float(-value['s'].real), window=value['window_s'])
        else:
            import rfx.ringdown as rd
            def fit(r):
                d = r.data
                t = d['u_time']
                y = np.column_stack((d['voltage'], np.interp(t, d['i_time'], d['current'])))
                bounds = meta['source_end_s'] + np.array([2, 8])/meta['alpha0_per_s']
                lo, hi = map(int, np.searchsorted(t, bounds))
                if hi > len(t) or hi-lo < 10:
                    raise ValueError('N-1 first identification window outside record')
                from n1_analyse import memory_plan
                dt = float(np.median(np.diff(t)))
                budget = 100*2**30
                rd.IDENTIFY_MEMORY_BOUND_BYTES = budget
                needed = memory_plan(rd, hi-lo, 2, dt, 12e9)
                centre = row['frequency']-.2e9
                window = y[lo:hi]
                baseband = needed >= budget
                if baseband:
                    window = window*np.exp(-2j*np.pi*centre*t[lo:hi])[:, None]
                model = rd.identify(window, dt, 0, len(window), freq_max=.4e9 if baseband else 12e9)
                poles = np.asarray(model.s)+(2j*np.pi*centre if baseband else 0)
                candidates = np.flatnonzero((abs(poles.imag/(2*np.pi)-row['frequency']) <= 50e6)
                                          & (-poles.real >= meta['alpha0_per_s']/2)
                                          & (-poles.real <= 2*meta['alpha0_per_s']))
                if not len(candidates):
                    raise ValueError('no N-1 passive pole in first window')
                k = candidates[np.argmax(np.asarray(model.amplitude)[candidates])]
                return dict(frequency=float(poles[k].imag/(2*np.pi)), alpha=float(-poles[k].real), route='baseband' if baseband else 'default', default_memory_bytes=needed, window=[float(t[lo]), float(t[hi-1])])
            nominal = load_record(row['root'], 'nominal', kind, row['frequency'], {})
        nominal_fit = fit(nominal)
    elif kind == 'tutorial_ring':
        import rfx.ringdown as rd
        from n7_ring.n7_analyse import identify_fit
        curve = min((c for c in meta['curves'] if c['kind'] == 'resonance'), key=lambda c: abs(c['Q']-1682))
        plan = meta['modes'][curve['mode']]['windows'][0]['window']
        def fit(r):
            f = identify_fit(rd, r.data['t'], r.data['ez'], plan, row['frequency'])
            return dict(frequency=f['f'], alpha=f['alpha'], window=f['window'])
        nominal_fit = fit(load_record(row['root'], 'nominal', kind, row['frequency'], {}))
    else:
        from lm_round5 import harminv_trace
        def fit(r):
            t = r.data['time_meep']
            keep = np.isclose(t, np.rint(t), rtol=0, atol=1e-8)
            f = harminv_trace(np.column_stack((t[keep], r.data['Ez'][keep])))
            return dict(frequency=f['frequency_meep']/TIME, alpha=f['alpha_meep']/TIME, window=f['window'])
        nominal_fit = fit(load_record(row['root'], 'nominal', kind, row['frequency'], {}))
    hw = nominal_fit['alpha']/(2*np.pi)
    for pair in pairs:
        p, m = [fit(r) for r in pair]
        fits.append(dict(plus=p, minus=m, delta_f=(p['frequency']-m['frequency'])/2,
                         half_width=hw, delta_f_over_HW=(p['frequency']-m['frequency'])/(2*hw)))
    return dict(nominal=nominal_fit, steps=fits)


def analyse(row, config):
    """Gate the h pair before opening the second step, then write all samples."""
    kind, rows, hpair = row['kind'], row['rows'], row['pair']
    base = dict(row=kind, verdict=EMPTY_NOTE, formulas=dict(s='abs(G_a-G_b)/abs(G_b)', epsilon_g='abs(G_h(T)-G_h(C5))/abs(G_h(C5))', bar_B='s <= 0.1*epsilon_g', reference='each pair cut at its shorter physical end', pole_shift='(f_plus-f_minus)/(2*HW), HW=f_nominal/(2*Q_nominal)'), floor_note=row['note'],
                floor_definition=NOTES.get(row['note']), manuscript_source=fingerprint(row['law']))
    if kind == 'openems_patch':
        gate = read(row['root']/'comparator.json')
        gate = dict(decided=gate, admitted=gate['passed'], status='passed' if gate['passed'] else 'comparator not validated')
    elif kind == 'tutorial_ring':
        gate = dict(admitted=row['meta']['reproduction']['comparator_passed'], status='N-7 reproduction')
    else:
        ends = row['comparator_ends']
        actual = [min(r.end, end) for r, end in zip(hpair, ends)]
        ref = pair_gradient(hpair, row['h'], actual)
        ratios = [abs(pair_gradient(hpair, row['h'], (r['T'], r['T']))-ref)/abs(ref)/((1+r['x'])*np.exp(-r['x'])) for r in rows]
        correction = config.get('corrections', {}).get(kind)
        if correction is not None:
            correction = dict(correction)
            correction['evidence'] = [fingerprint(p) for p in correction['evidence']]
            corrected_ends = correction['reference_ends']
            if len(corrected_ends) != 2 or any(end > r.end for r, end in zip(hpair, corrected_ends)):
                raise ValueError('correction reference ends exceed judging records')
            corrected_ref = pair_gradient(hpair, row['h'], corrected_ends)
            correction['ratios'] = [abs(pair_gradient(hpair, row['h'], (r['T'], r['T']))-corrected_ref)/abs(corrected_ref)/((1+r['x'])*np.exp(-r['x'])) for r in rows]
        gate = comparator(ratios, [r['ratio'] for r in rows], correction)
        gate.update(requested_reference_ends=ends, actual_reference_ends=actual,
                    judging_record_shorter=[r.end < end for r, end in zip(hpair, ends)])
    base['comparator'] = gate
    base['row_sources'] = [fingerprint(p) for p in row.get('sources', [])]
    table_floors = dict(openems_cavity='3.3e-3', openems_patch='1.5e-4', meep_q300='1.7e-7', meep_q1000='1.7e-7', meep_q2827='1.4e-8', tutorial_ring='not in Table I')
    base['Table_I_floor'] = table_floors[kind]
    base['Table_I_source'] = fingerprint(config['manuscript_tex']) if config.get('manuscript_tex') else None
    base['comparator_inputs'] = [fingerprint(p) for r in hpair for p in r.inputs]
    if not gate['admitted']:
        return dict(**base, samples=[dict(**r, admitted=False, status='comparator not validated; step pair not read', verdict=EMPTY_NOTE) for r in rows])
    record_config = row.get('record_config', config)
    small = [load_record(row['small_root'], tag, kind, row['frequency'], record_config) for tag in row['tags'][2:]]
    if kind == 'tutorial_ring':
        large = [load_record(row['root'], tag, kind, row['frequency'], config) for tag in row['tags'][:2]]
        small = hpair
        pairs = [large, small]
    else:
        pairs = [hpair, small]
    refs = [reference(pair, step) for pair, step in zip(pairs, (row['h'], row['small_h']))]
    shifts = pole_shifts(row, pairs)
    inputs = [fingerprint(p) for pair in pairs for rec in pair for p in rec.inputs]
    nominal = load_record(row['root'], 'nominal', kind, row['frequency'], record_config)
    inputs.extend(fingerprint(p) for p in nominal.inputs)
    samples = []
    for r in rows:
        T = r['T']
        values = [pair_gradient(pair, step, (T, T)) for pair, step in zip(pairs, (row['h'], row['small_h']))]
        index = 1 if kind == 'tutorial_ring' else 0
        metrics = step_metrics(*values, values[index], refs[index][0])
        conditions = [same_run(pair, step, T) for pair, step in zip(pairs, (row['h'], row['small_h']))]
        samples.append(dict(**r, **metrics, G_a=values[0], G_b=values[1], same_run=conditions,
                            admitted=metrics['bar_B_passed'] and all(c['passed'] for c in conditions), verdict=EMPTY_NOTE))
    return dict(**base, frequency=row['frequency'], steps=[row['h'], row['small_h']],
                references=[dict(gradient=g, physical_end=t) for g, t in refs],
                pole_shifts=shifts, acquisition_inputs=inputs,
                arithmetic=[dict(storage={k:str(v.dtype) for k,v in r.data.items()},
                                 solver_precision=r.evidence.get('precision'), metadata=r.meta) for pair in pairs for r in pair],
                samples=samples)


def clean(value):
    """Serialize numeric fields without silent NaN or complex loss."""
    if isinstance(value, dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, complex):
        return dict(real=value.real, imag=value.imag)
    return value


def emit(out, name, result):
    """Write JSON plus one CSV row per counted input T, retaining nested fields."""
    data = clean(result)
    (out/(name+'.json')).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    samples = data.get('samples') or [dict(status=data.get('status'), verdict=EMPTY_NOTE)]
    common = {k:v for k,v in data.items() if k != 'samples'}
    flat = [dict(common, **s) for s in samples]
    keys = list(dict.fromkeys(k for r in flat for k in r))
    with (out/(name+'.csv')).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k:json.dumps(v, ensure_ascii=False) if isinstance(v, (dict,list)) else v for k,v in r.items()} for r in flat)


def main():
    """Run selected row loaders; pending files produce explicit JSON/CSV refusals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--row', choices=ROWS, action='append')
    args = parser.parse_args()
    config = read(args.config)
    args.out.mkdir(parents=True, exist_ok=False)
    for kind in args.row or ROWS:
        try:
            row = globals()['load_'+kind](config)
            result = analyse(row, config)
        except FileNotFoundError as exc:
            result = dict(row=kind, status='waiting for records or evidence', reason=str(exc), verdict=EMPTY_NOTE)
        emit(args.out, kind, result)
        print(kind, result.get('status', result.get('comparator', {}).get('status')), flush=True)


if __name__ == '__main__':
    main()
