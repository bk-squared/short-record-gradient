"""Simulation input or post-processing routine."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['round38-reread-input-1'])
import json, math, sys
from pathlib import Path
import numpy as np
Z0 = 50.; KS = [1.0, 1.5, 2.0, 3.0, 6.6]; KNEW = 4.6
zc = lambda x: complex(x['re'], x['im']) if isinstance(x, dict) else complex(x)
def J3(z): return float(-np.sum(np.log(np.abs(z)**2)))


def vi(raw, h):
    out = []
    for a in (0, 5):
        x = np.asarray(raw[:, a:a+5], float)
        out += [-x[:, 0]*h, (x[:, 1]-x[:, 2])*h-(x[:, 3]-x[:, 4])*h]
    return np.stack(out, 1)
def dft_snap(data, dt, f, stops):
    acc = np.zeros((len(f), 4), complex); snaps = {}; stops = sorted(set(stops)); j = 0; lo = 0
    while j < len(stops):
        hi = min(lo+16384, stops[j])
        acc += np.exp(-2j*np.pi*np.asarray(f)[:, None]*np.arange(lo, hi)*dt)@data[lo:hi]*dt; lo = hi
        while j < len(stops) and lo == stops[j]: snaps[stops[j]] = acc.copy(); j += 1
    return snaps
def sp(acc, f, dt):
    h = np.exp(1j*np.pi*np.asarray(f)*dt); a1 = acc[:, 0]+Z0*acc[:, 1]*h
    return (acc[:, 0]-Z0*acc[:, 1]*h)/a1, (acc[:, 2]-Z0*acc[:, 3]*h)/a1
def points_rfx():
    D = PH/'scan_rfx'/'results'
    for pj in sorted(D.glob('u*_point.json')):
        r = json.loads(pj.read_text())
        if 'failure' in r: continue
        lab = r['label']; sc = json.loads((D/f'{lab}_scene.json').read_text())['info']; dt = r['dt_s']; assert dt == sc['dt_s']
        z = np.load(D/f'{lab}_truth.npz', mmap_mode='r'); data = vi(z['raw'], sc['dx_m']); q = r['q']
        tp = r['J_T'][0]['T_absolute_s']-r['J_T'][0]['k']*q['tau_q_s']
        Ns = {e['k']: e['samples'] for e in r['J_T']}; Ns[KNEW] = math.ceil((tp+KNEW*q['tau_q_s'])/dt); assert Ns[KNEW] <= len(data)
        fb = np.array(r['bins_hz']); fp = q['fc_hz']+np.linspace(-1, 1, 401)*q['HWHM_q_hz']
        sb = dft_snap(data, dt, fb, list(Ns.values())); spb = dft_snap(data, dt, fp, list(Ns.values()))
        chk = max(float(np.max(abs(sp(sb[Ns[e['k']]], fb, dt)[1]-np.array([zc(x) for x in e['S21']]))/abs(np.array([zc(x) for x in e['S21']]))))
                  for e in r['J_T'])
        yield r, chk, {k: (J3(sp(sb[N], fb, dt)[1]), float(np.min(abs(sp(spb[N], fp, dt)[1])**2))) for k, N in Ns.items()}


def read_table(path): return np.loadtxt(path, comments='%')
def dft(t, y, freqs, T=None):
    t = np.asarray(t, float); y = np.asarray(y, float); freqs = np.atleast_1d(np.asarray(freqs, float))
    keep = np.ones(len(t), bool) if T is None else t <= T
    tt = t[keep]; yy = y[keep]; dt = float(np.median(np.diff(t))); out = np.zeros(len(freqs), complex)
    for s in range(0, len(tt), 4096):
        out += np.exp(-2j*np.pi*freqs[:, None]*tt[None, s:s+4096])@yy[s:s+4096]
    return dt*out
def points_openems():
    D = PH/'scan_openems'/'results'
    for d in sorted(p for p in D.glob('u*') if p.is_dir()):
        r = json.loads((d/'point.json').read_text())
        if 'failure' in r: continue
        m = json.loads((d/'meta.json').read_text()); rec = {}
        for k, name in [('u1', 'port_ut_1'), ('i1', 'port_it_1'), ('u2', 'port_ut_2'), ('i2', 'port_it_2')]:
            a = read_table(d/'long'/name); rec[k+'_t'] = a[:, 0]; rec[k] = a[:, 1]
        q = r['q']; tp = m['pulse_peak']['t_peak_s']; fb = np.array(r['bins_hz']); fp = q['fc_hz']+np.linspace(-1, 1, 401)*q['HWHM_q_hz']
        def s21(f, T):
            v1, i1, v2, i2 = (dft(rec[k+'_t'], rec[k], f, T) for k in ('u1', 'i1', 'u2', 'i2'))
            return (v2-Z0*i2)/(v1+Z0*i1)
        chk = max(float(np.max(abs(s21(fb, tp+e['k']*q['tau_q_s'])-np.array([zc(x) for x in e['S21']]))/abs(np.array([zc(x) for x in e['S21']]))))
                  for e in r['J_T'])
        yield r, chk, {k: (J3(s21(fb, tp+k*q['tau_q_s'])), float(np.min(abs(s21(fp, tp+k*q['tau_q_s']))**2))) for k in KS+[KNEW]}


def points_meep():
    import r32_meep_scene as sc, r29_openems as ro
    def s21(rec, f, T=None):
        I = ro.dft(rec['i_src_t'], rec['i_src'], f, T); V2 = ro.dft(rec['v2_t'], rec['v2'], f, T)
        return 2*V2/(50.*I)
    for pj in sorted((PH/'scan_meep_formC'/'results').glob('u*/point.json')):
        r = json.loads(pj.read_text()); src = PH/'scan_meep'/'results'/pj.parent.name
        meta = json.loads((src/'meta.json').read_text())
        with np.load(src/'long'/'raw_record.npz') as raw:
            rec = {key: raw[key] for key in ('v1', 'v2', 'i_src', 'v1_t', 'v2_t', 'i_src_t')}
        rec = sc.port_voltage_form_c(rec, meta['solver_dt_s']); q = r['q']; fb = np.array(r['bins_hz'])
        fp = q['fc_hz']+np.linspace(-1, 1, 401)*q['HWHM_q_hz']
        tp = r['J_T'][0]['T_absolute_s']-r['J_T'][0]['k']*q['tau_q_s']
        chk = max(float(np.max(abs(s21(rec, fb, e['T_absolute_s'])-np.array([zc(x) for x in e['S21']]))/abs(np.array([zc(x) for x in e['S21']]))))
                  for e in r['J_T'])
        Ts = {e['k']: e['T_absolute_s'] for e in r['J_T']}; Ts[KNEW] = tp+KNEW*q['tau_q_s']
        yield r, chk, {k: (J3(s21(rec, fb, T)), float(np.min(abs(s21(rec, fp, T))**2))) for k, T in Ts.items()}

def main():
    import argparse
    global PH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=["rfx", "meep", "openems"])
    args = parser.parse_args()
    solver = args.solver
    PH = Path(_public_input('round38-reread-input-1'))
    H = PH.parent
    out = []

    for r, chk, vals in {'rfx': points_rfx, 'openems': points_openems, 'meep': points_meep}[solver]():
        if chk > 1e-9: raise SystemExit(f"{r.get('label', r['u'])}: stored S21 not reproduced ({chk:.2e}); stop")
        out.append(dict(u=r['u'], delta_over_alpha=r['delta_over_alpha'], reproduce_max_rel=chk,
                        J={str(k): v[0] for k, v in vals.items()}, minS21sq={str(k): v[1] for k, v in vals.items()}))
        print(solver, r['u'], f'reproduce {chk:.1e}', flush=True)
    if len(out) != 18: raise ValueError('Expected 18 points')
    (H/solver).mkdir(exist_ok=True); json.dump(out, open(H/solver/'points.json', 'w'), indent=1)


if __name__ == "__main__":
    main()
