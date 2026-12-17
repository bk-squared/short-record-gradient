'Reference pole identification and extrapolation on windowed records.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['n3-reference-ident-sha'])
import argparse
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
BASEBAND_HZ = 0.4e9
IDENT_SHA = _public_input('n3-reference-ident-sha')
def write_json(path, value):
    """Write strict JSON, converting numpy scalars and arrays."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list, np.ndarray)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')

def identification_worker(a):
    """Run only public rfx identification in this isolated interpreter."""
    import rfx.ringdown as rd
    from rfx.ringdown._pencil import IdentificationMemoryRefused
    y = np.load(a.worker_input, mmap_mode='r')
    factors, nd = rd.decimation_plan(len(y), a.dt, a.freq_max)
    try:
        rd._check_identification_memory(len(y), (nd, y.shape[1]), bound=1.,
                                        pencil_parameter=rd.PENCIL_PARAMETER)
    except IdentificationMemoryRefused as e:
        planning = {k: getattr(e,k) for k in ('needed_bytes','n_win','Nd','C','L','M','k')}
    planning.update(decimation_factors=factors, pencil_shape=[planning['M'], planning['L']*planning['C']])
    print('IDENTIFICATION_PLAN', json.dumps(planning), flush=True)
    write_json(a.worker_output, dict(planning=planning, status='planned'))
    gate = (100 if a.full_band else 16)*2**30
    if planning['needed_bytes'] >= gate:
        raise RuntimeError(f'identification memory gate: {planning["needed_bytes"]} >= {gate}')
    if a.plan_only:
        return
    rd.IDENTIFY_MEMORY_BOUND_BYTES = (110 if a.full_band else 16)*2**30
    started = time.perf_counter()
    model = rd.identify(y, a.dt, 0, len(y), freq_max=a.freq_max)
    poles = [dict(alpha_per_s=-s.real, frequency_hz=s.imag/(2*np.pi), amplitude=amp)
             for s, amp in zip(model.s, model.amplitude)]
    result = dict(planning=planning, status='identified', poles=poles,
                  wall_s=time.perf_counter()-started,
                  peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  rank=model.rank, decimated_length=model.n_decimated,
                  decimation_factors=model.factors, growing_discarded=model.n_growing_discarded,
                  invalid=model.n_invalid, guard_dropped=model.n_guard_dropped,
                  identification_rfx_commit=IDENT_SHA)
    write_json(a.worker_output, result)
    print('IDENTIFICATION_DONE', json.dumps(result), flush=True)

def identify_window(y, dt, te, alpha0, bounds, centre, out, label, full_band=False):
    """Mix an absolute-time window and use public rfx in a separate process."""
    lo, hi = [math.ceil((te+b/alpha0)/dt) for b in bounds]
    if not 0 <= lo < hi <= len(y):
        raise ValueError(f'window {lo}:{hi} outside record of {len(y)}')
    target = out/(label+'.json')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'window.npy'
        win = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64 if full_band else np.complex128,
                                       shape=(hi-lo, y.shape[1]))
        for start in range(lo, hi, 65536):
            stop = min(start+65536, hi)
            values = y[start:stop]
            if not full_band:
                values = values*np.exp(-2j*np.pi*centre*np.arange(start,stop)*dt)[:,None]
            win[start-lo:stop-lo] = values
        win.flush()
        del win
        env = dict(os.environ, PYTHONPATH=os.environ['N9_IDENT_PYTHONPATH'])
        command = [os.environ.get('IDENTIFICATION_PYTHON', sys.executable), str(Path(__file__).resolve()), '--worker-input', str(path),
                   '--worker-output', str(target), '--n3-reference-ident-sha', IDENT_SHA, '--dt', str(dt), '--freq-max', str(12e9 if full_band else BASEBAND_HZ)]
        if full_band:
            command.append('--full-band')
        subprocess.run(command, env=env, check=True)
    result = json.loads(target.read_text())
    result.update(window_steps=[lo,hi], window_alpha0=bounds, mixing_centre_hz=centre,
                  absolute_time_mixing=True)
    write_json(target, result)
    return result

def select_pole(result, expected_if, alpha0, centre):
    ''
    candidates = [p for p in result['poles'] if abs(p['frequency_hz']-expected_if)<=50e6
                  and alpha0/2<=p['alpha_per_s']<=2*alpha0]
    candidates.sort(key=lambda p:p['amplitude'], reverse=True)
    if not candidates or (len(candidates)>1 and candidates[1]['amplitude']>=candidates[0]['amplitude']/2):
        return dict(status='cannot judge', candidates=candidates)
    return dict(status='selected', **candidates[0], physical_frequency_hz=centre+candidates[0]['frequency_hz'])
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker-input', type=Path)
    p.add_argument('--worker-output', type=Path)
    p.add_argument('--dt', type=float)
    p.add_argument('--freq-max', type=float)
    p.add_argument('--full-band', action='store_true')
    p.add_argument('--plan-only', action='store_true')
    identification_worker(p.parse_args())
