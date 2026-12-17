"""Evaluate the square filter at its starting design."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Environment variables include R28_OUT.")
    parser.parse_args()

    import sys as _public_sys
    from pathlib import Path as _PublicPath
    _public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
    _public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
    import os,json
    from pathlib import Path
    import jax
    jax.config.update('jax_enable_x64',False)
    from r28_tp2_common import write
    from r28_tp2_scene import build
    from r28_tp2_measure import Measures,failed
    out=Path(os.environ['R28_OUT'])
    f=json.loads(Path(__file__).with_name('frozen_r27.json').read_text())
    assert jax.__version__=='0.10.2' and jax.default_backend()=='gpu'
    scene=build();assert scene[1]['dt_s']==f['dt_s'];write(out/'scene.json',scene[1])
    u=f['u0']+(f['alpha_q_per_s']-f['delta0_measured_per_s'])/f['ddelta_du_per_s']
    r=Measures(scene,out,f['bins_float32_hz']).truth([f['s0'],u],'start',f['tau_q_s'],f['fc_hz'],f['HWHM_q_hz'])
    r.update(delta_over_frozen_alpha=r['delta_per_s']/f['alpha_q_per_s'],centre_minus_fc_linewidths=(r['centre_hz']-f['fc_hz'])/(2*f['HWHM_q_hz']),failed_conditions=failed(r['conditions']))
    write(out/'start_truth.json',r)
    write(out/'start_gate.json',dict(conditions=r['conditions'],failed_conditions=r['failed_conditions'],stop_required=bool(r['failed_conditions']),delta_over_frozen_alpha=r['delta_over_frozen_alpha'],delta_over_alpha=r['delta_over_alpha'],centre_minus_fc_linewidths=r['centre_minus_fc_linewidths']))
    print('R28_START_GATE',json.dumps(json.loads((out/'start_gate.json').read_text())),flush=True)
    if r['failed_conditions']:print('R28_STOP start-truth condition failed',flush=True)


if __name__ == "__main__":
    main()
