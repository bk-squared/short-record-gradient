"""Exact record endpoint via full checkpoint blocks plus an unpadded tail.

Research wrapper only. Native step and native result assembly are unchanged.
Avoid a branch in every timestep when only the final block needs truncation.
"""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from contextlib import contextmanager
import inspect


@contextmanager
def segmented_exact_tail():
    import jax
    import jax.numpy as jnp
    import rfx.nonuniform as nu
    import rfx.runners.nonuniform as runner
    original=nu.run_nonuniform;original_alias=runner.run_nonuniform
    signature=inspect.signature(original)
    def run(*args,**kwargs):
        bound=signature.bind(*args,**kwargs);bound.apply_defaults();kw=dict(bound.arguments)
        n=kw['n_steps'];chunk=kw['checkpoint_every']
        if chunk is None or not 0<chunk<n:return original(*args,**kwargs)
        assert kw['n_warmup']==0
        for key in ['checkpoint','checkpoint_every','n_warmup']:kw.pop(key)
        setup=nu._build_nu_scan(**kw);full=n//chunk*chunk;remainder=n-full
        indices=jnp.arange(n,dtype=jnp.int32);source=setup.src_waveforms
        def block(carry,xs):return jax.lax.scan(setup.step_fn,carry,xs)
        final,ys=jax.lax.scan(jax.checkpoint(block),setup.carry_init,
            (indices[:full].reshape(-1,chunk),source[:full].reshape(full//chunk,chunk,source.shape[1])))
        ys=ys.reshape((full,)+ys.shape[2:])
        if remainder:
            final,tail=jax.checkpoint(block)(final,(indices[full:],source[full:]))
            ys=jnp.concatenate([ys,tail],axis=0)
        return nu._assemble_nu_result(setup,final,ys)
    nu.run_nonuniform=runner.run_nonuniform=run
    try:yield
    finally:nu.run_nonuniform,runner.run_nonuniform=original,original_alias
