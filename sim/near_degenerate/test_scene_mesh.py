"""Check the millimetre builder against the original node ranges."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    import pytest

    raise SystemExit(pytest.main([__file__]))
import json
from pathlib import Path
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)
import scene_mesh as mesh
import cavity_scene as old

PLAN = Path(__file__).resolve().parent / "designs.json"


def objects(x):
    if isinstance(x, dict):
        if "port_y_mm" in x:
            yield x
        else:
            for value in x.values():
                yield from objects(value)
    elif isinstance(x, list):
        for value in x:
            yield from objects(value)


@pytest.mark.parametrize("p", list(objects(json.loads(PLAN.read_text()))))
def test_matches_stored(p):
    original = old.build(p)
    q = dict(p)
    q["block"] = tuple(v * 0.5 for pair in p["block"][:2] for v in pair)
    actual = mesh.build(q, 0.5)
    assert actual.grid_shape == original.grid_shape
    assert np.array_equal(actual.port_cells, original.port_cells)
    for a, b in zip(actual.indices, original.indices):
        assert np.array_equal(a, b)
    assert np.array_equal(actual.base_eps, original.base_eps)
    assert actual.sigma == original.sigma
    assert np.array_equal(actual.freqs, original.freqs)


def test_nonintegral_box_refused():
    with pytest.raises(ValueError, match="integer multiple"):
        mesh.build(mesh.Params(a_mm=24.1), 0.5)
