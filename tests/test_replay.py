"""Reference persistence and repeatable validation."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from deep_isochron.experiment import compute_reference, load_reference, save_reference


SYSTEM = {"_target_": "deep_isochron.systems.HopfNormalForm", "a": 1.0, "w": 2.0}


@pytest.mark.protects("a stale reference would change the region being scored")
def test_reference_identity(tmp_path: Path) -> None:
    """Changing one grid leaves its predecessor available for replay."""
    x = jnp.asarray([[1.0, 0.0], [0.0, 1.0]])
    ref = compute_reference(SYSTEM, x)
    other = compute_reference(SYSTEM, x[:1])
    path = save_reference(ref, tmp_path)
    assert path != save_reference(other, tmp_path)
    np.testing.assert_allclose(load_reference(path).phase, [0.0, 0.25])
    with pytest.raises(ValueError, match="Stale"):
        load_reference(path, expected=other.inputs)
    with pytest.raises(FileNotFoundError):
        load_reference(tmp_path / "absent.npz")
