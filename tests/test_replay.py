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
    saved = load_reference(path)
    assert saved.converged is None
    np.testing.assert_array_equal(saved.membership, [True, True])
    np.testing.assert_allclose(saved.phase, [0.0, 0.25])
    with pytest.raises(ValueError, match="Stale"):
        load_reference(path, expected=other.inputs)
    with pytest.raises(FileNotFoundError):
        load_reference(tmp_path / "absent.npz")


@pytest.mark.protects(
    "incompatible coordinates or a mismatched orbit corrupt phase error"
)
def test_reference_conventions_and_system(tmp_path, monkeypatch):
    """A coherent different system warns while incompatible fields cannot be scored."""
    from copy import replace

    from deep_isochron.experiment import compose, validation

    cfg = compose("data=bautin")
    ref = compute_reference(SYSTEM, jnp.array([[1.0, 0.0]]))
    for key, value in (("units", "radians"), ("coordinates", "latent"), ("samples", 3)):
        with pytest.raises(ValueError, match="Convert|Inconsistent"):
            replace(ref, inputs={**ref.inputs, key: value}).check()
    cfg.validation.phase.path = str(save_reference(ref, tmp_path))
    cfg.validation.phase.enabled = True
    with pytest.warns(UserWarning, match="differs"):
        restored = validation.prepare_reference(cfg)
    assert restored.identity == ref.identity

    def unexpected(*args, **kwargs):
        """Any access with monitoring disabled would be a regression."""
        pytest.fail("disabled reference accessed")

    monkeypatch.setattr(validation, "compute_reference", unexpected)
    monkeypatch.setattr(validation, "load_reference", unexpected)
    cfg = compose("data=bautin")
    assert validation.prepare_reference(cfg) is None
    cfg.validation.phase.path = "missing.npz"
    assert validation.prepare_reference(cfg) is None
