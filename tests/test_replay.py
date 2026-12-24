"""Reference persistence and repeatable validation."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from deep_isochron.experiment import build_reference, load_reference, save_reference


SYSTEM = {"_target_": "deep_isochron.systems.HopfNormalForm", "a": 1.0, "w": 2.0}


@pytest.mark.protects("a stale reference would change the region being scored")
def test_reference_identity(tmp_path: Path) -> None:
    """Changing one grid leaves its predecessor available for replay."""
    x = jnp.asarray([[1.0, 0.0], [0.0, 1.0]])
    ref = build_reference(dict(system=SYSTEM, points=x))
    other = build_reference(dict(system=SYSTEM, points=x[:1]))
    path = save_reference(ref, tmp_path)
    assert path != save_reference(other, tmp_path)
    saved = load_reference(path)
    assert saved.converged is None
    np.testing.assert_array_equal(saved.in_basin, [True, True])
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
    ref = build_reference(dict(system=SYSTEM, points=jnp.array([[1.0, 0.0]])))
    for key, value in (("units", "radians"), ("coordinates", "latent"), ("samples", 3)):
        with pytest.raises(ValueError, match="Convert|Inconsistent"):
            replace(ref, inputs={**ref.inputs, key: value}).check()
    cfg.validation.monitors.phase.path = str(save_reference(ref, tmp_path))
    cfg.validation.monitors.phase.enabled = True
    with pytest.warns(UserWarning, match="differs"):
        restored = validation.prepare_reference(cfg)
    assert restored.identity == ref.identity

    def unexpected(*args, **kwargs):
        """Any access with monitoring disabled would be a regression."""
        pytest.fail("disabled reference accessed")

    monkeypatch.setattr(validation, "build_reference", unexpected)
    monkeypatch.setattr(validation, "load_reference", unexpected)
    cfg = compose("data=bautin")
    assert validation.prepare_reference(cfg) is None
    cfg.validation.monitors.phase.path = "missing.npz"
    assert validation.prepare_reference(cfg) is None


@pytest.mark.protects("a damaged run archive would silently change validation")
def test_archived_reference(tmp_path: Path) -> None:
    """Reuse a moved source locally and reject corrupted readings before replay."""
    from deep_isochron.experiment import compose, validation

    ref = build_reference(dict(system=SYSTEM, points=[[1.0, 0.0]]))
    cfg = compose("validation.monitors.phase.enabled=true")
    path = save_reference(ref, tmp_path)
    cfg.validation.monitors.phase.path = str(tmp_path / "gone" / path.name)
    with pytest.warns(UserWarning, match="differs"):
        restored = validation.prepare_reference(cfg, tmp_path)
    assert restored is not None and restored.identity == ref.identity
    with np.load(path) as arrays:
        payload = dict(arrays)
    payload["phase"] += 0.125
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="Damaged"):
        validation.prepare_reference(cfg, tmp_path)
