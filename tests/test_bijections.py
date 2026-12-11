"""Laws every ``AbstractBijection`` must satisfy.

  1. round trip        f⁻¹(f(x)) == x  and  f(f⁻¹(y)) == y
  2. identity at init  from_unconstrained(0) == id  /  fresh vector module == id
  3. orientation       det Df(x) > 0 — scalar case: f'(x) > 0
  4. finiteness        f, f⁻¹ finite on the working domain
  5. jacobian          Df⁻¹(f(x)) · Df(x) == I
  6. parameter count   a scalar bijection's num_trainable_params is its num_params
  7. trainability      the gradient of a fit-to-target loss is finite, and one small
                       SGD step along it lowers the loss

What gets tested is declared in ``tests/registry.py``; how instances are drawn is
in ``tests/strategies.py``.  Two test styles are used deliberately:

* ``@pytest.mark.parametrize(name) + @given(st.data())`` — one pytest ID per
  bijection, draws labeled.  Needed because ``@given`` binds its strategy at
  decoration time while ``name`` only exists at collection time (same shape as
  TFP's ``testBijector``).
* ``@given(f=any_scalar_bijection())`` + ``@example(...)`` — for laws on
  measure-zero sets where pinned regression inputs matter more than per-bijection
  IDs; ``st.data`` tests cannot take ``@example``. Used in ``test_splines.py``.

Spline-specific laws (knots, tails, join regularity) live in ``test_splines.py``.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest
from deep_isochron.model.invertible import AbstractBijection, SequentialINN
from hypothesis import given, strategies as st
from jaxtyping import Array, Float

from tests.helpers import (
    assert_close,
    inverse_jacobian_product,
    jacobian_dets,
    roundtrip,
    TOL,
)
from tests.registry import SCALAR_TEMPLATES, VECTOR_BUILDERS
from tests.strategies import (
    any_spline_template,
    perturb,
    point_batches,
    scalar_bijections,
    vector_bijections,
)


SCALAR_IDS = list(SCALAR_TEMPLATES)
ROUND_TRIP_TEMPLATES = {name: st.just(t) for name, t in SCALAR_TEMPLATES.items()} | {
    "any_spline": any_spline_template()
}
"""The templates of the round-trip law: each registry template, and a spline of any
class with a drawn bin count and range."""
VECTOR_IDS = list(VECTOR_BUILDERS)


# ---------------------------------------------------------------- scalar laws -----
@pytest.mark.parametrize("name", SCALAR_IDS)
def test_scalar_identity_at_zero(name):
    """``from_unconstrained(0)`` is the identity on ``[-4, 4]`` to
    ``TOL["identity"]``."""
    f = SCALAR_TEMPLATES[name].identity_like()
    x = jnp.linspace(-4, 4, 41)
    assert_close(
        jax.vmap(f)(x),
        x,
        atol=TOL["identity"],
        msg=f"{name}: from_unconstrained(0) != id",
    )


@pytest.mark.parametrize("name", SCALAR_IDS)
def test_scalar_num_params_matches_leaves(name):
    """A standalone scalar bijection's raw vector is exactly its trainable state."""
    t = SCALAR_TEMPLATES[name]
    assert t.num_trainable_params == t.num_params


@pytest.mark.parametrize("name", list(ROUND_TRIP_TEMPLATES))
@given(data=st.data())
def test_scalar_round_trip(name, data):
    """``f⁻¹∘f`` and ``f∘f⁻¹`` return a drawn batch to ``TOL["scalar_roundtrip"]``, and
    the forward values are finite, over drawn raw parameters, for every registry
    template and for a spline whose class, bin count and range are drawn."""
    template = data.draw(ROUND_TRIP_TEMPLATES[name], label="template")
    f = data.draw(scalar_bijections(template), label="bijection")
    x = data.draw(point_batches(1), label="x")[:, 0]
    y, x_rt, y_rt = roundtrip(f, x)
    assert jnp.all(jnp.isfinite(y)), f"{name}: forward not finite"
    assert_close(
        x_rt,
        x,
        rtol=TOL["scalar_roundtrip"],
        atol=TOL["scalar_roundtrip"],
        msg=f"{name}: f⁻¹∘f",
    )
    assert_close(
        y_rt,
        x,
        rtol=TOL["scalar_roundtrip"],
        atol=TOL["scalar_roundtrip"],
        msg=f"{name}: f∘f⁻¹",
    )


@pytest.mark.parametrize("name", SCALAR_IDS)
@given(data=st.data())
def test_scalar_strictly_increasing(name, data):
    """``f'(x) > 0`` on a drawn batch over drawn raw parameters."""
    f = data.draw(scalar_bijections(SCALAR_TEMPLATES[name]), label="bijection")
    x = data.draw(point_batches(1), label="x")[:, 0]
    assert jnp.all(jax.vmap(jax.grad(f))(x) > 0), f"{name}: non-positive derivative"


@pytest.mark.parametrize("name", SCALAR_IDS)
@given(data=st.data())
def test_scalar_jacobian_consistent_with_inverse(name, data):
    """``f'(x) · (f⁻¹)'(f(x)) == 1`` to ``TOL["jacobian"]`` on a drawn batch."""
    f = data.draw(scalar_bijections(SCALAR_TEMPLATES[name]), label="bijection")
    x = data.draw(point_batches(1), label="x")[:, 0]
    dfdx = jax.vmap(f.jacobian)(x)
    dinv_dy = jax.vmap(jax.grad(f.inverse))(jax.vmap(f)(x))
    assert_close(
        dfdx * dinv_dy,
        jnp.ones_like(x),
        rtol=TOL["jacobian"],
        atol=TOL["jacobian"],
        msg=f"{name}: f'·(f⁻¹)' != 1",
    )


# ---------------------------------------------------------------- vector laws -----
@pytest.mark.parametrize("name", VECTOR_IDS)
def test_vector_identity_at_init(name, key):
    """Universal: every vector bijection is the identity map when freshly built."""
    f = VECTOR_BUILDERS[name](key)
    x = jax.random.normal(jax.random.key(1), (32, f.dim))
    assert_close(
        jax.vmap(f)(x),
        x,
        atol=TOL["identity"],
        msg=f"{name}: init",
    )


@pytest.mark.parametrize("name", VECTOR_IDS)
@given(data=st.data())
def test_vector_round_trip_random_weights(name, data):
    """Both round trips hold to ``TOL["vector_roundtrip"]`` for a perturbed vector
    bijection on a drawn batch, with finite forward values."""
    f = data.draw(vector_bijections(name), label="bijection")
    x = data.draw(point_batches(f.dim), label="x")
    y, x_rt, y_rt = roundtrip(f, x)
    assert jnp.all(jnp.isfinite(y)), f"{name}: forward not finite"
    assert_close(
        x_rt,
        x,
        rtol=TOL["vector_roundtrip"],
        atol=TOL["vector_roundtrip"],
        msg=f"{name}: f⁻¹∘f",
    )
    assert_close(
        y_rt,
        x,
        rtol=TOL["vector_roundtrip"],
        atol=TOL["vector_roundtrip"],
        msg=f"{name}: f∘f⁻¹",
    )


@pytest.mark.parametrize("name", VECTOR_IDS)
@given(data=st.data())
def test_vector_orientation_preserving(name, data):
    """Every vector bijection is orientation-preserving at every point of its parameter
    space (the former ``InvertibleLinear``, an unconstrained matrix, was the one
    exception and was removed for that reason)."""
    f = data.draw(vector_bijections(name), label="bijection")
    x = data.draw(point_batches(f.dim), label="x")
    dets = jacobian_dets(f, x)
    assert jnp.all(dets > 0), f"{name}: det Df <= 0 (min {float(dets.min()):.3e})"


@pytest.mark.parametrize("name", VECTOR_IDS)
@given(data=st.data())
def test_vector_jacobian_consistent_with_inverse(name, data):
    """``Df⁻¹(f(x)) · Df(x) == I`` to ``TOL["jacobian"]`` on a drawn batch."""
    f = data.draw(vector_bijections(name), label="bijection")
    x = data.draw(point_batches(f.dim), label="x")
    P = inverse_jacobian_product(f, x)
    assert_close(
        P,
        jnp.broadcast_to(jnp.eye(f.dim), P.shape),
        rtol=TOL["jacobian"],
        atol=TOL["jacobian"],
        msg=f"{name}: Df⁻¹·Df != I",
    )


@given(data=st.data())
def test_sequential_inn_composes_inverse(data):
    """A chain of three dim-2 layers round-trips to ``TOL["vector_roundtrip"]``, so
    ``SequentialINN.inverse`` undoes the members in reverse order. The three dim-2
    layers are mildly perturbed: every layer alone round-trips to about 1e-10, but a
    chain of aggressively perturbed layers amplifies that by its Lipschitz constant,
    with intermediate values near 1e2, which is conditioning rather than
    composition."""
    names = [n for n in VECTOR_IDS if VECTOR_BUILDERS[n](jax.random.key(0)).dim == 2]
    chosen = data.draw(
        st.lists(st.sampled_from(names), min_size=3, max_size=3, unique=True),
        label="layers",
    )
    layers = [data.draw(vector_bijections(n, scale=0.1), label=n) for n in chosen]
    f = SequentialINN(layers)
    x = data.draw(point_batches(2), label="x")
    _, x_rt, _ = roundtrip(f, x)
    assert_close(x_rt, x, rtol=TOL["vector_roundtrip"], atol=TOL["vector_roundtrip"])


# -------------------------------------------------------------- trainability ------
def _assert_gradient_step_lowers_loss(
    f: AbstractBijection,
    loss: Callable[[AbstractBijection], Float[Array, ""]],
    name: str,
):
    """The gradient of `loss` at `f` has only finite leaves, and one SGD step of
    ``1e-2`` along it lowers `loss`."""
    params, static = eqx.partition(f, eqx.is_inexact_array)
    grads = eqx.filter_grad(loss)(f)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)), (
        f"{name}: non-finite grad"
    )
    opt = optax.sgd(1e-2)
    updates, _ = opt.update(
        eqx.filter(grads, eqx.is_inexact_array), opt.init(params), params
    )
    g = eqx.combine(eqx.apply_updates(params, updates), static)
    assert loss(g) < loss(f), f"{name}: a small gradient step did not decrease the loss"


@pytest.mark.parametrize("name", SCALAR_IDS)
def test_true_gradient_step_decreases_loss(name):
    """Gradients flow through ``constrain`` to ``raw``: one SGD step on a fit-to-target
    loss is finite and lowers the loss."""
    f = SCALAR_TEMPLATES[name].from_unconstrained(
        0.3 * jax.random.normal(jax.random.key(0), (SCALAR_TEMPLATES[name].num_params,))
    )
    x = jnp.linspace(-1.5, 1.5, 16)
    target = 1.3 * x + 0.2  # a map the templates can approach but not represent exactly

    def loss(m: AbstractBijection) -> Float[Array, ""]:
        return jnp.mean((jax.vmap(m)(x) - target) ** 2)

    _assert_gradient_step_lowers_loss(f, loss, name)


@pytest.mark.parametrize("name", VECTOR_IDS)
def test_vector_gradient_step_decreases_loss(name):
    """Gradients through every vector bijection are finite and usable: on perturbed
    weights, one SGD step on a fit-to-target loss over a batch of 16 points lowers the
    loss."""
    f = perturb(VECTOR_BUILDERS[name](jax.random.key(0)), jax.random.key(1), scale=0.3)
    x = jax.random.normal(jax.random.key(2), (16, f.dim))
    # reversing the coordinates reverses orientation, which no vector bijection here can
    target = 1.3 * x[:, ::-1] + 0.2

    def loss(m: AbstractBijection) -> Float[Array, ""]:
        return jnp.mean((jax.vmap(m)(x) - target) ** 2)

    _assert_gradient_step_lowers_loss(f, loss, name)
