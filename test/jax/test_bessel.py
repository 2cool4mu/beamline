"""Test JAX Bessel function implementations against numpy/scipy versions"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
import scipy.special
from matplotlib import pyplot as plt

import beamline.jax.bessel as jbessel

NSAMP = 10_000


def test_plot_bessel(artifacts_dir: Path):
    x = jnp.geomspace(1e-10, 1e3, 1000)

    fig, ax = plt.subplots()

    for v in [0, 1, 2, 3, 4]:
        expected = scipy.special.jv(v, x)
        computed = jax.vmap(jbessel.jv, in_axes=(None, 0))(v, x)
        ax.plot(x, abs(expected - computed), ".", label=f"{v=}")

    ax.axhline(jnp.finfo("d").eps, color="gray", linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-20, 1e-12)
    ax.set_xlabel("x")
    ax.set_ylabel("|scipy - jax|")
    ax.legend(title=r"Bessel $J_v(x)$")
    fig.savefig(artifacts_dir / "bessel_jv_difference.png")


# We don't need very large orders for RF cavities
@pytest.mark.parametrize("v", range(-2, 5))
def test_jax_bessel_jv(v: int):
    x = jnp.geomspace(1e-10, 1e3, NSAMP).at[0].set(0.0)
    expected = scipy.special.jv(v, x)
    actual = jax.vmap(jbessel.jv, in_axes=(None, 0))(v, x)
    assert actual == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("v", range(5))
def test_jax_bessel_jvprime(v: int):
    x = jnp.geomspace(1e-10, 1e3, NSAMP).at[0].set(0.0)
    expected = scipy.special.jvp(v, x)
    jv_func = partial(jbessel.jv, v)
    actual = jax.vmap(jax.grad(jv_func))(x)
    assert actual == pytest.approx(expected, abs=3e-14)


@pytest.mark.parametrize("v", [1, 2])
def test_jv_over_z(artifacts_dir, v: int):
    """Study of jv(z)/z

    Unlike in numpy case, this seems to be stable at small z
    """

    cutoff = 1e-8
    z = jnp.geomspace(1e-4 * cutoff, 1e1 * cutoff, 100)

    jvz = jax.vmap(jbessel.jv, in_axes=(None, 0))(v, z) / z
    asym = jnp.pow(z, v - 1) / (2**v * jbessel.gamma(v + 1))

    fig, ax = plt.subplots()
    ax.plot(z, jvz - asym, label="jv(z)/z - asym")
    ax.legend()
    ax.set_xscale("log")
    fig.savefig(artifacts_dir / f"jv_over_z_v{v}.png")


@pytest.mark.parametrize("v", range(-4, 6))
def test_jv_static_order(v: int):
    """A Python int order (static dispatch) against scipy, values and derivatives,
    at negative x too"""
    x = jnp.concatenate(
        [-jnp.geomspace(1e-10, 1e3, NSAMP), jnp.geomspace(1e-10, 1e3, NSAMP)]
    )
    x = x.at[0].set(0.0)
    f = partial(jbessel.jv, v)
    assert jax.vmap(f)(x) == pytest.approx(scipy.special.jv(v, x), abs=1e-14)
    assert jax.vmap(jax.grad(f))(x) == pytest.approx(scipy.special.jvp(v, x), abs=3e-14)
    # second derivative: J'' = (J_{v-2} - 2 J_v + J_{v+2}) / 4
    assert jax.vmap(jax.grad(jax.grad(f)))(x) == pytest.approx(
        scipy.special.jvp(v, x, 2), abs=1e-13
    )


@pytest.mark.parametrize("f", ["j0", "j1"])
def test_j0_j1_shortcuts(f: str):
    """j0 and j1 agree with the traced-order jv, also in forward and reverse mode"""
    x = jnp.linspace(-40.0, 40.0, 4001)
    fn = getattr(jbessel, f)
    v = int(f[1])
    assert jax.vmap(fn)(x) == pytest.approx(scipy.special.jv(v, x), abs=1e-14)
    _, t = jax.jvp(jax.vmap(fn), (x,), (jnp.ones_like(x),))
    assert t == pytest.approx(scipy.special.jvp(v, x), abs=3e-14)
    assert jax.vmap(jax.grad(fn))(x) == pytest.approx(t, abs=0, rel=0)
