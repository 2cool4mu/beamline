"""Tests for stochastic energy-loss propagation (``stochastic_solve``).

Covers an end-to-end ensemble propagation through an absorber, the value-gradient
(pathwise) check in both AD modes, and the weight-gradient (score-function)
estimator. Artifacts (figures, CSV) are written under ``test_artifacts/``.
"""

from functools import partial

import equinox as eqx
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax.scipy.special import logsumexp
from matplotlib import pyplot as plt

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.straggling import (
    dummy_energy_loss_sampler,
    landau_energy_loss_sampler,
    landau_energy_loss_sampler_wg,
    vavilov_energy_loss_sampler,
    vavilov_energy_loss_sampler_wg,
)
from beamline.jax.absorber.volume import AbsorberCylinder
from beamline.jax.coordinates import Cartesian3, Cartesian4
from beamline.jax.emfield import SimpleEMField
from beamline.jax.integrate.stochastic import (
    StochasticKick,
    energy_loss_kick,
    stochastic_solve,
)
from beamline.jax.kinematics import MuonStateDz, TrackingStatus

ABSORBER_RADIUS = 100.0 * u.mm
ABSORBER_LENGTH = 100.0 * u.mm


def make_absorber(char_length: float = 10.0 * u.mm) -> AbsorberCylinder:
    return AbsorberCylinder(
        material=MATERIALS["lithium_hydride_LiH"],
        radius=ABSORBER_RADIUS,
        length=ABSORBER_LENGTH,
        char_length=char_length,
    )


def make_muon(pz: float = 200.0 * u.MeV, x: float = 0.0) -> MuonStateDz:
    return MuonStateDz.make(
        position=Cartesian4.make(x=x, z=-200.0 * u.mm),
        momentum=Cartesian3.make(z=pz),
        q=1,
    )


def _free_field() -> SimpleEMField:
    return SimpleEMField(E0=Cartesian3.make(), B0=Cartesian3.make())


def _save_grid() -> jnp.ndarray:
    return jnp.linspace(-200.0 * u.mm, 200.0 * u.mm, 5)


def test_stochastic_propagation(artifacts_dir):
    """An ensemble loses ~Bethe-Bloch energy through the absorber, with spread."""
    field = _free_field()
    absorber = make_absorber()
    start = make_muon()
    zs = _save_grid()

    keys = jr.split(jr.key(0), 1000)
    run = jax.jit(
        jax.vmap(
            lambda k: stochastic_solve(
                field,
                absorber,
                start,
                zs,
                k,
                kick=StochasticKick(
                    straggling=energy_loss_kick(dummy_energy_loss_sampler)
                ),
            )[0]
        )
    )
    ys = run(keys)

    energy_initial = float(start.kin.t.ct)
    energy_final = np.asarray(ys.kin.t.ct[:, -1])
    loss = energy_initial - energy_final

    assert (energy_final < energy_initial).all()  # everyone loses energy
    assert loss.std() > 0.0  # straggling produces a spread

    # The ensemble-mean loss should track the Bethe-Bloch mean for the full
    # traversal (the absorber length on-axis).
    reference = float(
        absorber.interaction_params(start, ABSORBER_LENGTH).mean_energy_loss
    )
    assert loss.mean() == pytest.approx(reference, rel=0.4)

    # A muon that misses the absorber must conserve energy exactly.
    miss, _ = jax.jit(
        lambda s, k: stochastic_solve(
            field,
            absorber,
            s,
            zs,
            k,
            kick=StochasticKick(straggling=energy_loss_kick(dummy_energy_loss_sampler)),
        )
    )(make_muon(x=200.0 * u.mm), jr.key(1))
    assert float(miss.kin.t.ct[-1]) == pytest.approx(energy_initial, rel=1e-9)

    with open(artifacts_dir / "stochastic_final_states.csv", "w") as f:
        f.write("xf,yf,zf,Ef,loss\n")
        for i in range(len(energy_final)):
            f.write(
                f"{float(ys.kin.p.x[i, -1]) / u.mm:.6f},"
                f"{float(ys.kin.p.y[i, -1]) / u.mm:.6f},"
                f"{float(ys.kin.p.z[i, -1]) / u.mm:.6f},"
                f"{energy_final[i] / u.MeV:.6f},"
                f"{loss[i] / u.MeV:.6f}\n"
            )

    fig, ax = plt.subplots()
    ax.hist(loss / u.MeV, bins=40)
    ax.axvline(reference / u.MeV, color="k", ls="--", label="Bethe-Bloch mean")
    ax.axvline(loss.mean() / u.MeV, color="C1", ls="-", label="ensemble mean")
    ax.set_xlabel("energy loss [MeV]")
    ax.set_ylabel("count")
    ax.set_title("Straggling through 100 mm LiH (dummy sampler)")
    ax.legend()
    fig.savefig(artifacts_dir / "stochastic_energy_loss.png", dpi=150)
    plt.close(fig)


def _mean_final_energy(forward_mode, pz):
    field = _free_field()
    absorber = eqx.tree_at(lambda a: a.range_fraction, make_absorber(), jnp.inf)
    zs = _save_grid()
    start = make_muon(pz)
    ys = jax.vmap(
        lambda k: stochastic_solve(
            field,
            absorber,
            start,
            zs,
            k,
            forward_mode=forward_mode,
            kick=StochasticKick(
                straggling=energy_loss_kick(landau_energy_loss_sampler)
            ),
        )[0]
    )(jr.split(jr.key(1), 256))
    return jnp.mean(ys.kin.t.ct[:, -1])


@pytest.mark.parametrize("forward_mode", [False, True])
def test_stochastic_gradient(forward_mode):
    """Gradient of mean final energy flows through the kicks, in either AD mode.

    Reverse-mode (``forward_mode=False``) is the default for scalar-loss
    optimization; forward-mode is exercised too since the reparameterized sampler
    supports both. Both are checked against a central finite difference (the
    pathwise sampler makes a common-random-number finite difference exact to
    tolerance). The segments have a fixed length here, see
    ``test_gradient_with_range_limit``.
    """
    pz0 = 200.0 * u.MeV
    if forward_mode:
        _, grad = jax.jvp(lambda pz: _mean_final_energy(True, pz), (pz0,), (1.0,))
        grad = float(grad)
    else:
        grad = float(jax.grad(lambda pz: _mean_final_energy(False, pz))(pz0))
    assert jnp.isfinite(grad)

    h = 1e-2 * u.MeV
    fd = float(
        (
            _mean_final_energy(forward_mode, pz0 + h)
            - _mean_final_energy(forward_mode, pz0 - h)
        )
        / (2 * h)
    )
    assert grad == pytest.approx(fd, rel=1e-3)


def test_gradient_with_range_limit():
    """The gradient is right on average when the segments depend on the energy

    Near the end of the range, a change of the initial momentum also moves the ends of
    the segments. That is not part of the gradient, so it differs from the finite
    difference for a single muon, but not in the mean: the distribution does not depend
    on the segments. (Including it gives the same mean, with six times the noise.)
    """
    absorber = make_absorber()
    pz0, h = 115.0 * u.MeV, 0.5 * u.MeV
    kick = StochasticKick(straggling=energy_loss_kick(vavilov_energy_loss_sampler))

    def final_energy(pz, key):
        ys, _ = stochastic_solve(
            _free_field(),
            absorber,
            make_muon(pz),
            jnp.array([-200.0, 200.0]) * u.mm,
            key,
            kick=kick,
            forward_mode=True,
        )
        return ys.kin.t.ct[-1]

    @jax.jit
    @jax.vmap
    def run(key):
        _, grad = jax.jvp(lambda pz: final_energy(pz, key), (pz0,), (1.0,))
        fd = (final_energy(pz0 + h, key) - final_energy(pz0 - h, key)) / (2 * h)
        return grad, fd

    n = 5_000
    grad, fd = (np.asarray(a) for a in run(jr.split(jr.key(1), n)))
    assert np.mean(np.abs(grad - fd) > 1e-3) > 0.5  # the limit is active
    error = np.std(grad - fd) / np.sqrt(n)
    assert error < 2e-3
    assert grad.mean() == pytest.approx(fd.mean(), abs=4 * error)


def _weighted_mean_final_energy(pz, sampler, n=256):
    """Self-normalized weighted ensemble mean of the final energy.

    For the value samplers the log-weights are zero, so this is the plain mean;
    for the weight sampler the score-function gradient enters through the weights.
    """
    field = _free_field()
    absorber = make_absorber()
    zs = _save_grid()
    start = make_muon(pz)

    def one(k):
        ys, _ = stochastic_solve(
            field,
            absorber,
            start,
            zs,
            k,
            kick=StochasticKick(straggling=energy_loss_kick(sampler)),
        )
        return ys.kin.t.ct[-1], ys.log_weight[-1]

    energy_final, log_weight = jax.vmap(one)(jr.split(jr.key(2), n))
    weights = jnp.exp(log_weight - logsumexp(log_weight))
    return jnp.sum(weights * energy_final)


def test_stochastic_weight_plumbing():
    """The WG sampler's log-weight is threaded through the solver consistently.

    The WG sampler draws from a ``stop_gradient``-ed reference at the sampling
    parameters, so its accumulated ``log_weight`` is numerically zero and its
    forward result is identical to the value-gradient (SG) sampler; the two differ
    only under differentiation. This checks the plumbing (the per-step weight is
    accumulated and returned in ``stats``) and the forward equivalence.

    The *gradient* of the score-function estimator is validated at the sampler
    level in ``test/jax/absorber/test_straggling.py``. It is not asserted through
    full propagation here: the unbounded Landau tail can drive a single segment's
    energy loss large enough to floor the longitudinal momentum, and the
    ``MuonStateDz`` right-hand side's ``1/p_z`` then makes the *reverse-mode*
    gradient diverge (the forward pass survives in float64). Stabilizing this needs
    Landau tail truncation and/or a stopping condition -- tracked as follow-up.
    """
    pz0 = 200.0 * u.MeV

    # The accumulated weight is numerically zero (it carries only a gradient).
    ys, _ = jax.vmap(
        lambda k: stochastic_solve(
            _free_field(),
            make_absorber(),
            make_muon(pz0),
            _save_grid(),
            k,
            kick=StochasticKick(
                straggling=energy_loss_kick(landau_energy_loss_sampler_wg)
            ),
        )
    )(jr.split(jr.key(2), 256))
    assert np.allclose(np.asarray(ys.log_weight), 0.0, atol=1e-9)

    # WG and SG agree in the forward pass (same draws, unit weights).
    value_wg = float(_weighted_mean_final_energy(pz0, landau_energy_loss_sampler_wg))
    value_sg = float(_weighted_mean_final_energy(pz0, landau_energy_loss_sampler))
    assert value_wg == pytest.approx(value_sg, rel=1e-9)


def test_vavilov_propagation():
    """Vavilov straggling through the solver: distribution and both gradient modes

    Its energy loss is bounded, so (unlike with the Landau WG sampler) the gradient of
    the weights is well behaved in full propagation.
    """
    pz0 = 200.0 * u.MeV
    n = 1024
    absorber = make_absorber()
    start = make_muon(pz0)
    params = absorber.interaction_params(start, ABSORBER_LENGTH)
    energy_expected = float(start.kin.t.ct - params.mean_energy_loss)

    def run(sampler):
        """Contribution of each particle to d<E>/dpz, and the final states"""

        def surrogate(pz, key):
            ys, stats = stochastic_solve(
                _free_field(),
                absorber,
                make_muon(pz),
                _save_grid(),
                key,
                kick=StochasticKick(straggling=energy_loss_kick(sampler)),
            )
            energy, log_w = ys.kin.t.ct[-1], ys.log_weight[-1]
            # the constant baseline reduces the variance and does not cause a bias
            weighted = jax.lax.stop_gradient(energy - energy_expected) * log_w
            return energy + weighted, (energy, log_w, stats["num_unfinished_intervals"])

        grad = jax.jit(jax.vmap(jax.grad(surrogate, has_aux=True), (None, 0)))
        return jax.tree.map(np.asarray, grad(pz0, jr.split(jr.key(3), n)))

    # A small soft_kappa reduces the variance of the weight gradient
    grad, (energy, log_w, unfinished) = run(
        partial(vavilov_energy_loss_sampler, soft_kappa=1.0)
    )
    assert np.all(unfinished == 0)
    assert np.all(log_w == 0.0)

    # The mean loss is that of a slab with a constant dE/dx, up to the (small) increase
    # of dE/dx as the muon slows down; and nobody loses an absurd amount of energy
    loss = float(start.kin.t.ct) - energy
    assert loss.mean() == pytest.approx(float(params.mean_energy_loss), rel=0.05)
    assert loss.max() < float(params.mean_energy_loss + 3 * params.xi / params.kappa)

    grad_wg, (energy_wg, log_w, _) = run(
        partial(vavilov_energy_loss_sampler_wg, soft_kappa=1.0)
    )
    np.testing.assert_allclose(energy_wg, energy, rtol=1e-9)
    np.testing.assert_allclose(log_w, 0.0, atol=1e-9)
    diff = grad_wg - grad
    err = diff.std() / np.sqrt(n)
    assert err < 0.02 * abs(grad.mean())  # i.e. this is a meaningful test
    assert diff.mean() == pytest.approx(0.0, abs=4 * err)


def test_max_substeps_exhausted():
    """Running out of substeps is reported (stats) or raised (throw=True)."""

    def solve(max_substeps, throw):
        return stochastic_solve(
            _free_field(),
            make_absorber(),
            make_muon(),
            _save_grid(),
            jr.key(0),
            max_substeps=max_substeps,
            throw=throw,
        )

    _, stats = solve(64, throw=True)
    assert int(stats["num_unfinished_intervals"]) == 0

    _, stats = solve(1, throw=False)
    assert int(stats["num_unfinished_intervals"]) > 0

    with pytest.raises(Exception, match="max_substeps"):
        solve(1, throw=True)


def test_record_steps():
    """``record_steps`` logs each accepted step: contiguous, sized, and kicked."""
    kick = StochasticKick(straggling=energy_loss_kick(landau_energy_loss_sampler))

    def solve(record_steps, pz0=200.0 * u.MeV):
        return stochastic_solve(
            _free_field(),
            make_absorber(char_length=10.0 * u.mm),
            make_muon(pz0),
            _save_grid(),
            jr.key(3),
            kick=kick,
            record_steps=record_steps,
        )

    ys, stats = solve(128)
    rec = stats["steps"]
    n = int(rec.count)
    assert n == int(stats["num_accepted_steps"])
    assert n <= 128
    t0, t1 = np.asarray(rec.t_start[:n]), np.asarray(rec.t_end[:n])
    thick, kicked = np.asarray(rec.thickness[:n]), np.asarray(rec.kicked[:n])
    kappa = np.asarray(rec.kappa[:n])
    grid = np.asarray(_save_grid())

    # The steps tile the integration range in order
    assert t0[0] == pytest.approx(grid[0])
    assert t1[-1] == pytest.approx(grid[-1])
    np.testing.assert_allclose(t0[1:], t1[:-1])
    assert np.all(t1 > t0)
    # Unused slots stay zero
    assert np.all(np.asarray(rec.t_end[n:]) == 0.0)

    # An on-axis muon crosses the full absorber length, in segments of at most
    # the characteristic length, kicked exactly on the in-material steps
    in_mat = thick > 0.0
    assert thick.sum() == pytest.approx(ABSORBER_LENGTH, rel=1e-6)
    assert np.all(thick <= 10.0 * u.mm * (1 + 1e-9))
    assert in_mat.sum() >= 10
    np.testing.assert_array_equal(kicked, in_mat)
    assert np.all(kappa[in_mat] > 0.0)
    assert np.all(kappa[~in_mat] == 0.0)
    np.testing.assert_allclose(
        np.asarray(rec.mean_energy_loss[:n])[in_mat].sum(),
        float(ys.kin.t.ct[0] - ys.kin.t.ct[-1]),
        rtol=0.5,  # one Landau draw per segment vs the Bethe mean
    )

    # Overflow keeps the first steps and still counts them all
    _, small = solve(3)
    assert int(small["steps"].count) == n
    np.testing.assert_allclose(np.asarray(small["steps"].t_start), t0[:3])

    # Recording does not change the gradient
    def final_energy(pz0, record_steps):
        ys, _ = solve(record_steps, pz0)
        return ys.kin.t.ct[-1]

    g0 = jax.grad(final_energy)(200.0 * u.MeV, 0)
    g1 = jax.grad(final_energy)(200.0 * u.MeV, 64)
    assert float(g1) == pytest.approx(float(g0), rel=1e-12)


@pytest.mark.parametrize("pz", [60.0 * u.MeV, 105.0 * u.MeV, 200.0 * u.MeV])
def test_mean_energy_loss_follows_range(pz):
    """Without straggling, path length plus remaining CSDA range is conserved

    The slowest muon stops in the absorber, and the next one leaves it with a small
    fraction of its range. Both slow down quickly at the end, where the energy loss
    must be evaluated within the step, and the steps must shrink with the range.
    """

    def mean_loss(params, key):
        return params.mean_energy_loss, jnp.zeros(())

    absorber = make_absorber()
    ys, _ = stochastic_solve(
        _free_field(),
        absorber,
        make_muon(pz),
        jnp.array([-200.0, 200.0]) * u.mm,
        jr.key(0),
        kick=StochasticKick(straggling=energy_loss_kick(mean_loss)),
    )
    end = jax.tree.map(lambda a: a[-1], ys)
    csda_range = absorber.material.csda_range
    path = min(float(end.kin.p.z), ABSORBER_LENGTH / 2) + ABSORBER_LENGTH / 2
    total = path + csda_range(end.kin.t.z, end.mass, 1.0)
    expected = csda_range(pz, end.mass, 1.0)
    assert bool(end.is_alive()) == (expected > ABSORBER_LENGTH + absorber.min_range)
    assert total == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("pz", [8.0 * u.MeV, 12.0 * u.MeV, 16.0 * u.MeV])
def test_segment_longer_than_range(pz):
    """A muon stops within a segment that is several times longer than its range"""

    def mean_loss(params, key):
        return params.mean_energy_loss, jnp.zeros(())

    absorber = AbsorberCylinder(
        material=MATERIALS["lithium_hydride_LiH"],
        radius=ABSORBER_RADIUS,
        length=ABSORBER_LENGTH,
        min_range=1e-3 * u.mm,
        range_fraction=jnp.inf,
    )
    start = MuonStateDz.make(
        position=Cartesian4.make(), momentum=Cartesian3.make(z=pz), q=1
    )
    # the first step of the solver is 1 mm
    assert absorber.material.csda_range(pz, start.mass, 1.0) < 0.5 * u.mm
    ys, _ = stochastic_solve(
        _free_field(),
        absorber,
        start,
        jnp.array([0.0, 200.0]) * u.mm,
        jr.key(0),
        kick=StochasticKick(straggling=energy_loss_kick(mean_loss)),
    )
    assert ys.status[-1] == TrackingStatus.STOPPED_IN_MATERIAL


def test_clamped_step_does_not_restart():
    """A step cut short to land on a save point does not shrink the next one.

    The extra save point 1e-4 mm past -100 forces a sliver step; without the
    controller remembering its proposal, the PID would regrow from it by at most
    factormax (2x) per step, taking ~14 steps to get back to millimetres.
    """
    grid = jnp.array([-200.0, -100.0, -100.0 + 1e-4, 0.0, 200.0]) * u.mm
    _, stats = stochastic_solve(
        _free_field(),
        make_absorber(),
        make_muon(),
        grid,
        jr.key(0),
        record_steps=256,
    )
    rec = stats["steps"]
    n = int(rec.count)
    t0, t1 = np.asarray(rec.t_start[:n]), np.asarray(rec.t_end[:n])
    (i,) = np.nonzero(np.isclose(t0, -100.0 * u.mm) & np.isclose(t1, grid[2]))
    assert t1[i[0] + 1] - t0[i[0] + 1] > 1.0 * u.mm
