"""Tests for the energy-loss samplers.

Covers the dummy stand-in sampler, the ported Landau value-gradient sampler
(compared against ``scipy.stats.landau`` with a KS test), the Landau
importance-reweighting formula, and the Vavilov samplers (compared against the
numerical inversion of the characteristic function in ``beamline.numpy.vavilov``, both
in distribution and in the gradients of expectation values). Artifacts (figures) are written under
``test_artifacts/``.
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
from scipy import stats

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.straggling import (
    _hermite_series,
    _landau_log_weight_ratio,
    _soft_loss,
    _standard_landau,
    _straggling_to_landau,
    dummy_energy_loss_sampler,
    landau_energy_loss_sampler,
    landau_energy_loss_sampler_wg,
    vavilov_energy_loss_sampler,
    vavilov_energy_loss_sampler_wg,
)
from beamline.jax.coordinates import Cartesian3, Cartesian4
from beamline.jax.kinematics import MuonStateDz
from beamline.numpy.vavilov import vavilov_pdf_cdf


def landau_energy_loss(E, E_mpv, xi):
    """Landau energy-loss PDF (scipy oracle)

    Parameters
    ----------
    E : float or array_like
        Energy loss random variate
    E_mpv : float
        Most probable energy loss parameter
    xi : float
        Width parameter
    """
    landau_loc = E_mpv + xi * (1 - np.euler_gamma - 0.20005183774398613)
    return stats.landau.pdf(
        E, loc=landau_loc + xi * np.log(np.pi / 2), scale=xi * np.pi / 2
    )


TEST_STRAGGLING_PARAMS = MATERIALS["lithium_hydride_LiH"].interaction_params(
    MuonStateDz.make(
        position=Cartesian4.make(), momentum=Cartesian3.make(z=200.0 * u.MeV), q=1
    ),
    thickness=1.0 * u.cm,
)


def mk(thickness, pz, material="lithium_hydride_LiH"):
    return MATERIALS[material].interaction_params(
        MuonStateDz.make(
            position=Cartesian4.make(),
            momentum=Cartesian3.make(z=pz),
            q=1,
        ),
        thickness=thickness,
    )


def test_dummy_sampler_statistics(artifacts_dir):
    """The dummy sampler is one-sided with the prescribed Bethe-Bloch mean."""
    params = TEST_STRAGGLING_PARAMS
    mean = params.mean_energy_loss
    keys = jr.split(jr.key(0), 50_000)
    dE, log_w = jax.vmap(lambda k: dummy_energy_loss_sampler(params, k))(keys)
    samples = np.asarray(dE)

    assert (samples > 0).all()  # one-sided (energy is only lost)
    assert samples.mean() == pytest.approx(mean, rel=0.03)
    assert np.all(np.asarray(log_w) == 0.0)  # value sampler carries no weight

    fig, ax = plt.subplots()
    ax.hist(samples / u.MeV, bins=80)
    ax.axvline(mean / u.MeV, color="k", ls="--", label="mean")
    ax.set_xlabel("energy loss [MeV]")
    ax.set_ylabel("count")
    ax.set_title("Dummy energy-loss sampler (sum of two exponentials)")
    ax.legend()
    fig.savefig(artifacts_dir / "dummy_sampler_hist.png", dpi=150)
    plt.close(fig)


def test_landau_matches_scipy(artifacts_dir):
    """The Landau sampler reproduces scipy.stats.landau (histogram + KS test)."""
    params = TEST_STRAGGLING_PARAMS

    keys = jr.split(jr.key(0), 50_000)
    dE, log_w = jax.vmap(lambda k: landau_energy_loss_sampler(params, k))(keys)
    samples = np.asarray(dE)
    assert np.all(np.asarray(log_w) == 0.0)

    # The mapped (loc, scale) is the scipy.stats.landau parametrization; compare
    # the empirical distribution to it with a Kolmogorov-Smirnov test.
    loc, scale = (float(v) for v in _straggling_to_landau(params))
    ks = stats.kstest(samples, lambda x: stats.landau.cdf(x, loc=loc, scale=scale))
    assert ks.pvalue > 0.05, f"KS test rejected match: {ks}"

    # Plot the histogram against the oracle PDF over the bulk (the Landau tail is
    # unbounded, so clip the view to a sensible percentile range).
    lo, hi = np.percentile(samples, [1, 95])
    grid = np.linspace(lo, hi, 400)
    fig, ax = plt.subplots()
    ax.hist(samples / u.MeV, bins=60, range=(lo / u.MeV, hi / u.MeV), density=True)
    ax.plot(
        grid / u.MeV,
        landau_energy_loss(grid, params.mode_energy_loss, params.xi) * u.MeV,
        "C1",
        label="scipy.stats.landau",
    )
    ax.axvline(params.mode_energy_loss / u.MeV, color="k", ls="--", label="MPV")
    ax.set_xlabel("energy loss [MeV]")
    ax.set_ylabel("density [1/MeV]")
    ax.set_title(f"Landau sampler vs scipy (KS p={ks.pvalue:.2f})")
    ax.legend()
    fig.savefig(artifacts_dir / "landau_sampler_vs_scipy.png", dpi=150)
    plt.close(fig)


def test_landau_sampler_gradients():
    """Both gradient modes differentiate the sampler in its shape parameters.

    SG (value/pathwise): the mean draw is differentiable, with ``d<dE>/d(mode) = 1``
    exactly (the mode enters ``loc`` additively) and a finite ``xi`` derivative.
    WG (weight/score): the gradient of a bounded observable's self-normalized
    weighted mean flows through the log-weight and is finite. (End-to-end gradients
    through full propagation are exercised elsewhere; here we isolate the sampler.)
    """

    t0 = 1.0 * u.cm
    pz0 = 200.0 * u.MeV

    def mean_dE(params):
        keys = jr.split(jr.key(0), 20_000)
        dE, _ = jax.vmap(lambda k: landau_energy_loss_sampler(params, k))(keys)
        return jnp.mean(dE)

    g_thickness = jax.grad(lambda t: mean_dE(mk(t, pz0)))(t0)
    g_pz = jax.grad(lambda p: mean_dE(mk(t0, p)))(pz0)
    assert jnp.isfinite(g_thickness)
    assert jnp.isfinite(g_pz)

    def wg_weighted_observable(thickness):
        params = mk(thickness, pz0)
        keys = jr.split(jr.key(0), 20_000)
        dE, log_w = jax.vmap(lambda k: landau_energy_loss_sampler_wg(params, k))(keys)
        obs = jnp.exp(-0.5 * dE**2)  # bounded
        weights = jnp.exp(log_w - logsumexp(log_w))
        return jnp.sum(weights * obs)

    g_thickness_wg = jax.grad(wg_weighted_observable)(t0)
    assert jnp.isfinite(g_thickness_wg)


def test_landau_gradient_diagnostics(artifacts_dir):
    """Diagnostic histograms: aux variate, per-sample SG and WG gradients.

    For the SG estimator the per-sample gradient ``d(dE)/d(param)`` varies
    because each draw scales a different ``std_landau`` variate. For the WG
    estimator the per-sample gradient of ``log_w`` is the score function
    ``d log p / d param``, which is heavy-tailed for the Landau.
    """

    def mk(thickness, pz):
        return MATERIALS["lithium_hydride_LiH"].interaction_params(
            MuonStateDz.make(
                position=Cartesian4.make(),
                momentum=Cartesian3.make(z=pz),
                q=1,
            ),
            thickness=thickness,
        )

    t0 = 1.0 * u.cm
    pz0 = 200.0 * u.MeV
    keys = jr.split(jr.key(7), 20_000)

    # --- aux variate ---
    _, aux = jax.vmap(_standard_landau)(keys)
    aux = np.asarray(aux)

    fig, ax = plt.subplots()
    lo, hi = np.percentile(aux, [1, 99])
    ax.hist(aux, bins=60, range=(lo, hi), density=True)
    ax.set_xlabel("aux")
    ax.set_ylabel("density")
    ax.set_title("Standard Landau aux variate (ITS intermediate)")
    fig.savefig(artifacts_dir / "landau_aux_hist.png", dpi=150)
    plt.close(fig)

    # --- per-sample SG gradients ---
    def sg_grads(key):
        def dE_fn(t, pz):
            dE, _ = landau_energy_loss_sampler(mk(t, pz), key)
            return dE

        return jax.grad(dE_fn, argnums=(0, 1))(t0, pz0)

    sg_g_t, sg_g_pz = jax.vmap(sg_grads)(keys)
    sg_g_t = np.asarray(sg_g_t)
    sg_g_pz = np.asarray(sg_g_pz)

    # --- per-sample WG gradients (of log_w = score contribution) ---
    def wg_grads(key):
        def log_w_fn(t, pz):
            _, log_w = landau_energy_loss_sampler_wg(mk(t, pz), key)
            return log_w

        return jax.grad(log_w_fn, argnums=(0, 1))(t0, pz0)

    wg_g_t, wg_g_pz = jax.vmap(wg_grads)(keys)
    wg_g_t = np.asarray(wg_g_t)
    wg_g_pz = np.asarray(wg_g_pz)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    entries = [
        (axes[0, 0], sg_g_t, "SG  ∂(dE)/∂(thickness)", [1, 99]),
        (axes[0, 1], sg_g_pz, "SG  ∂(dE)/∂(pz)", [1, 99]),
        (axes[1, 0], wg_g_t, "WG  ∂(log w)/∂(thickness)", [5, 95]),
        (axes[1, 1], wg_g_pz, "WG  ∂(log w)/∂(pz)", [5, 95]),
    ]
    for ax, data, title, pctiles in entries:
        lo, hi = np.percentile(data, pctiles)
        ax.hist(data, bins=60, range=(lo, hi), density=True)
        ax.axvline(
            np.mean(data),
            color="k",
            ls="--",
            label=f"mean={np.mean(data):.3g}",
        )
        ax.set_title(title)
        ax.set_ylabel("density")
        ax.legend(fontsize=8)

    fig.suptitle("Per-sample gradients: SG (pathwise) and WG (score function)")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "landau_gradient_distributions.png", dpi=150)
    plt.close(fig)


def test_landau_reweight(artifacts_dir):
    """Importance-reweighting one Landau parametrization onto another matches.

    Draw a standard-Landau ensemble, map it to a proposal ``(loc0, scale0)``, and
    reweight to a target ``(loc1, scale1)``. The reweight formula is the exact joint
    ``(x, aux)`` log-density ratio, so it is an unbiased -- but, for the
    heavy-tailed Landau, high-variance -- importance estimator. We therefore check
    it on a *bounded* observable at large sample size (a full-histogram match in
    the tail is too noisy to assert), plus the trivial identity that reweighting to
    the same parameters leaves the weight at one.
    """
    param0 = mk(5.0 * u.cm, 200 * u.MeV)
    param1 = mk(6.0 * u.cm, 200 * u.MeV)
    loc0, scale0 = _straggling_to_landau(param0)
    loc1, scale1 = _straggling_to_landau(param1)

    keys = jr.split(jr.key(0), 1_000_000)
    std, aux = jax.vmap(_standard_landau)(keys)
    proposal = std * scale0 + loc0
    target = std * scale1 + loc1  # direct target draw (paired on the same variate)

    log_w = jax.vmap(
        lambda x, a: _landau_log_weight_ratio(x, a, loc0, scale0, loc1, scale1)
    )(proposal, aux)
    weights = np.asarray(jnp.exp(log_w))
    proposal = np.asarray(proposal)
    target = np.asarray(target)

    # Identity: reweighting to the same parameters is weight one (log-weight zero).
    log_w_same = jax.vmap(
        lambda x, a: _landau_log_weight_ratio(x, a, loc0, scale0, loc0, scale0)
    )(np.asarray(std) * scale0 + loc0, aux)
    assert np.allclose(np.asarray(log_w_same), 0.0, atol=1e-9)

    # Self-normalized importance estimate of a bounded observable matches the
    # direct estimate at the target parameters.
    def g(x):
        return np.exp(-0.5 * ((x - loc0) / (2 * scale1)) ** 2)

    direct = g(target).mean()
    reweighted = np.sum(weights * g(proposal)) / np.sum(weights)
    assert reweighted == pytest.approx(direct, rel=0.07)

    # Plot the two reweight modes the branch implements, both recovering the same
    # target from the proposal: value reweighting (remap the underlying variates,
    # giving exact target draws) and weight reweighting (keep the proposal samples,
    # apply importance weights). The un-reweighted proposal is shown for contrast.
    bins = np.linspace(loc0 - 2 * scale1, loc0 + 12 * scale1, 80)
    centers = 0.5 * (bins[:-1] + bins[1:])
    hist_proposal, _ = np.histogram(proposal, bins=bins, density=True)
    hist_value, _ = np.histogram(target, bins=bins, density=True)
    hist_weight, _ = np.histogram(proposal, bins=bins, weights=weights, density=True)

    fig, ax = plt.subplots()
    ax.step(
        centers / u.MeV,
        hist_proposal * u.MeV,
        where="mid",
        color="C0",
        alpha=0.6,
        label="proposal, no reweight (5 cm)",
    )
    ax.step(
        centers / u.MeV,
        hist_value * u.MeV,
        where="mid",
        color="C1",
        label="value reweighting -> target (6 cm)",
    )
    ax.step(
        centers / u.MeV,
        hist_weight * u.MeV,
        where="mid",
        color="C2",
        ls="--",
        label="weight reweighting -> target",
    )
    ax.set_xlabel("energy loss [MeV]")
    ax.set_ylabel("density [1/MeV]")
    ax.set_title("Landau reweighting modes (value vs weight)")
    ax.set_ylim(1e-5, None)
    ax.legend(title="200 MeV muon on LiH")
    fig.savefig(artifacts_dir / "landau_reweight.png", dpi=150)
    ax.set_yscale("log")
    fig.savefig(artifacts_dir / "landau_reweight_log.png", dpi=150)
    plt.close(fig)


def vavilov_reference(dE, params, *, n_steps=1, shulek=False):
    """Exact (pdf, cdf) of the energy loss over ``n_steps`` identical steps"""
    return vavilov_pdf_cdf(
        dE,
        xi=n_steps * float(params.xi),
        kappa=n_steps * float(params.kappa),
        beta2=float(params.beta) ** 2,
        mean=n_steps * float(params.mean_energy_loss),
        gauss_variance=n_steps * float(params.shulek_variance) if shulek else 0.0,
    )


def ks_distance(samples, cdf_at):
    """Kolmogorov-Smirnov distance, with the CDF interpolated between 1000 samples"""
    samples = np.sort(samples)
    nodes = np.unique(np.linspace(0, samples.size - 1, 1000).astype(int))
    empirical = (nodes + 0.5) / samples.size
    return np.abs(cdf_at(samples[nodes]) - empirical).max()


@pytest.mark.parametrize("beta", [0.2, 0.7, 0.95])
@pytest.mark.parametrize(("kappa", "tol"), [(1.0, 1.5e-4), (2.0, 2e-5), (4.0, 3e-6)])
def test_vavilov_soft_quantile(kappa, tol, beta):
    """The Cornish-Fisher quantile function has the documented accuracy"""
    params = eqx.tree_at(
        lambda p: (p.xi, p.kappa, p.beta), TEST_STRAGGLING_PARAMS, (0.5, kappa, beta)
    )
    # A cut at the maximum energy transfer: every collision is soft
    mean, sigma, coeffs = _soft_loss(params, params.xi / params.kappa, shulek=False)
    z = np.linspace(-5, 5, 201)
    value, slope = _hermite_series(coeffs, jnp.asarray(z))
    _, cdf = vavilov_reference(np.asarray(mean + sigma * value), params)
    np.testing.assert_allclose(cdf, stats.norm.cdf(z), atol=tol)
    assert np.all(slope > 0)


@pytest.mark.parametrize("shulek", [False, True])
@pytest.mark.parametrize(
    ("material", "thickness", "pz"),
    [
        ("liquid_hydrogen_H2", 1.0 * u.mm, 200.0 * u.MeV),  # kappa = 4e-4
        ("lithium_hydride_LiH", 5.0 * u.mm, 200.0 * u.MeV),  # kappa = 0.01
        ("lithium_hydride_LiH", 5.0 * u.cm, 100.0 * u.MeV),  # kappa = 0.7
        ("aluminum_Al", 5.0 * u.cm, 80.0 * u.MeV),  # kappa = 5
    ],
)
def test_vavilov_matches_reference(material, thickness, pz, shulek):
    """The Vavilov sampler follows the exact distribution in every kappa regime"""
    params = mk(thickness, pz, material)
    keys = jr.split(jr.key(0), 200_000)
    sampler = partial(vavilov_energy_loss_sampler, shulek=shulek)
    dE, log_w = jax.vmap(sampler, (None, 0))(params, keys)
    assert np.all(np.asarray(log_w) == 0.0)
    dE = np.asarray(dE)

    ks = ks_distance(dE, lambda x: vavilov_reference(x, params, shulek=shulek)[1])
    assert ks < 1.63 / np.sqrt(dE.size)  # 1% critical value

    wmax = float(params.xi / params.kappa)
    var = float(params.xi) * wmax * (1 - float(params.beta) ** 2 / 2)
    var += float(params.shulek_variance) if shulek else 0.0
    mean_err = np.sqrt(var / dE.size)
    assert dE.mean() == pytest.approx(float(params.mean_energy_loss), abs=4 * mean_err)


def test_vavilov_steps_add_up(artifacts_dir):
    """Many short steps have the distribution of one long step; Landau steps do not"""
    n_steps = 20
    params = mk(5.0 * u.mm, 200.0 * u.MeV)
    keys = jr.split(jr.key(1), (100_000, n_steps))

    def total_loss(sampler):
        losses = jax.vmap(jax.vmap(lambda k: sampler(params, k)[0]))(keys)
        return np.asarray(losses.sum(axis=-1))

    vavilov = total_loss(vavilov_energy_loss_sampler)
    landau = total_loss(landau_energy_loss_sampler)

    def cdf_at(x):
        # Landau samples can be absurdly large, where the CDF is 1
        return vavilov_reference(np.minimum(x, 60.0), params, n_steps=n_steps)[1]

    threshold = 1.63 / np.sqrt(len(keys))
    assert ks_distance(vavilov, cdf_at) < threshold
    assert ks_distance(landau, cdf_at) > 10 * threshold

    grid = np.linspace(10.0, 40.0, 600)
    pdf, _ = vavilov_reference(grid, params, n_steps=n_steps)
    fig, ax = plt.subplots()
    bins = np.linspace(grid[0], grid[-1], 121)
    for samples, label in [(landau, "Landau sampler"), (vavilov, "Vavilov sampler")]:
        # normalize to all samples, including those outside of the plot
        density = np.histogram(samples, bins)[0] / samples.size / np.diff(bins)
        ax.stairs(density * u.MeV, bins / u.MeV, label=label)
    ax.plot(grid / u.MeV, pdf * u.MeV, "k--", lw=1, label="exact Vavilov, one step")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, None)
    ax.set_xlabel("energy loss [MeV]")
    ax.set_ylabel("density [1/MeV]")
    ax.set_title(f"200 MeV/c muon in LiH, {n_steps} steps of 5 mm")
    ax.legend()
    fig.savefig(artifacts_dir / "vavilov_steps_vs_exact.png", dpi=150)
    plt.close(fig)


@pytest.mark.parametrize(
    "options", [{}, {"shulek": True}, {"soft_kappa": 1.0}], ids=str
)
@pytest.mark.parametrize("thickness", [5.0 * u.mm, 10.0 * u.cm])
def test_vavilov_gradients(thickness, options):
    """Both gradient modes agree with the derivative of exact expectation values

    WG is checked with the probability to exceed a threshold, which is discontinuous
    in the energy loss (and has no pathwise gradient). SG is checked with a smooth
    version of it.
    """
    pz = 200.0 * u.MeV
    x0 = jnp.array([thickness, pz])
    params0 = mk(*x0)
    shulek = options.get("shulek", False)
    edge = float(params0.mean_energy_loss)
    width = 2 * float(params0.xi)

    def smooth(dE):
        return 0.5 * (1 + jnp.tanh((dE - edge) / width))

    keys = jr.split(jr.key(2), 200_000)
    dE, dE_grad = jax.vmap(
        jax.value_and_grad(
            lambda x, k: vavilov_energy_loss_sampler(mk(*x), k, **options)[0]
        ),
        (None, 0),
    )(x0, keys)
    dE_wg, log_w = jax.vmap(
        lambda k: vavilov_energy_loss_sampler_wg(params0, k, **options)
    )(keys)
    np.testing.assert_allclose(dE_wg, dE, rtol=1e-12)
    assert np.all(np.asarray(log_w) == 0.0)
    score = jax.vmap(
        jax.grad(lambda x, k: vavilov_energy_loss_sampler_wg(mk(*x), k, **options)[1]),
        (None, 0),
    )(x0, keys)

    # Exact derivatives, from finite differences of the reference distribution
    grid = np.linspace(edge - 40 * width, edge + 40 * width, 2001)
    for i, h in enumerate([1e-3 * thickness, 1e-3 * pz]):
        step = np.eye(2)[i] * h
        (pdf_p, cdf_p), (pdf_m, cdf_m) = (
            vavilov_reference(
                np.append(grid, edge), mk(*(np.asarray(x0) + s)), shulek=shulek
            )
            for s in (step, -step)
        )
        exact_wg = -(cdf_p[-1] - cdf_m[-1]) / (2 * h)
        integrand = np.asarray(smooth(grid)) * (pdf_p - pdf_m)[:-1] / (2 * h)
        # everything beyond the grid has smooth(dE) = 1
        above = -(cdf_p[-2] - cdf_m[-2]) / (2 * h)
        exact_sg = np.trapezoid(integrand, grid) + above

        # Subtracting the mean (a baseline) does not change the expectation value
        hit = np.asarray(dE) > edge
        wg = (hit - hit.mean()) * np.asarray(score[:, i])
        sg = np.asarray(jax.vmap(jax.grad(smooth))(dE) * dE_grad[:, i])
        for est, exact in ((wg, exact_wg), (sg, exact_sg)):
            err = est.std() / np.sqrt(est.size)
            assert err < 0.05 * abs(exact)  # i.e. this is a meaningful test
            assert est.mean() == pytest.approx(exact, abs=4 * err)


@pytest.mark.parametrize("sampler_index", [0, 1])
@pytest.mark.parametrize("beta", [1e-2, 0.5, 1 - 1e-9])
@pytest.mark.parametrize("kappa", [1e-15, 1e-6, 1e-2, 1.0, 1e4])
def test_vavilov_extreme_parameters(kappa, beta, sampler_index):
    """Values and gradients are finite far outside of the usual parameters

    The slivers of a step at a boundary crossing have kappa ~ 1e-15.
    """
    params = eqx.tree_at(
        lambda p: (p.kappa, p.beta),
        TEST_STRAGGLING_PARAMS,
        (jnp.array(kappa), jnp.array(beta)),
    )
    sampler = [vavilov_energy_loss_sampler, vavilov_energy_loss_sampler_wg][
        sampler_index
    ]
    keys = jr.split(jr.key(3), 10_000)
    val, grad = jax.vmap(
        jax.value_and_grad(
            lambda p, k: sampler(p, k, shulek=True)[sampler_index], allow_int=True
        ),
        (None, 0),
    )(params, keys)
    assert np.all(np.isfinite(val))
    for g in (grad.xi, grad.kappa, grad.beta, grad.mean_energy_loss):
        assert np.all(np.isfinite(g))
