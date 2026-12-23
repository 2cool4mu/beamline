import numpy as np
import pytest
from scipy import stats

from beamline.numpy.vavilov import vavilov_pdf_cdf, vavilov_sum_cdf


@pytest.mark.parametrize("gauss_variance", [0.0, 0.05])
@pytest.mark.parametrize(("kappa", "beta2"), [(0.02, 0.0), (0.3, 0.8), (5.0, 0.5)])
def test_vavilov_moments(kappa, beta2, gauss_variance):
    """The density has the moments of the collision spectrum, and integrates to the CDF"""
    wmax, mean = 2.0, 3.0
    var = wmax**2 * kappa * (1 - beta2 / 2) + gauss_variance
    k3 = wmax**3 * kappa * (1 / 2 - beta2 / 3)
    sigma = np.sqrt(var)
    dE = np.linspace(mean - 12 * sigma, mean + 14 * sigma + 3 * wmax, 6001)
    pdf, cdf = vavilov_pdf_cdf(
        dE,
        xi=kappa * wmax,
        kappa=kappa,
        beta2=beta2,
        mean=mean,
        gauss_variance=gauss_variance,
    )
    assert np.trapezoid(pdf, dE) == pytest.approx(1.0, abs=1e-6)
    assert np.trapezoid(pdf * (dE - mean), dE) == pytest.approx(0.0, abs=1e-5 * sigma)
    assert np.trapezoid(pdf * (dE - mean) ** 2, dE) == pytest.approx(var, rel=1e-5)
    assert np.trapezoid(pdf * (dE - mean) ** 3, dE) == pytest.approx(k3, rel=1e-4)
    assert cdf[0] == pytest.approx(0.0, abs=1e-8)
    assert cdf[-1] == pytest.approx(1.0, abs=1e-8)
    np.testing.assert_allclose(np.gradient(cdf, dE)[1:-1], pdf[1:-1], atol=2e-3)


def test_vavilov_limits():
    """Landau for kappa -> 0 (away from the maximum loss), Gaussian for large kappa"""
    xi, kappa, beta2 = 1.0, 1e-3, 0.7
    # scipy's Landau, with the location that corresponds to a mean energy loss of zero
    loc = xi * (1 - np.euler_gamma + beta2 + np.log(kappa) + np.log(np.pi / 2))
    dE = loc + np.linspace(-4, 20, 50)
    pdf, cdf = vavilov_pdf_cdf(dE, xi=xi, kappa=kappa, beta2=beta2, mean=0.0)
    landau = stats.landau(loc=loc, scale=xi * np.pi / 2)
    np.testing.assert_allclose(pdf, landau.pdf(dE), atol=2e-3)
    np.testing.assert_allclose(cdf, landau.cdf(dE), atol=1e-2)

    kappa = 1e3
    sigma = np.sqrt(1 / kappa * (1 - beta2 / 2))
    dE = np.linspace(-4, 4, 50) * sigma
    _, cdf = vavilov_pdf_cdf(dE, xi=xi, kappa=kappa, beta2=beta2, mean=0.0)
    np.testing.assert_allclose(cdf, stats.norm.cdf(dE, scale=sigma), atol=1e-2)


def test_vavilov_sum():
    """Layers of any thickness add up to one distribution, and scales are applied"""
    wmax, beta2 = 2.0, 0.7
    kappa = np.array([0.01, 0.04, 0.25])
    x = np.linspace(-2.0, 5.0, 200)
    _, one_layer = vavilov_pdf_cdf(
        x, xi=wmax * kappa.sum(), kappa=kappa.sum(), beta2=beta2, mean=0.0
    )
    layers = vavilov_sum_cdf(x, scale=wmax, kappa=kappa, beta2=beta2)
    np.testing.assert_allclose(layers, one_layer, atol=1e-8)

    # different scales: compare the moments of the collision spectrum
    scale, beta2 = np.array([1.0, 2.0, 0.5]), np.array([0.2, 0.5, 0.9])
    x = np.linspace(-15.0, 25.0, 20001)
    pdf = np.gradient(vavilov_sum_cdf(x, scale=scale, kappa=kappa, beta2=beta2), x)
    variance = np.sum(scale**2 * kappa * (1 - beta2 / 2))
    assert np.trapezoid(pdf * x, x) == pytest.approx(0.0, abs=1e-4)
    assert np.trapezoid(pdf * x**2, x) == pytest.approx(variance, rel=1e-3)
