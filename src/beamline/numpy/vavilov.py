"""Vavilov straggling distribution by numerical inversion of its characteristic function

A reference for the sampler in ``beamline.jax.absorber.straggling``, accurate to about
1e-9 in the cumulative probability. It is not fast for small kappa, where the number of
terms in the sum is of order 20 / kappa.

The cumulant generating function of x = (dE - mean) / Wmax is
kappa * integral_0^1 (exp(i t u) - 1 - i t u) (1 - beta^2 u) / u^2 du (Vavilov, Sov.
Phys. JETP 5 (1957) 749), and the sum is that of Schorr, Comput. Phys. Commun. 7 (1974)
215.
"""

import numpy as np
from scipy.special import sici

_MAX_ELEMENTS = 2_000_000
"""Size of the temporary arrays"""


def _log_char_func(t, kappa: float, beta2: float):
    """Log of the characteristic function of (dE - mean) / Wmax, for t > 0"""
    si, ci = sici(t)
    it = 1j * t
    # integral_0^1 (exp(i t u) - 1) / u du
    ein = ci - np.log(t) - np.euler_gamma + 1j * si
    return kappa * (it * ein - np.exp(it) + 1 + it - beta2 * (ein - it))


def vavilov_pdf_cdf(
    dE,
    *,
    xi: float,
    kappa: float,
    beta2: float,
    mean: float,
    gauss_variance: float = 0.0,
):
    """Density [1/MeV] and cumulative probability of the energy loss

    Args:
        dE: Energy loss [MeV] (array)
        xi: Landau's xi [MeV]
        kappa: xi / Wmax
        beta2: Incident particle velocity squared
        mean: Mean energy loss [MeV]
        gauss_variance: Variance [MeV^2] of a Gaussian to convolve with, e.g. the
            Shulek correction

    Returns:
        ``(pdf, cdf)``, each with the shape of ``dE``
    """
    wmax = xi / kappa
    dE = np.asarray(dE, dtype=float)
    x = (dE.ravel() - mean) / wmax
    var = kappa * (1 - beta2 / 2) + gauss_variance / wmax**2

    # The characteristic function falls as exp(-pi/2 kappa t) or faster
    t_max = 36.0 / (np.pi / 2 * kappa) + 40.0 / np.sqrt(max(kappa, 1.0))
    # The sum is periodic in x: the period must hold both x and the distribution
    period = 2 * (np.ptp(x) + 14 * np.sqrt(var) + 3.0)
    dt = 2 * np.pi / period
    t = (np.arange(int(t_max / dt) + 1) + 0.5) * dt
    phi = np.exp(
        _log_char_func(t, kappa, beta2) - 0.5 * (gauss_variance / wmax**2) * t**2
    )

    pdf, cdf = _invert_char_func(x, t, phi)
    return pdf.reshape(dE.shape) / wmax, cdf.reshape(dE.shape)


def vavilov_sum_cdf(x, *, scale, kappa, beta2):
    """Cumulative probability of a sum of independent Vavilov variables

    The variable is ``sum_i scale_i (dE_i - mean_i) / Wmax_i``. With ``scale = Wmax``
    it is the fluctuation of the total energy loss in several layers.

    Args:
        x: Value of the sum (1D array), in the units of ``scale``
        scale: Scale of each term (1D array)
        kappa: xi / Wmax of each term (1D array)
        beta2: Particle velocity squared for each term (1D array)
    """
    x = np.asarray(x, dtype=float)
    scale, kappa, beta2 = np.broadcast_arrays(scale, kappa, beta2)
    std = np.sqrt(np.sum(scale**2 * kappa * (1 - beta2 / 2)))
    # The sum is periodic in x: the period must hold both x and the distribution
    period = 2 * (np.ptp(np.append(x, 0.0)) + 14 * std + 3 * scale.max())
    dt = 2 * np.pi / period
    # see vavilov_pdf_cdf
    t_max = 36.0 / (np.pi / 2 * np.sum(kappa) * scale.min()) + 40.0 / std
    t = (np.arange(int(t_max / dt) + 1) + 0.5) * dt
    log_phi = sum(
        _log_char_func(s * t, k, b) for s, k, b in zip(scale, kappa, beta2, strict=True)
    )
    return _invert_char_func(x, t, np.exp(log_phi))[1]


def _invert_char_func(x, t, phi):
    """Density and cumulative probability at x from phi at t = (n + 1/2) dt"""
    dt = 2 * t[0]
    pdf, cdf = np.zeros_like(x), np.full_like(x, 0.5)
    chunk = max(1, _MAX_ELEMENTS // max(1, x.size))
    for i in range(0, t.size, chunk):
        tc = t[i : i + chunk]
        terms = np.exp(-1j * np.outer(x, tc)) * phi[i : i + chunk]
        pdf += terms.real.sum(axis=1) * dt / np.pi
        cdf -= (terms / tc).imag.sum(axis=1) * dt / np.pi
    return pdf, cdf
