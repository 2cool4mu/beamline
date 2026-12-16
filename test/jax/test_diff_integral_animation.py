"""Illustration of differentiating a Monte Carlo integral w.r.t. a distribution parameter.

We estimate I(mu) = int dx p(x, mu) f(x), with p(x, mu) = Normal(mu, 1), from N samples
and compare two estimators of the derivative int dx d_mu p(x, mu) f(x) at mu0:

- pathwise (reparameterization): x_i = mu + Phi^-1(u_i) with u_i fixed, so
  I ~ 1/N sum_i f(x_i + mu) and autodiff differentiates f at each sample.
  For a square (step) f the per-sample derivative is zero almost everywhere, so
  autodiff returns exactly 0 even though the estimate itself steps as samples
  cross the edges.
- weighted (score function): introduce mu0 and multiply by 1 = p(x, mu0) / p(x, mu0),
  taking p(x, mu0) dx as the measure, so the samples x_i ~ p(x, mu0) stay put and
  I ~ 1/N sum_i w_i(mu) f(x_i), w_i(mu) = p(x_i, mu) / p(x_i, mu0).
  The weights are smooth in mu, so the derivative is right even for a square f.

mu0 is off the center of the test functions so the exact derivative is nonzero.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import ndtri
from jax.scipy.stats import norm
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

import beamline.jax  # noqa: F401  (enables float64)

NSAMPLES = 1000
MU0 = -1.0
MU_SCAN = MU0 + np.linspace(-0.1, 0.1, 31)
"""Animation frames of the scan in mu"""
MU_FINE = MU0 + np.linspace(-0.1, 0.1, 2001)
"""Fine grid to resolve the steps of the MC estimate"""
NPAUSE = 12
"""Frames holding the finished scan before the autodiff tangent appears"""
NEND = 24
"""Frames showing the autodiff tangent before the animation loops"""
XGRID = np.linspace(MU0 - 3.5, MU0 + 3.5, 200)
EDGES = np.linspace(MU0 - 3.5, MU0 + 3.5, 47)
XQUAD = jnp.linspace(-8, 8, 4001)

# for the variance comparison
NVAR = 400
NTRIALS = 2000
SPIKY_WIDTH = 0.2
WIDE_WIDTH = 3.0


def triangle(x, width=1.0):
    """Triangle at 0 with half-width `width` and fixed area 0.2: spikier as width shrinks"""
    return (0.2 / width) * jnp.maximum(0, 1 - jnp.abs(x) / width)


def square(x):
    """Same support and area as the triangle"""
    return jnp.where(jnp.abs(x) < 1, 0.1, 0.0)


@dataclass(frozen=True)
class Case:
    name: str
    f: Callable

    def integral(self, mu):
        """int dx p(x, mu) f(x), by quadrature; differentiable in mu"""
        return jnp.trapezoid(self.f(XQUAD) * norm.pdf(XQUAD, mu), XQUAD)

    def slope(self, mu):
        """int dx d_mu p(x, mu) f(x)"""
        return jax.grad(self.integral)(mu)


CASES = [Case("triangle", triangle), Case("square", square)]


def pathwise_estimate(mu, u, f):
    return jnp.mean(f(mu + ndtri(u)))


def weights(mu, x0):
    return norm.pdf(x0, mu) / norm.pdf(x0, MU0)


def weighted_estimate(mu, x0, f):
    return jnp.mean(weights(mu, x0) * f(x0))


@pytest.fixture(scope="module")
def samples():
    """Uniform u_i, and x_i = mu0 + Phi^-1(u_i) ~ p(x, mu0)"""
    # a typical draw (all pulls < 0.3 sigma), so the error bar covers the offset
    u = jax.random.uniform(jax.random.key(1232), (NSAMPLES,), minval=1e-12)
    return u, MU0 + ndtri(u)


def _stderr(values):
    return jnp.std(values, ddof=1) / jnp.sqrt(len(values))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_gradient_estimators(samples, case: Case):
    u, x0 = samples
    exact = case.slope(MU0)
    fx = case.f(x0)

    # both estimators share the same value at mu0 (all weights are 1)
    i0 = pathwise_estimate(MU0, u, case.f)
    assert i0 == pytest.approx(weighted_estimate(MU0, x0, case.f))
    assert abs(i0 - case.integral(MU0)) < 3 * _stderr(fx)

    # weighted: d_mu w_i = (x_i - mu0) at mu0, unbiased for any f
    g_weight = jax.grad(weighted_estimate)(MU0, x0, case.f)
    terms = fx * (x0 - MU0)
    assert g_weight == pytest.approx(jnp.mean(terms))
    assert abs(g_weight - exact) < 3 * _stderr(terms)

    # pathwise: d_mu f(x_i) = f'(x_i)
    g_path = jax.grad(pathwise_estimate)(MU0, u, case.f)
    if case.name == "square":
        # f' = 0 almost everywhere: exactly 0, though the true slope is far from it
        assert g_path == 0.0
        assert abs(exact) > 10 * _stderr(terms)
    else:
        assert abs(g_path - exact) < 3 * _stderr(jax.vmap(jax.grad(case.f))(x0))


def _make_axes():
    """Square panels placed explicitly: left column touching (shared x), integral top
    right, legend area bottom right. Sizes in inches so every panel is the same square.
    """
    side = 3.4
    ml, gap, mr, mb, mt = 0.75, 1.25, 0.25, 0.55, 0.55
    width, height = ml + side + gap + side + mr, mb + 2 * side + mt
    fig = plt.figure(figsize=(width, height))

    def box(x, y, w, h):
        return [x / width, y / height, w / width, h / height]

    axsamp = fig.add_axes(box(ml, mb, side, side))
    axdist = fig.add_axes(box(ml, mb + side, side, side), sharex=axsamp)
    axdist.tick_params(labelbottom=False)
    axint = fig.add_axes(box(ml + side + gap, mb + side, side, side))
    axleg = fig.add_axes(box(ml + side + gap - 0.3, mb, side + 0.3 + mr, side - 0.65))
    axleg.axis("off")

    axsamp.set_xlabel("x")
    axsamp.set_ylabel("u")
    axsamp.set_ylim(0, 1)
    axsamp.set_yticks([0, 0.25, 0.5, 0.75])  # leave the top edge clear for axdist's 0
    axsamp.set_xlim(XGRID[0], XGRID[-1])
    axdist.set_ylabel("Density")
    return fig, axdist, axint, axsamp, axleg


def _histogram(x, w=None):
    """Density in x, with weights normalized by the sample count"""
    counts, _ = np.histogram(x, bins=EDGES, weights=w)
    return counts / (len(x) * np.diff(EDGES))


def _draw_f(axdist, case: Case):
    xfine = np.linspace(XGRID[0], XGRID[-1], 1201)
    axdist.fill_between(xfine, np.asarray(case.f(xfine)), alpha=0.5, label="f(x)")
    axdist.legend(loc="upper left")


def _integral_panel(axint, axleg, case: Case, estimate, label, fx0):
    """Exact integral, the MC estimate scanned in mu (orange), and the autodiff tangent
    at mu0 with the standard error of the estimate (green, hidden until revealed)
    """
    i0 = float(estimate(MU0))
    grad0 = float(jax.grad(estimate)(MU0))
    i0_err = float(_stderr(fx0))
    integral = np.asarray(jax.vmap(estimate)(jnp.asarray(MU_FINE)))
    mu_exact = MU_FINE[::20]
    exact = np.asarray(jax.vmap(case.integral)(jnp.asarray(mu_exact)))

    axint.plot(
        mu_exact, exact, color="k", ls="--", lw=1, label=r"$\int dx\, p(x, \mu) f(x)$"
    )
    (trace,) = axint.plot([], [], color="C1", label=f"${label}$")
    (dot,) = axint.plot([], [], "o", color="C1")
    (tangent,) = axint.plot(
        MU_FINE,
        i0 + grad0 * (MU_FINE - MU0),
        color="C2",
        lw=4,
        alpha=0.5,
        zorder=1,  # wide and underneath so the orange trace stays visible where they agree
        label=rf"$\partial_\mu {label}$",
    )
    errbar = axint.errorbar(
        [MU0],
        [i0],
        yerr=[i0_err],
        fmt="o",
        color="C2",
        capsize=3,
        zorder=4,
        label=r"estimate at $\mu_0$, $\pm 1\sigma$",
    )
    green = [tangent, errbar.lines[0], *errbar.lines[1], *errbar.lines[2]]

    axint.set_xlim(MU_SCAN[0], MU_SCAN[-1])
    lo = min(integral.min(), exact.min(), i0 - i0_err)
    hi = max(integral.max(), exact.max(), i0 + i0_err)
    pad = 0.1 * (hi - lo)
    axint.set_ylim(lo - pad, hi + 4 * pad)
    axint.set_xlabel(r"$\mu$")
    axint.set_ylabel("Integral")
    axleg.legend(
        *axint.get_legend_handles_labels(), loc="upper left", fontsize=12, frameon=False
    )
    # hide the tangent only after the legend has copied its style
    for art in green:
        art.set_visible(False)
    return integral, trace, dot, green


def _animate(fig, show_mu, artists, integral, trace, dot, green, path):
    """Scan mu tracing the estimate, hold, then go back to mu0 and show the tangent"""

    def update(frame: int):
        if frame < len(MU_SCAN):
            mu = MU_SCAN[frame]
            show_mu(mu)
            j = np.searchsorted(MU_FINE, mu) + 1
            trace.set_data(MU_FINE[:j], integral[:j])
            dot.set_data([mu], [integral[j - 1]])
            reveal = False
        elif frame < len(MU_SCAN) + NPAUSE:
            reveal = False
        else:
            show_mu(MU0)
            dot.set_data([], [])
            reveal = True
        for art in green:
            art.set_visible(reveal)
        return (*artists, trace, dot, *green)

    nframes = len(MU_SCAN) + NPAUSE + NEND
    anim = FuncAnimation(fig, update, frames=nframes, blit=True)
    anim.save(path.with_suffix(".gif"), writer="pillow", fps=12, dpi=100)
    update(nframes - 1)
    fig.savefig(path.with_suffix(".png"), dpi=100)
    plt.close(fig)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_pathwise_animation(samples, artifacts_dir, case: Case):
    u, x0 = samples
    xs, us = np.asarray(x0), np.asarray(u)
    fig, axdist, axint, axsamp, axleg = _make_axes()
    fig.suptitle(
        rf"fixed $u_i$, $x_i = \mu + \Phi^{{-1}}(u_i)$, N = {NSAMPLES}, {case.name}"
    )

    # mu0 reference, faint
    cdf0 = np.asarray(norm.cdf(XGRID, MU0))
    h0 = _histogram(xs)
    axsamp.plot(XGRID, cdf0, color="k", alpha=0.25)
    axsamp.scatter(xs, us, color="k", s=2, alpha=0.15)
    axdist.stairs(h0, EDGES, color="k", alpha=0.25)
    _draw_f(axdist, case)

    # samples move with mu at fixed u
    (cdf_line,) = axsamp.plot(XGRID, cdf0, color="k")
    pts = axsamp.scatter(xs, us, color="k", s=2, zorder=3)
    drops = axsamp.vlines(xs, us, 1, color="C1", lw=0.5, alpha=0.08)
    hist = axdist.stairs(h0, EDGES, color="k")
    rug = axdist.vlines(xs, 0, 0.03, color="C1", lw=0.5, alpha=0.3)
    hmax = max(_histogram(xs + mu - MU0).max() for mu in MU_SCAN)
    axdist.set_ylim(0, 1.1 * hmax)

    def show_mu(mu):
        xm = xs + mu - MU0
        cdf_line.set_ydata(np.asarray(norm.cdf(XGRID, mu)))
        pts.set_offsets(np.column_stack([xm, us]))
        drops.set_segments([[(x, ui), (x, 1)] for x, ui in zip(xm, us, strict=True)])
        hist.set_data(_histogram(xm), EDGES)
        rug.set_segments([[(x, 0), (x, 0.03)] for x in xm])

    estimate = partial(pathwise_estimate, u=u, f=case.f)
    integral, trace, dot, green = _integral_panel(
        axint,
        axleg,
        case,
        estimate,
        r"\frac{1}{N}\sum_i f(x_i + \mu)",
        case.f(x0),
    )
    _animate(
        fig,
        show_mu,
        (cdf_line, pts, drops, hist, rug),
        integral,
        trace,
        dot,
        green,
        artifacts_dir / f"pathwise_gradient_{case.name}",
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_weighted_animation(samples, artifacts_dir, case: Case):
    u, x0 = samples
    xs, us = np.asarray(x0), np.asarray(u)
    fig, axdist, axint, axsamp, axleg = _make_axes()
    fig.suptitle(
        r"fixed $x_i \sim p(x, \mu_0)$, $w_i = p(x_i, \mu) / p(x_i, \mu_0)$, "
        f"N = {NSAMPLES}, {case.name}"
    )

    # samples never move: drawn once from p(x, mu0)
    axsamp.plot(XGRID, norm.cdf(XGRID, MU0), color="k")
    axsamp.scatter(xs, us, color="k", s=2, zorder=3)
    axsamp.vlines(xs, us, 1, color="C1", lw=0.5, alpha=0.08)
    axdist.vlines(xs, 0, 0.03, color="C1", lw=0.5, alpha=0.3)

    # the weight function w(x; mu) on a twin axis of the sample panel
    axw = axsamp.twinx()
    axw.set_ylabel(r"$w(x; \mu) = p(x, \mu) / p(x, \mu_0)$", color="C3")
    axw.tick_params(axis="y", colors="C3")
    wmax = max(float(weights(mu, XGRID).max()) for mu in (MU_SCAN[0], MU_SCAN[-1]))
    axw.set_ylim(0, 1.05 * wmax)
    axw.axhline(1, color="C3", lw=0.5, ls=":")
    (wline,) = axw.plot(XGRID, np.ones_like(XGRID), color="C3")

    def whist(mu):
        return _histogram(xs, np.asarray(weights(mu, x0)))

    axdist.stairs(whist(MU0), EDGES, color="k", alpha=0.25)
    _draw_f(axdist, case)
    hist = axdist.stairs(whist(MU0), EDGES, color="k")
    axdist.set_ylim(0, 1.1 * max(whist(mu).max() for mu in MU_SCAN))

    def show_mu(mu):
        wline.set_ydata(np.asarray(weights(mu, XGRID)))
        hist.set_data(whist(mu), EDGES)

    estimate = partial(weighted_estimate, x0=x0, f=case.f)
    integral, trace, dot, green = _integral_panel(
        axint,
        axleg,
        case,
        estimate,
        r"\frac{1}{N}\sum_i w_i(\mu) f(x_i)",
        case.f(x0),
    )
    _animate(
        fig,
        show_mu,
        (wline, hist),
        integral,
        trace,
        dot,
        green,
        artifacts_dir / f"weighted_gradient_{case.name}",
    )


def triangle_slope(mu, width):
    """int dx d_mu p(x, mu) f(x) for the triangle of the given width"""
    return Case("triangle", partial(triangle, width=width)).slope(mu)


def per_sample_gradients(x0, f):
    """Per-sample terms of the pathwise and weighted gradient estimators at mu0"""
    pathwise = jax.vmap(jax.grad(f))(x0)
    weighted = f(x0) * (x0 - MU0)
    return pathwise, weighted


def _trial_gradients(width, key):
    """Pathwise and weighted gradient estimates from NTRIALS independent sample sets"""

    def trial(key):
        x0 = MU0 + jax.random.normal(key, (NVAR,))
        pathwise, weighted = per_sample_gradients(x0, partial(triangle, width=width))
        return jnp.mean(pathwise), jnp.mean(weighted)

    return jax.vmap(trial)(jax.random.split(key, NTRIALS))


def test_gradient_variance(artifacts_dir):
    """Repeated trials at a fixed sample budget: which estimator is less noisy?"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    fig.suptitle(
        f"Gradient estimates of $\\partial_\\mu \\int dx\\, p(x, \\mu) f(x)$ "
        f"at $\\mu_0={MU0:g}$, {NTRIALS} trials of N = {NVAR} samples each, "
        r"triangle $f = \frac{0.2}{w} \max(0, 1 - |x|/w)$"
    )
    key = jax.random.key(42)
    for ax, width in zip(axes[:2], (SPIKY_WIDTH, WIDE_WIDTH), strict=True):
        pathwise, weighted = _trial_gradients(width, key)
        exact = float(triangle_slope(MU0, width))
        lo = float(min(jnp.min(pathwise), jnp.min(weighted)))
        hi = float(max(jnp.max(pathwise), jnp.max(weighted)))
        binw = (hi - lo) / 60
        # f' = +-0.2/w^2 for every sample inside the triangle, so the pathwise estimate
        # is quantized in steps of 0.2/(w^2 N): use a whole number of steps per bin
        q = 0.2 / width**2 / NVAR
        qbin = max(1, round(binw / q)) * q
        mean_p = float(jnp.mean(pathwise))
        bins = {
            "pathwise": mean_p
            + qbin
            * (
                np.arange(
                    np.floor((lo - mean_p) / qbin) - 1,
                    np.ceil((hi - mean_p) / qbin) + 2,
                )
                - 0.5
            ),
            "weighted": np.linspace(lo, hi, 60),
        }
        for est, label, c in (
            (pathwise, "pathwise", "C3"),
            (weighted, "weighted", "C0"),
        ):
            ax.hist(
                est,
                bins=bins[label],
                density=True,
                histtype="stepfilled",
                alpha=0.35,
                color=c,
                label=f"{label}: {jnp.mean(est):.3f} ± {jnp.std(est):.3f}",
            )
            ax.hist(est, bins=bins[label], density=True, histtype="step", color=c)
        ax.axvline(exact, color="k", ls="--", label=f"exact = {exact:.3f}")
        ax.set_title(f"half-width w = {width}")
        ax.set_xlabel(r"estimated $\partial_\mu I$")
        ax.set_ylabel("density of trials")
        ax.legend(fontsize="small")

        # same budget, same expectation; which one wins depends on the width
        assert jnp.mean(pathwise) == pytest.approx(exact, abs=0.01)
        assert jnp.mean(weighted) == pytest.approx(exact, abs=0.01)
        if width < 1:
            assert jnp.std(weighted) < jnp.std(pathwise)
        else:
            assert jnp.std(pathwise) < jnp.std(weighted)

    # std of a single N-sample estimate vs width of f, from a large sample
    ax = axes[2]
    x = MU0 + jax.random.normal(jax.random.key(7), (1_000_000,))
    widths = np.geomspace(0.05, 5.0, 50)
    stds = np.array(
        [
            [jnp.std(g) for g in per_sample_gradients(x, partial(triangle, width=w))]
            for w in widths
        ]
    ) / np.sqrt(NVAR)
    # pathwise std ~ 1/w^2 falls faster than weighted ~ 1/w: find where they cross
    crossover = np.exp(
        np.interp(0.0, np.log(stds[::-1, 0] / stds[::-1, 1]), np.log(widths[::-1]))
    )
    ax.plot(widths, stds[:, 0], color="C3", label="pathwise")
    ax.plot(widths, stds[:, 1], color="C0", label="weighted")
    for w in (SPIKY_WIDTH, WIDE_WIDTH):
        ax.axvline(w, color="gray", ls=":", lw=1)
    ax.axvline(crossover, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("half-width w of the triangle")
    ax.set_ylabel(f"std of gradient estimate (N = {NVAR})")
    ax.set_title(f"pathwise wins for w > {crossover:.1f}")
    ax.legend()
    assert SPIKY_WIDTH < crossover < WIDE_WIDTH
    fig.savefig(artifacts_dir / "gradient_variance_triangle.png", dpi=150)
    plt.close(fig)
