"""Shared helpers for gradient checks: autodiff vs measured slopes

A gradient check reruns a simulation at slightly shifted parameter values,
fits the slope of an observable through those runs (the measured slope),
and compares it with the derivative from automatic differentiation.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

from beamline.jax.integrate.stochastic import StochasticKick, energy_loss_kick


def mean_energy_loss_sampler(params, key):
    """Deterministic stand-in for the straggling sampler: always the mean loss"""
    return params.mean_energy_loss, jnp.zeros_like(params.mean_energy_loss)


# Mean energy loss and no scattering: tracking is deterministic, so rerunning
# at shifted parameter values measures a derivative
MEAN_KICK = StochasticKick(straggling=energy_loss_kick(mean_energy_loss_sampler))


def _linear_fit(dx, ys):
    """Least-squares line through the runs: (slope, its error, intercept)

    The runs must be on both sides of the nominal value (dx = 0), so the fitted
    slope is the derivative there rather than a one-sided one; for runs placed
    symmetrically, curvature does not bias it. The error comes from the scatter
    of the runs about the line, so noise, curvature or a kink all show up as a
    larger error.
    """
    if not (np.any(dx < 0) and np.any(dx > 0)):
        raise ValueError("need runs on both sides of the nominal value")
    xm, ym = dx.mean(), ys.mean()
    sxx = np.sum((dx - xm) ** 2)
    slope = np.sum((dx - xm) * (ys - ym)) / sxx
    intercept = ym - slope * xm
    resid = ys - (intercept + slope * dx)
    err = np.sqrt(np.sum(resid**2) / (len(dx) - 2) / sxx)
    return slope, err, intercept


class Quantity(NamedTuple):
    """How to label a scanned parameter or an observable in gradient checks"""

    description: str  # in words, e.g. "RF phase"
    tex: str  # symbol in matplotlib mathtext, without $
    text: str  # symbol in plain text, e.g. "φ_RF"
    unit: float  # display unit, in internal (CLHEP) units
    unit_label: str  # display unit in plain text, e.g. "A/mm²"


def write_gradient_artifacts(artifacts_dir, stem, scans, title):
    """Compare autodiff with slopes measured from parameter scans (text + figure)

    ``scans`` maps a parameter name to a dict with ``parameter`` and
    ``observable`` (each a ``Quantity``), ``dx`` (the parameter changes, on
    both sides of 0), ``ys`` (the observable at each), and ``forward`` and
    ``reverse`` (the autodiff derivatives d observable / d parameter).

    The measured slope is a linear fit to the simulation runs at the
    shifted parameter values, with an error from the scatter of the runs about
    the line. Writes ``<stem>.png`` (one panel per parameter) and ``<stem>.txt``
    (a table with one row per parameter, in display units).

    Returns ``{name: {"slope", "err", "forward", "reverse"}}``, in internal
    units, for assertions.
    """
    results = {}
    rows = []
    fig, axes = plt.subplots(
        len(scans), 1, figsize=(7, 3.0 * len(scans)), squeeze=False
    )
    for ax, (name, sc) in zip(axes[:, 0], scans.items(), strict=True):
        dx, ys = np.asarray(sc["dx"], float), np.asarray(sc["ys"], float)
        # fit the changes: the observable can be ~1e3 times its changes
        dy = ys - ys.mean()
        slope, err, intercept = _linear_fit(dx, dy)
        fwd, rev = sc["forward"], sc["reverse"]
        results[name] = {"slope": slope, "err": err, "forward": fwd, "reverse": rev}

        par, obs = sc["parameter"], sc["observable"]
        scale = par.unit / obs.unit  # internal slope -> display units
        units = f"{obs.unit_label} per {par.unit_label}"
        derivative = f"∂{obs.text}/∂{par.text}"
        rows.append(
            [
                derivative,
                f"{slope * scale:+.6e} ± {err * scale:.1e}",
                f"{fwd * scale:+.6e}",
                f"{rev * scale:+.6e}",
                f"{(fwd - slope) / abs(slope):+.1e}",
                f"{abs(fwd - slope) / err:.1f}",
                units,
            ]
        )

        # plot relative to the fitted line's value at the nominal parameter
        dense = np.linspace(dx.min(), dx.max(), 200)
        ax.plot(
            dx / par.unit,
            (dy - intercept) / obs.unit,
            "o",
            mfc="white",
            label="scanned points",
        )
        for value, style, label in [
            (
                slope,
                "-",
                f"measured slope: {slope * scale:+.6g} ± {err * scale:.1g}",
            ),
            (fwd, "--", f"forward-mode AD: {fwd * scale:+.6g}"),
            (rev, ":", f"reverse-mode AD: {rev * scale:+.6g}"),
        ]:
            ax.plot(
                dense / par.unit, value * dense / obs.unit, style, lw=1.2, label=label
            )
        ax.set_title(
            f"{obs.description.capitalize()} ${obs.tex}$ vs {par.description} ${par.tex}$",
            loc="left",
        )
        ax.set(
            xlabel=f"$\\Delta {par.tex}$ [{par.unit_label}]",
            ylabel=f"$\\Delta {obs.tex}$ [{obs.unit_label}]",
        )
        ax.legend(
            fontsize=7.5,
            frameon=False,
            title=f"$\\partial {obs.tex} / \\partial {par.tex}$ [{units}]",
            title_fontsize=8,
        )
        ax.grid(alpha=0.3)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(artifacts_dir / f"{stem}.png", dpi=140)
    plt.close(fig)

    header = [
        "derivative",
        "measured slope",
        "forward-mode AD",
        "reverse-mode AD",
        "(AD - measured)/measured",
        "|AD - measured|/σ",  # noqa: RUF001
        "units",
    ]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]

    def fmt(row):
        return "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip()

    lines = [fmt(header), fmt(["-" * w for w in widths]), *map(fmt, rows)]
    (artifacts_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return results
