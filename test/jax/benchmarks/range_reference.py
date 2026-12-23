"""Reference distribution for energy loss in a slab, without a solver or sampling

The total range of a particle is the path length it has covered plus its remaining CSDA
range. Along the mean path the remaining range falls by exactly the path length, and an
energy loss that is larger than the mean by d shortens the total range by d / S(T), with
S the stopping power. So the total range is the CSDA range at the entry, minus a sum of
independent Vavilov variables, one for each thin slice of the slab. It is defined for a
particle that leaves the slab and for one that stops in it.

This is first order in the fluctuations, plus the mean of the second-order term.
The cumulative probability is good to about 0.002 for the thick absorbers of benchmark
3.1, and to about 0.01 for 30 MeV/c muons that stop in liquid hydrogen (compared to the
solver with short steps, and to a separate brute-force sampling).

The stopping power, xi and Wmax are those of the ``Material``, so a comparison tests how
the solver adds up its steps, not these inputs.
"""

import hepunits as u
import jax
import jax.numpy as jnp
import numpy as np

from beamline.jax.absorber.material import Material
from beamline.jax.coordinates import Cartesian3, Cartesian4
from beamline.jax.kinematics import MuonStateDz
from beamline.numpy.vavilov import vavilov_sum_cdf
from beamline.units import MUON_MASS

N_TABLE = 4000


def total_range_cdf(
    total_range,
    *,
    material: Material,
    momentum: float,
    thickness: float,
    min_range: float,
    n_slices: int = 64,
):
    """Cumulative probability of a muon's total range [mm] in a slab

    Args:
        total_range: Path length in the slab plus the CSDA range left at its end [mm]
        material: The material of the slab
        momentum: Momentum at the entry [MeV]
        thickness: Thickness of the slab [mm]
        min_range: The muon is stopped once its CSDA range is below this [mm]
        n_slices: Number of slices for the convolution
    """

    def tabulate(p):
        muon = MuonStateDz.make(
            position=Cartesian4.make(), momentum=Cartesian3.make(z=p), q=1
        )
        params = material.interaction_params(muon, 1.0 * u.mm)
        energy = muon.kin.t.ct
        csda_range = material.csda_range(p, muon.mass, 1.0)
        return csda_range, energy, params

    # per mm of path
    csda_range, energy, params = jax.tree.map(
        np.asarray,
        jax.vmap(tabulate)(jnp.geomspace(0.06 * MUON_MASS, momentum, N_TABLE)),
    )
    stopping_power = params.mean_energy_loss
    wmax = params.xi / params.kappa
    beta2 = params.beta**2

    entry_range = csda_range[-1]
    path = min(thickness, entry_range - min_range)
    step = path / n_slices
    remaining = entry_range - (np.arange(n_slices) + 0.5) * step

    def at_slices(values):
        return np.interp(remaining, csda_range, values)

    # Mean of the second-order term, R''(T) <d^2> / 2, where R'(T) = 1 / S(T)
    variance = params.xi * wmax * (1 - beta2 / 2)
    curvature = -np.gradient(stopping_power, energy) / stopping_power**2
    shift = np.sum(at_slices(0.5 * curvature * variance)) * step

    # the range is short when the energy loss is large
    return 1 - vavilov_sum_cdf(
        entry_range + shift - np.asarray(total_range),
        scale=at_slices(wmax / stopping_power),
        kappa=at_slices(params.kappa) * step,
        beta2=at_slices(beta2),
    )
