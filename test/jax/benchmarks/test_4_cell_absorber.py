"""Benchmark 4: nominal-emittance beam through the cooling cell with absorbers.

Table 5 of the cooling code benchmarking note.
"""

import cooling_common as cc
import equinox as eqx
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import (
    AbsorberCylinder,
    StackedMaterialVolume,
    TransformMaterialVolume,
)
from beamline.jax.coordinates import Transform
from beamline.jax.geometry import BeamPipe
from beamline.jax.integrate.stochastic import stochastic_solve
from beamline.jax.kinematics import MuonStateDz
from beamline.jax.util.beam import beam_moments

N_BEAM = 2000
N_Z = 201
SEED = 20240703
# Table 5 parameters for the nominal-emittance beam
BETA_PERP = 107.0 * u.mm
EPS_PERP = 2.5 * u.mm
SIGMA_T = 0.1117 * u.ns
SIGMA_E = 11.68 * u.MeV


def test_moments_closure():
    """Test closure of initial beam moments.

    Round-trip test of cc.make_beam and beam_moments
    """
    beam = cc.make_beam(
        jr.key(SEED),
        N_BEAM,
        momentum=cc.REF_MOMENTUM,
        beta_perp=BETA_PERP,
        eps_perp=EPS_PERP,
        sigma_t=SIGMA_T,
        sigma_E=SIGMA_E,
    )
    init_moments = beam_moments(beam)
    rtol = 4 / jnp.sqrt(N_BEAM)
    assert init_moments["beta_t"] == pytest.approx(BETA_PERP, rel=rtol)
    assert init_moments["eps_t"] == pytest.approx(EPS_PERP, rel=rtol)
    assert init_moments["ct_mean"] == pytest.approx(
        0.0 * u.mm, abs=rtol * SIGMA_T * u.c_light
    )
    assert init_moments["ct_std"] == pytest.approx(SIGMA_T * u.c_light, rel=rtol)
    e_mean_expected = jnp.sqrt(
        cc.REF_MOMENTUM**2
        + beam.mass**2
        + 2 * (EPS_PERP * beam.mass * cc.REF_MOMENTUM / (BETA_PERP))
    )
    assert init_moments["energy_mean"] == pytest.approx(
        e_mean_expected, abs=rtol * SIGMA_E
    )
    assert init_moments["energy_std"] == pytest.approx(SIGMA_E, rel=rtol)


@pytest.mark.extended
def test_benchmark_4_cooling_cell_absorber(artifacts_dir):
    """Two LiH absorbers of half the Table 5 thickness, one at each end, so the
    beam crosses one full absorber length per cell.

    The absorber is the Table 1 MICE 6Li-enriched LiH (rho = 0.69), as Table 5
    specifies. Predicted for 10 mm of it at 200 MeV/c:
      dE = 1.628 MeV, X0 = 1020 mm, x/X0 = 0.0098
      transverse: cooling -0.920%, heating +0.235%, net -0.69%
      longitudinal: sigma_E 11.680 -> 11.688 MeV (+0.06%)
      RF: transit-time factor 0.652, gain 3.687 MeV, net +2.06 MeV per cell
    """
    field = cc.cooling_cell_field()
    lih = MATERIALS["lithium_hydride_MICE"]

    # An absorber at each end, as one vmapped volume
    def place(zc):
        return TransformMaterialVolume(
            transform=Transform.make_translation(z=zc),
            material=AbsorberCylinder(
                material=lih, radius=cc.APERTURE, length=cc.ABSORBER_HALF
            ),
        )

    absorbers = StackedMaterialVolume(
        volumes=eqx.filter_vmap(place)(
            jnp.array([cc.ABSORBER_HALF / 2, cc.CELL_LENGTH - cc.ABSORBER_HALF / 2])
        )
    )

    beam = cc.make_beam(
        jr.key(SEED),
        N_BEAM,
        momentum=cc.REF_MOMENTUM,
        beta_perp=BETA_PERP,
        eps_perp=EPS_PERP,
        sigma_t=SIGMA_T,
        sigma_E=SIGMA_E,
    )
    zs = jnp.linspace(0.0 * u.mm, cc.CELL_LENGTH, N_Z)
    keys = jr.split(jr.key(SEED + 1), N_BEAM)

    def make_run(kick):
        @jax.jit
        @jax.vmap
        def run(start: MuonStateDz, key) -> MuonStateDz:
            ys, _ = stochastic_solve(
                field,
                absorbers,
                start,
                zs,
                key,
                kick=kick,
                aperture=BeamPipe(radius=cc.APERTURE),
            )
            return ys

        return run

    track = make_run(cc.KICK)(beam, keys)
    baseline = make_run(None)(beam, keys)

    survived = np.asarray(track.is_alive()[:, -1] & baseline.is_alive()[:, -1])
    transmission = float(np.asarray(track.is_alive()[:, -1]).mean())

    metadata = {
        "benchmark": "4, Table 5 (nominal emittance), 5 mm LiH at each end",
        "material": lih.name,
        "density_g_cm3": f"{lih.density / (u.g / u.cm3):.5f}",
        "absorber_half_thickness_mm": cc.ABSORBER_HALF / u.mm,
        "n_particles": N_BEAM,
        "transmission": f"{transmission:.6f}",
        "rf_phase_deg": cc.RF_PHASE_DEG,
    }
    moments = cc.write_cell_artifacts(
        artifacts_dir, "benchmark_4_cell_absorber", zs, track, survived, metadata
    )

    base = cc.write_cell_artifacts(
        artifacts_dir,
        "benchmark_4_cell_absorber_no_kicks",
        zs,
        baseline,
        survived,
        metadata,
    )
    # The moments are only meaningful at a common reference plane
    for m in (moments, base):
        assert np.max(m["plane_residual_max"]) < 0.1 * u.mm
    assert transmission > 0.5, f"transmission {transmission:.3f} implausibly low"

    def across(i0, i1):
        """eps_t change between save points i0 and i1, relative to transport alone"""
        kicked = moments["eps_t"][i1] / moments["eps_t"][i0]
        bare = base["eps_t"][i1] / base["eps_t"][i0]
        return kicked / bare - 1.0

    z = np.asarray(zs)
    after_first = int(np.searchsorted(z, cc.ABSORBER_HALF))
    before_second = int(np.searchsorted(z, cc.CELL_LENGTH - cc.ABSORBER_HALF)) - 1
    d1, d2 = across(0, after_first), across(before_second, -1)
    assert d1 < 0, f"first absorber did not cool: {d1:+.3%}"
    assert d2 < 0, f"second absorber did not cool: {d2:+.3%}"
