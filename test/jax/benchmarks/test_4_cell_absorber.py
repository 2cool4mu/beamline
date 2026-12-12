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
from beamline.jax.export.usd import add_trajectories, add_volume, make_stage, save_usdz
from beamline.jax.geometry import BeamPipe
from beamline.jax.integrate.stochastic import stochastic_solve
from beamline.jax.kinematics import MuonStateDz

N_BEAM = 2000
N_Z = 201
SEED = 20240703


@pytest.mark.extended
def test_benchmark_4_cooling_cell_absorber(artifacts_dir):
    """Two LiH absorbers of half the Table 5 thickness, one at each end, so the
    beam crosses one full absorber length per cell.

    Predicted for 10 mm of the PDG LiH entry (rho = 0.82) at 200 MeV/c:
      dE = 1.7145 MeV, X0 = 970.9 mm, x/X0 = 0.0103
      transverse: cooling -0.970%, heating +0.247%, net -0.72%
      longitudinal: sigma_E 11.680 -> 11.688 MeV (+0.065%)
      RF: transit-time factor 0.652, gain 3.687 MeV, net +1.97 MeV per cell
    """
    field = cc.cooling_cell_field()
    lih = MATERIALS["lithium_hydride_LiH"]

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
        beta_perp=107.0 * u.mm,
        eps_perp=2.5 * u.mm,
        sigma_t=0.1117 * u.ns,
        sigma_E=11.68 * u.MeV,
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
        "note": "density is the PDG 0.82 g/cm3; benchmark Table 1 specifies 0.69",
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


def test_benchmark_4_usd(artifacts_dir):
    """Export the benchmark 4 cell, with 20 tracked muons, to a .usdz scene"""
    pytest.importorskip("pxr", reason="usd-core not installed")
    field = cc.cooling_cell_field()

    def place(zc):
        return TransformMaterialVolume(
            transform=Transform.make_translation(z=zc),
            material=AbsorberCylinder(
                material=MATERIALS["lithium_hydride_LiH"],
                radius=cc.APERTURE,
                length=cc.ABSORBER_HALF,
            ),
        )

    absorbers = StackedMaterialVolume(
        volumes=eqx.filter_vmap(place)(
            jnp.array([cc.ABSORBER_HALF / 2, cc.CELL_LENGTH - cc.ABSORBER_HALF / 2])
        )
    )
    beam = cc.make_beam(
        jr.key(SEED),
        20,
        momentum=cc.REF_MOMENTUM,
        beta_perp=107.0 * u.mm,
        eps_perp=2.5 * u.mm,
        sigma_t=0.1117 * u.ns,
        sigma_E=11.68 * u.MeV,
    )
    zs = jnp.linspace(0.0 * u.mm, cc.CELL_LENGTH, N_Z)
    aperture = BeamPipe(radius=cc.APERTURE)

    @jax.jit
    @jax.vmap
    def run(start: MuonStateDz, key) -> MuonStateDz:
        ys, _ = stochastic_solve(
            field, absorbers, start, zs, key, kick=cc.KICK, aperture=aperture
        )
        return ys

    track = run(beam, jr.split(jr.key(SEED + 1), 20))

    stage = make_stage(str(artifacts_dir / "benchmark_4_cell_absorber.usdz"))
    add_volume(stage, "/beamline/field", field)
    add_volume(stage, "/beamline/absorbers", absorbers)
    # add_trajectories wants (time, particle), run returns (particle, time)
    add_trajectories(
        stage, "/trajectories", jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), track)
    )
    save_usdz(stage)
    for i in range(2):
        assert stage.GetPrimAtPath(f"/beamline/absorbers/absorber_cylinder_{i}")
