"""Tests for the material volume geometry (``AbsorberCylinder``)."""

import hepunits as u
import jax
import jax.numpy as jnp
import pytest

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import (
    AbsorberCylinder,
    StackedMaterialVolume,
    SumMaterialVolume,
    TransformMaterialVolume,
)
from beamline.jax.coordinates import Cartesian3, Cartesian4, Tangent, Transform
from beamline.jax.kinematics import MuonStateDz

ABSORBER_RADIUS = 100.0 * u.mm
ABSORBER_LENGTH = 100.0 * u.mm


def make_absorber(char_length: float = 10.0 * u.mm) -> AbsorberCylinder:
    return AbsorberCylinder(
        material=MATERIALS["lithium_hydride_LiH"],
        radius=ABSORBER_RADIUS,
        length=ABSORBER_LENGTH,
        char_length=char_length,
    )


def test_absorber_geometry():
    """contains/signed_time_to_boundary match the expected cylindrical bounds."""
    absorber = make_absorber()

    assert bool(absorber.contains(Cartesian3.make()))  # origin, inside
    assert not bool(absorber.contains(Cartesian3.make(z=100.0 * u.mm)))  # past end
    assert not bool(absorber.contains(Cartesian3.make(x=150.0 * u.mm)))  # past radius

    # On-axis ray approaching the front face (at z = -length/2 = -50 mm) from
    # z = -200 mm at unit speed: outside, nearest surface 150 mm ahead → positive.
    entering = Tangent(p=Cartesian3.make(z=-200.0 * u.mm), t=Cartesian3.make(z=1.0))
    assert float(absorber.signed_time_to_boundary(entering)) == pytest.approx(
        150.0 * u.mm, rel=1e-6
    )

    # A ray offset beyond the radius, parallel to the axis, never enters → inf.
    missing = Tangent(
        p=Cartesian3.make(x=150.0 * u.mm, z=-200.0 * u.mm), t=Cartesian3.make(z=1.0)
    )
    assert jnp.isinf(absorber.signed_time_to_boundary(missing))


def test_characteristic_length():
    """char_length for a fast particle, a fraction of the range for a slow one"""
    absorber = make_absorber()

    def muon(pz, z=0.0):
        return MuonStateDz.make(
            position=Cartesian4.make(z=z), momentum=Cartesian3.make(z=pz), q=1
        )

    slow = muon(30.0 * u.MeV)
    csda_range = absorber.material.csda_range(30.0 * u.MeV, slow.mass, 1.0)
    limit = absorber.range_fraction * csda_range
    assert limit < 0.5 * u.mm
    assert absorber.characteristic_length(muon(200.0 * u.MeV)) == 10.0 * u.mm
    assert absorber.characteristic_length(slow) == pytest.approx(limit, rel=1e-3)
    # bounded from below, by the range at which a particle is stopped
    assert absorber.characteristic_length(muon(1.0 * u.MeV)) == pytest.approx(
        absorber.range_fraction * absorber.min_range
    )
    # the choice of the step size is not differentiated
    grad = jax.grad(lambda pz: absorber.characteristic_length(muon(pz)))
    assert grad(30.0 * u.MeV) == 0.0

    # in a composite, the volume that contains the particle decides
    def place(char_length, z):
        return TransformMaterialVolume(
            transform=Transform.make_translation(z=z),
            material=make_absorber(char_length=char_length),
        )

    volumes = [place(3.0 * u.mm, 0.0), place(7.0 * u.mm, 1.0 * u.m)]
    for composite in (SumMaterialVolume(volumes), StackedMaterialVolume.stack(volumes)):
        for z, expected in ((0.0, 3.0 * u.mm), (1.0 * u.m, 7.0 * u.mm)):
            fast = muon(200.0 * u.MeV, z=z)
            assert composite.characteristic_length(fast) == pytest.approx(expected)
            slow = muon(30.0 * u.MeV, z=z)
            assert composite.characteristic_length(slow) == pytest.approx(
                limit, rel=1e-3
            )
