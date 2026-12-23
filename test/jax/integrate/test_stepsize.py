"""Tests for the boundary-aware step size controller"""

import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import AbsorberCylinder, TransformMaterialVolume
from beamline.jax.coordinates import Cartesian3, Cartesian4, Transform
from beamline.jax.emfield import SimpleEMField
from beamline.jax.geometry import BeamPipe
from beamline.jax.integrate.propagate import diffrax_solve
from beamline.jax.integrate.stochastic import stochastic_solve
from beamline.jax.kinematics import MuonStateDz


def test_start_inside_volume():
    """Starting inside a volume (negative signed distance) must still step forward

    Regression test: the controller's initial step was clipped by the *signed*
    distance, so a particle starting deep inside a volume (here the aperture, which
    contributes to the signed distance) took its first step backwards.
    """
    field = SimpleEMField(E0=Cartesian3.make(), B0=Cartesian3.make())
    px, pz = 10.0 * u.MeV, 200.0 * u.MeV
    start = MuonStateDz.make(
        position=Cartesian4.make(x=1.0 * u.mm),
        momentum=Cartesian3.make(x=px, z=pz),
        q=1,
    )
    save_z = jnp.linspace(0.0, 500.0 * u.mm, 6)
    # the track stays well inside the pipe
    ys, stats = diffrax_solve(
        field, start, save_z, aperture=BeamPipe(radius=100.0 * u.mm)
    )
    assert not stats["lost"]
    assert ys.kin.p.z == pytest.approx(save_z)
    assert ys.kin.p.x == pytest.approx(1.0 * u.mm + px / pz * save_z)


def test_crossing_step_independent_of_origin():
    """The step across a boundary has the same size wherever the coordinate origin is

    The crossing step used to scale with the coordinate, down to zero for a face at
    the origin.
    """
    length = 20.0 * u.mm

    @jax.jit
    def crossing_steps(z_entry):
        absorber = TransformMaterialVolume(
            transform=Transform.make_translation(z=z_entry + length / 2),
            material=AbsorberCylinder(
                material=MATERIALS["lithium_hydride_LiH"],
                radius=100.0 * u.mm,
                length=length,
            ),
        )
        start = MuonStateDz.make(
            position=Cartesian4.make(z=z_entry - 50.0 * u.mm),
            momentum=Cartesian3.make(z=200.0 * u.MeV),
            q=1,
        )
        _, stats = stochastic_solve(
            SimpleEMField(E0=Cartesian3.make(), B0=Cartesian3.make()),
            absorber,
            start,
            z_entry + jnp.array([-50.0, 50.0]) * u.mm,
            jr.key(0),
            record_steps=64,
        )
        return stats["steps"]

    for z_entry in (0.0, 1.0 * u.m, 100.0 * u.m):
        steps = crossing_steps(jnp.array(z_entry))
        assert steps.count <= 64
        dt = np.asarray(steps.t_end - steps.t_start)[: int(steps.count)]
        # one step across each face (double precision at 100 m is 1.4e-11 mm)
        assert np.sort(dt)[:2] == pytest.approx(2e-6 * u.mm, rel=1e-4)
        assert steps.thickness.sum() == pytest.approx(length, abs=1e-9 * u.mm)
