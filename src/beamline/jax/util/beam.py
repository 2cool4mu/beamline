"""Beam moments of a batch of particle states"""

from typing import TypedDict

import jax.numpy as jnp
from jax import Array

from beamline.jax.kinematics import ParticleState
from beamline.jax.types import SFloat, Vec3


class BeamMoments(TypedDict):
    """Optical functions, emittances and moments of a beam (see ``beam_moments``)"""

    eps_t: SFloat
    """Normalized transverse emittance, det(cov(x, px, y, py))^(1/4) / m [mm]"""
    beta_t: SFloat
    """Transverse beta function, (<x^2> + <y^2>) <pz> / (2 m eps_t) [mm]"""
    alpha_t: SFloat
    """Transverse alpha function, -(<x px> + <y py>) / (2 m eps_t)"""
    l_kin: SFloat
    """Mean kinetic angular momentum, <x py - y px> [mm MeV]"""
    eps_l: SFloat
    """Normalized longitudinal emittance, det(cov(ct, E))^(1/2) / m [mm]"""
    pz_mean: SFloat
    """Mean longitudinal momentum [MeV]"""
    energy_mean: SFloat
    """Mean total energy [MeV]"""
    ct_mean: SFloat
    """Mean arrival time [mm]"""
    r_rms: SFloat
    """RMS radius about the z axis [mm]"""
    energy_std: SFloat
    """Standard deviation of the energy [MeV]"""
    ct_std: SFloat
    """Standard deviation of the arrival time [mm]"""
    plane_normal: Vec3
    """Unit normal of the plane best fitting the positions, oriented downstream

    Worth checking along with the residuals: a short or narrow beam fits some
    plane well even if that plane is not transverse to the motion.
    """
    plane_residual_mean: SFloat
    """Mean distance of the particles from the best-fit plane [mm]"""
    plane_residual_max: SFloat
    """Maximum distance of the particles from the best-fit plane [mm]"""


def beam_moments(states: ParticleState, mask: Array | None = None) -> BeamMoments:
    """Optical functions and emittances of a beam at a common plane

    Computed from second moments of the kinetic phase-space coordinates, following
    the usual solenoid-channel (e.g. G4beamline/ecalc9) conventions.

    The moments are only meaningful if the particles are at a common reference
    plane, which a batch of states does not guarantee. It is not enforced here:
    check the ``plane_*`` entries of the result.

    Args:
        states: Particle states, with a single leading axis indexing particles
        mask: Optional per-particle boolean selection (e.g. surviving particles)

    Raises:
        ValueError: if ``states`` does not have exactly one batch axis
    """
    pos, mom = states.kin.p, states.kin.t
    if pos.coords.ndim != 2 or mom.coords.ndim != 2:
        msg = (
            "beam_moments needs states with one batch axis, got coordinate shapes "
            f"{pos.coords.shape} and {mom.coords.shape}"
        )
        raise ValueError(msg)
    weights = None if mask is None else mask.astype(pos.coords.dtype)
    mass = states.mass
    x, y, ct = pos.x, pos.y, pos.ct
    px, py, pz, energy = mom.x, mom.y, mom.z, mom.ct

    cov_t = jnp.cov(jnp.stack([x, px, y, py]), aweights=weights)
    eps_t = jnp.linalg.det(cov_t) ** 0.25 / mass
    pz_mean = jnp.average(pz, weights=weights)
    cov_l = jnp.cov(jnp.stack([ct, energy]), aweights=weights)

    # Orthogonal least-squares plane: the normal is the singular vector of the
    # centered positions with the smallest singular value
    xyz = pos.to_cartesian3().coords
    centered = xyz - jnp.average(xyz, axis=0, weights=weights)
    if mask is not None:
        centered = jnp.where(mask[:, None], centered, 0.0)
    normal = jnp.linalg.svd(centered, full_matrices=False)[2][-1]
    mean_p3 = jnp.average(mom.to_cartesian3().coords, axis=0, weights=weights)
    normal = jnp.where(normal @ mean_p3 < 0.0, -normal, normal)
    residual = jnp.abs(centered @ normal)

    return {
        "eps_t": eps_t,
        "beta_t": (cov_t[0, 0] + cov_t[2, 2]) * pz_mean / (2 * mass * eps_t),
        "alpha_t": -(cov_t[0, 1] + cov_t[2, 3]) / (2 * mass * eps_t),
        "l_kin": jnp.average(x * py - y * px, weights=weights),
        "eps_l": jnp.sqrt(jnp.linalg.det(cov_l)) / mass,
        "pz_mean": pz_mean,
        "energy_mean": jnp.average(energy, weights=weights),
        "ct_mean": jnp.average(ct, weights=weights),
        "r_rms": jnp.sqrt(jnp.average(x**2 + y**2, weights=weights)),
        "energy_std": jnp.sqrt(cov_l[1, 1]),
        "ct_std": jnp.sqrt(cov_l[0, 0]),
        "plane_normal": normal,
        "plane_residual_mean": jnp.average(residual, weights=weights),
        "plane_residual_max": jnp.max(residual),
    }
