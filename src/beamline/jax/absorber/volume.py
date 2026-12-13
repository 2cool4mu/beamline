"""Material volumes for stochastic particle-matter interactions

A ``MaterialVolume`` is the material analogue of ``EMTensorField`` (which extends
``Volume`` for electromagnetic sources): it is a region of space (so it composes
with the boundary-aware step-size control via ``signed_time_to_boundary``) that, for a
given particle traversing a given thickness, returns the *shape parameters* of
the stochastic interaction (energy straggling now, multiple scattering later).

The stochastic stepper (``beamline.jax.integrate.stochastic``) keys on these
volumes to decide where and how to apply stochastic kicks.
"""

from __future__ import annotations

import operator
from abc import abstractmethod
from collections.abc import Sequence

import equinox as eqx
import hepunits as u
import jax
import jax.numpy as jnp

from beamline.jax.absorber.material import InteractionParams, Material
from beamline.jax.coordinates import Cartesian3, Tangent, Transform
from beamline.jax.geometry import (
    CylinderVolume,
    Volume,
)
from beamline.jax.kinematics import ParticleState
from beamline.jax.types import SBool, SFloat, SInt
from beamline.jax.util.stack import broadcast_scalar_leaves


class MaterialVolume(Volume):
    """A region of space filled with material that particles interact with

    Concrete implementations provide the ``Volume`` interface (``contains`` /
    ``signed_time_to_boundary``) to define the spatial extent, plus the two methods
    below describing the stochastic interaction.
    """

    @abstractmethod
    def characteristic_length(self) -> SFloat:
        """Maximum thickness of a single stochastic segment [mm]

        Used by the stepper to subdivide a traversal as
        ``min(characteristic_length, distance_to_boundary)``. It keeps the
        per-step ``dE/dx`` roughly constant and the straggling distribution
        well-approximated, and it controls how finely the straggling
        distribution is built up by repeated kicks.
        """

    @abstractmethod
    def interaction_params(
        self, state: ParticleState, thickness: SFloat
    ) -> InteractionParams:
        """Shape parameters of the stochastic interaction for ``state``

        Args:
            state: The incident particle state (satisfies the
                ``beamline.jax.absorber.material.IncidentParticle`` protocol).
            thickness: Path length traversed through the material [mm].

        Returns:
            ``InteractionParams`` for energy straggling. Structured so that a
            future ``MultipleScatteringParams`` can be returned alongside.
        """

    @abstractmethod
    def is_stopped(self, state: ParticleState) -> SBool:
        """Whether ``state`` is in this material and should be considered stopped

        Used by the solvers to mark a particle ``STOPPED_IN_MATERIAL``.
        """


class TransformMaterialVolume(MaterialVolume):
    """A MaterialVolume placed in the world via a rigid-body Transform

    Follows the same pattern as ``TransformEMField``: all queries are
    transformed into the local frame.
    """

    transform: Transform
    """Rigid transform placing the inner volume in global coordinates"""
    material: MaterialVolume
    """Inner material volume defined in its own local coordinates"""

    def characteristic_length(self) -> SFloat:
        return self.material.characteristic_length()

    def interaction_params(
        self, state: ParticleState, thickness: SFloat
    ) -> InteractionParams:
        local_state = eqx.tree_at(
            lambda x: x.kin, state, self.transform.tangent_to_local(state.kin)
        )
        return self.material.interaction_params(local_state, thickness)

    def is_stopped(self, state: ParticleState) -> SBool:
        local_state = eqx.tree_at(
            lambda x: x.kin, state, self.transform.tangent_to_local(state.kin)
        )
        return self.material.is_stopped(local_state)

    def contains(self, point: Cartesian3) -> SBool:
        return self.material.contains(self.transform.to_local(point))

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        return self.material.signed_time_to_boundary(
            self.transform.tangent_to_local(ray)
        )


class AbsorberCylinder(MaterialVolume, CylinderVolume):
    """A solid cylindrical absorber, centered at the origin with axis along z

    Geometry mirrors ``beamline.jax.rfcavity.pillbox.PillboxCavity``: the
    cylindrical side plus the two end disks bound the volume.
    """

    material: Material = eqx.field(static=True)
    """The material filling the cylinder (a static, hashable config object)"""
    radius: SFloat
    """Cylinder radius [mm]"""
    length: SFloat
    """Cylinder length along z [mm]"""
    char_length: SFloat = 5.0 * u.mm
    """Characteristic segment length for stochastic subdivision [mm]"""
    min_range: float = eqx.field(static=True, default=1.0 * u.mm)
    """A particle whose CSDA range is below this is considered stopped [mm]

    See ``Material.stopping_momentum``.
    """

    def characteristic_length(self) -> SFloat:
        return self.char_length

    def interaction_params(
        self, state: ParticleState, thickness: SFloat
    ) -> InteractionParams:
        return self.material.interaction_params(state, thickness)

    def is_stopped(self, state: ParticleState) -> SBool:
        p_stop = self.material.stopping_momentum(
            self.min_range, float(state.mass), abs(float(state.charge))
        )
        pmag = abs(state.kin.t.to_cartesian3())
        return self.contains(state.kin.p.to_cartesian3()) & (pmag < p_stop)


class SumMaterialVolume(MaterialVolume):
    """Union of non-overlapping material volumes (mirrors ``SumField``)

    Interaction parameters come from whichever component contains the point
    (the first component if none does, see ``StackedMaterialVolume``). The
    result is undefined if two components overlap.
    """

    components: list[MaterialVolume]

    def characteristic_length(self) -> SFloat:
        return jnp.min(jnp.array([c.characteristic_length() for c in self.components]))

    def contains(self, point: Cartesian3) -> SBool:
        return jnp.any(jnp.array([c.contains(point) for c in self.components]))

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        ds = jnp.array([c.signed_time_to_boundary(ray) for c in self.components])
        return ds[jnp.argmin(jnp.abs(ds))]

    def interaction_params(
        self, state: ParticleState, thickness: SFloat
    ) -> InteractionParams:
        point = state.kin.p.to_cartesian3()
        inside = jnp.array([c.contains(point) for c in self.components])
        per = [c.interaction_params(state, thickness) for c in self.components]
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *per)
        return jax.tree.map(lambda x: x[jnp.argmax(inside)], stacked)

    def is_stopped(self, state: ParticleState) -> SBool:
        return jnp.any(jnp.array([c.is_stopped(state) for c in self.components]))


class StackedMaterialVolume(MaterialVolume):
    """Union of non-overlapping, identically-structured material volumes

    The material analogue of ``StackedField``: every array leaf of ``volumes``
    carries a leading axis indexing the member, e.g. from ``eqx.filter_vmap`` over
    a function returning a ``TransformMaterialVolume``, or from ``stack``.
    Geometry queries are vmapped, so trace and compile cost do not grow with the
    number of members, and ``interaction_params`` is evaluated once, for the
    member containing the particle, rather than once
    per member as in ``SumMaterialVolume``.
    """

    volumes: MaterialVolume = eqx.field(converter=broadcast_scalar_leaves)
    """A batched material volume, with a leading axis on all array leaves

    Python scalar leaves are broadcast to the batch size on construction.
    """

    @classmethod
    def stack(cls, volumes: Sequence[MaterialVolume]) -> StackedMaterialVolume:
        """Stack identically-structured volumes along a new leading axis"""
        return cls(volumes=jax.tree.map(lambda *xs: jnp.stack(xs), *volumes))

    def __len__(self) -> int:
        leaves = jax.tree.leaves(eqx.filter(self.volumes, eqx.is_array))
        return leaves[0].shape[0]

    def unstack(self) -> list[MaterialVolume]:
        """Split into a list of the individual (unbatched) volumes"""
        arrays, static = eqx.partition(self.volumes, eqx.is_array)
        return [
            eqx.combine(jax.tree.map(operator.itemgetter(i), arrays), static)
            for i in range(len(self))
        ]

    def _member(self, index: SInt) -> MaterialVolume:
        return jax.tree.map(lambda x: x[index], self.volumes)

    def _inside(self, point: Cartesian3):
        return eqx.filter_vmap(lambda v: v.contains(point))(self.volumes)

    def characteristic_length(self) -> SFloat:
        lengths = eqx.filter_vmap(lambda v: jnp.asarray(v.characteristic_length()))(
            self.volumes
        )
        return jnp.min(lengths)

    def contains(self, point: Cartesian3) -> SBool:
        return jnp.any(self._inside(point))

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        ds = eqx.filter_vmap(lambda v: jnp.asarray(v.signed_time_to_boundary(ray)))(
            self.volumes
        )
        return ds[jnp.argmin(jnp.abs(ds))]

    def interaction_params(
        self, state: ParticleState, thickness: SFloat
    ) -> InteractionParams:
        # Outside every member this falls back to member 0 (argmax of all-False).
        # Callers mask the result there, but it must still be a real material:
        # all-zero params (beta, p, Z = 0) make the samplers produce NaN, which
        # the mask hides in the values but not in their gradients.
        inside = self._inside(state.kin.p.to_cartesian3())
        return self._member(jnp.argmax(inside)).interaction_params(state, thickness)

    def is_stopped(self, state: ParticleState) -> SBool:
        return jnp.any(eqx.filter_vmap(lambda v: v.is_stopped(state))(self.volumes))
