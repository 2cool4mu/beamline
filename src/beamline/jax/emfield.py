from __future__ import annotations

import operator
from abc import abstractmethod
from collections.abc import Sequence
from functools import reduce

import equinox as eqx
import hepunits as u
import jax
import jax.numpy as jnp

from beamline.jax.coordinates import Cartesian3, Cartesian4, Tangent, Transform
from beamline.jax.geometry import Volume
from beamline.jax.types import SBool, SFloat
from beamline.jax.util.stack import broadcast_scalar_leaves


class EMTensorField(Volume):
    """Electromagnetic field interface

    All sources of EM fields should implement this interface, which is designed to be
    compatible with the Lorentz force equation.

    Concrete implementations should implement field_strength, which returns the electric and
    magnetic field components at a given point. They should also implement the Volume interface,
    to define the region of space where the field is non-zero.
    """

    @abstractmethod
    def field_strength(
        self, point: Cartesian4
    ) -> tuple[Tangent[Cartesian3], Tangent[Cartesian3]]:
        """Field strength tensor components at a given point

        Args:
            point: Point in spacetime where the field is evaluated [mm]

        Returns:
            E, B: Electric and Magnetic field components at the given point
                Electric field in [MeV/e/mm] (i.e. gigavolt/m)
                Magnetic field in [MeV*ns/e/mm^2] (i.e. kilotesla)
        """

    def __call__(self, vec: Tangent[Cartesian4]) -> Tangent[Cartesian4]:
        """Return the field tensor contracted with a tangent vector at a point

        The result is a tangent vector at the same point. Formally this should return
        a covector, but we raise the index using the Minkowski metric.

        Args:
            vec: Tangent four-momentum (i.e. dx is scaled by mass) [MeV]

        Returns:
            Change in [MeV/mm * MeV/e]. Scale by q/mc^2 to get dpc/dctau.
        """
        E, B = self.field_strength(vec.p)
        Etmp = E.t
        Btmp = B.t * u.c_light
        p = vec.t
        Egy = Etmp.x * p.x + Etmp.y * p.y + Etmp.z * p.z
        pxc = Etmp.x * p.ct + Btmp.z * p.y - Btmp.y * p.z
        pyc = Etmp.y * p.ct - Btmp.z * p.x + Btmp.x * p.z
        pzc = Etmp.z * p.ct + Btmp.y * p.x - Btmp.x * p.y
        return Tangent(
            p=vec.p,
            t=Cartesian4.make(x=pxc, y=pyc, z=pzc, ct=Egy),
        )

    def potential(self, point: Cartesian4) -> Tangent[Cartesian4]:
        """Four-potential A^mu = (A_x, A_y, A_z, phi/c) at a point

        Optional: fields that implement it can be contracted with
        :meth:`contract_potential` instead of :meth:`__call__`. The gauge is up
        to the implementation.

        Args:
            point: Point in spacetime where the potential is evaluated [mm]

        Returns:
            A^mu as a tangent vector at ``point``, in [MeV*ns/e/mm] (i.e. B * length)
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement potential")

    def contract_potential(self, vec: Tangent[Cartesian4]) -> Tangent[Cartesian4]:
        """Same as :meth:`__call__`, computed from :meth:`potential` with autodiff

        With A_mu the covariant potential and F_mu_nu = d_mu A_nu - d_nu A_mu,

            F_mu_nu p^nu = d_mu (A_nu p^nu) - p^nu d_nu A_mu

        where the first term is a vector-Jacobian product of A with p and the
        second a Jacobian-vector product of A along p. The index is then raised
        with the Minkowski metric, as in :meth:`__call__`.
        """
        # signature (-, -, -, +) in the (x, y, z, ct) component order
        eta = jnp.array([-1.0, -1.0, -1.0, 1.0])

        def A_lower(x: jax.Array) -> jax.Array:
            return eta * self.potential(Cartesian4(coords=x)).t.coords

        x, p = vec.p.coords, vec.t.coords
        _, pullback = jax.vjp(A_lower, x)
        (grad_Ap,) = pullback(p)
        convective = jax.jvp(A_lower, (x,), (p,))[1]
        return Tangent(
            p=vec.p,
            t=Cartesian4(coords=u.c_light * eta * (grad_Ap - convective)),
        )

    def __add__(self, other: EMTensorField) -> SumField:
        return SumField([self, other])


class SimpleEMField(EMTensorField):
    """Simple uniform electromagnetic field in all space"""

    E0: Cartesian3
    B0: Cartesian3

    def contains(self, point: Cartesian3) -> SBool:
        return jnp.array(True)

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        return jnp.inf

    def field_strength(
        self, point: Cartesian4
    ) -> tuple[Tangent[Cartesian3], Tangent[Cartesian3]]:
        return (
            Tangent(p=point.to_cartesian3(), t=self.E0),
            Tangent(p=point.to_cartesian3(), t=self.B0),
        )

    def potential(self, point: Cartesian4) -> Tangent[Cartesian4]:
        """Symmetric gauge: A = (B0 x r) / 2, phi = -E0 . r"""
        r = point.coords[..., :3]
        A = 0.5 * jnp.cross(self.B0.coords, r)
        phi = -jnp.sum(self.E0.coords * r, axis=-1)
        return Tangent(
            p=point,
            t=Cartesian4(
                coords=jnp.concatenate([A, (phi / u.c_light)[..., None]], axis=-1)
            ),
        )


class SumField(EMTensorField):
    components: list[EMTensorField]

    def __init__(self, components: list[EMTensorField]):
        self.components = []
        for comp in components:
            if isinstance(comp, SumField):
                self.components.extend(comp.components)
            else:
                self.components.append(comp)

    def contains(self, point: Cartesian3) -> SBool:
        # TODO: any reason to implement this? If so, probably should set up a bounded volume hierarchy
        # return jnp.any(jnp.array([comp.contains(point) for comp in self.components]))
        return jnp.array(True)

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        ds = jnp.array([comp.signed_time_to_boundary(ray) for comp in self.components])
        return ds[jnp.argmin(jnp.abs(ds))]

    def field_strength(
        self, point: Cartesian4
    ) -> tuple[Tangent[Cartesian3], Tangent[Cartesian3]]:
        E_total = jnp.array([0.0, 0.0, 0.0])
        B_total = jnp.array([0.0, 0.0, 0.0])
        for comp in self.components:
            E, B = comp.field_strength(point)
            E_total = E_total.at[:].add(E.t.coords)
            B_total = B_total.at[:].add(B.t.coords)
        return (
            Tangent(
                p=point.to_cartesian3(),
                t=Cartesian3(coords=E_total),
            ),
            Tangent(
                p=point.to_cartesian3(),
                t=Cartesian3(coords=B_total),
            ),
        )

    def __call__(self, vec: Tangent[Cartesian4]) -> Tangent[Cartesian4]:
        return reduce(operator.add, (f(vec) for f in self.components))

    def potential(self, point: Cartesian4) -> Tangent[Cartesian4]:
        coords = sum(comp.potential(point).t.coords for comp in self.components)
        return Tangent(p=point, t=Cartesian4(coords=coords))


class StackedField(EMTensorField):
    """Sum of a batch of identically-structured fields

    Every array leaf of ``fields`` carries a leading axis indexing the batch member,
    e.g. as produced by ``eqx.filter_vmap`` over a function constructing a field.
    Unlike SumField, the trace (and compile) cost does not grow with the batch size,
    which makes it suitable for tiling many copies of a repeated lattice cell.
    """

    fields: EMTensorField = eqx.field(converter=broadcast_scalar_leaves)
    """A batched field, with a leading axis on all array leaves

    Python scalar leaves are broadcast to the batch size on construction.
    """

    @classmethod
    def stack(cls, fields: Sequence[EMTensorField]) -> StackedField:
        """Stack a list of identically-structured fields along a new leading axis"""
        return cls(fields=jax.tree.map(lambda *xs: jnp.stack(xs), *fields))

    def __len__(self) -> int:
        leaves = jax.tree.leaves(eqx.filter(self.fields, eqx.is_array))
        return leaves[0].shape[0]

    def unstack(self) -> list[EMTensorField]:
        """Split into a list of the individual (unbatched) fields"""
        arrays, static = eqx.partition(self.fields, eqx.is_array)
        return [
            eqx.combine(jax.tree.map(operator.itemgetter(i), arrays), static)
            for i in range(len(self))
        ]

    def contains(self, point: Cartesian3) -> SBool:
        return jnp.any(eqx.filter_vmap(lambda f: f.contains(point))(self.fields))

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        ds = eqx.filter_vmap(lambda f: jnp.asarray(f.signed_time_to_boundary(ray)))(
            self.fields
        )
        return ds[jnp.argmin(jnp.abs(ds))]

    def field_strength(
        self, point: Cartesian4
    ) -> tuple[Tangent[Cartesian3], Tangent[Cartesian3]]:
        E, B = eqx.filter_vmap(lambda f: f.field_strength(point))(self.fields)
        return (
            Tangent(
                p=point.to_cartesian3(),
                t=Cartesian3(coords=jnp.sum(E.t.coords, axis=0)),
            ),
            Tangent(
                p=point.to_cartesian3(),
                t=Cartesian3(coords=jnp.sum(B.t.coords, axis=0)),
            ),
        )

    def __call__(self, vec: Tangent[Cartesian4]) -> Tangent[Cartesian4]:
        out = eqx.filter_vmap(lambda f: f(vec))(self.fields)
        return Tangent(p=vec.p, t=Cartesian4(coords=jnp.sum(out.t.coords, axis=0)))

    def potential(self, point: Cartesian4) -> Tangent[Cartesian4]:
        A = eqx.filter_vmap(lambda f: f.potential(point))(self.fields)
        return Tangent(p=point, t=Cartesian4(coords=jnp.sum(A.t.coords, axis=0)))


def z_window(stack: StackedField, zc: jax.Array, z: SFloat, k: int) -> StackedField:
    """The k members of a z-sorted stack nearest to z, as a smaller StackedField

    ``zc`` holds one ascending z per member (e.g. its center). The k nearest are a
    contiguous run found by binary search, so this costs O(log N + k) rather than
    O(N). k is clipped to the stack size. The choice of run is piecewise constant
    in z, so no gradient flows through ``zc``.
    """
    n = zc.shape[0]
    k = min(k, n)
    i0 = jnp.clip(jnp.searchsorted(zc, z) - k // 2, 0, n - k)
    arrays, static = eqx.partition(stack.fields, eqx.is_array)
    arrays = jax.tree.map(lambda a: jax.lax.dynamic_slice_in_dim(a, i0, k), arrays)
    return StackedField(fields=eqx.combine(arrays, static))


def z_ring(
    stack: StackedField, zc: jax.Array, z: SFloat, k_inner: int, k_outer: int
) -> StackedField:
    """The members of ``z_window(..., k_outer)`` not in ``z_window(..., k_inner)``

    k_outer - k_inner members (both clipped to the stack size), gathered by index:
    the inner window always lies inside the outer one, so the ring is the outer
    window with the inner run skipped. Lets tiers of a stack be evaluated
    disjointly, each member once.
    """
    n = zc.shape[0]
    k_inner, k_outer = min(k_inner, n), min(k_outer, n)
    c = jnp.searchsorted(zc, z)
    i0_out = jnp.clip(c - k_outer // 2, 0, n - k_outer)
    i0_in = jnp.clip(c - k_inner // 2, 0, n - k_inner)
    j = jnp.arange(k_outer - k_inner)
    idx = i0_out + j + jnp.where(j >= i0_in - i0_out, k_inner, 0)
    arrays, static = eqx.partition(stack.fields, eqx.is_array)
    arrays = jax.tree.map(lambda a: a[idx], arrays)
    return StackedField(fields=eqx.combine(arrays, static))


def sorted_stack(
    fields: Sequence[EMTensorField], zc: Sequence[float]
) -> tuple[StackedField, jax.Array]:
    """Stack fields in ascending order of zc, for :func:`z_window`"""
    order = sorted(range(len(fields)), key=lambda i: zc[i])
    return (
        StackedField.stack([fields[i] for i in order]),
        jnp.array([zc[i] for i in order]),
    )


class WindowedField(EMTensorField):
    """A z-sorted StackedField evaluated only for the k members nearest in z

    For members with finite, non-overlapping extent along z (e.g. RF cavities)
    k = 2 is exact: the window holds the member at or just below the point and
    the next one above it, so it contains every member that can contain the
    point and the nearest boundary on either side. Then the field, ``contains``
    and ``signed_time_to_boundary`` all match the full stack, at O(log N) cost
    instead of O(N) (under vmap, a ``lax.cond`` on ``contains`` evaluates every
    member). Members overlapping in z need a larger k.
    """

    stack: StackedField
    zc: jax.Array
    """Ascending z of each member (e.g. its center) [mm]"""
    k: int = eqx.field(static=True, default=2)

    @classmethod
    def from_fields(
        cls, fields: Sequence[EMTensorField], zc: Sequence[float], k: int = 2
    ) -> WindowedField:
        stack, zs = sorted_stack(fields, zc)
        return cls(stack=stack, zc=zs, k=k)

    def window(self, z: SFloat) -> StackedField:
        return z_window(self.stack, self.zc, z, self.k)

    def contains(self, point: Cartesian3) -> SBool:
        return self.window(point.coords[2]).contains(point)

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        return self.window(ray.p.coords[2]).signed_time_to_boundary(ray)

    def field_strength(
        self, point: Cartesian4
    ) -> tuple[Tangent[Cartesian3], Tangent[Cartesian3]]:
        return self.window(point.coords[2]).field_strength(point)

    def __call__(self, vec: Tangent[Cartesian4]) -> Tangent[Cartesian4]:
        return self.window(vec.p.coords[2])(vec)

    def potential(self, point: Cartesian4) -> Tangent[Cartesian4]:
        return self.window(point.coords[2]).potential(point)


class TransformEMField(EMTensorField):
    """A container to transform EM tensor fields

    TODO: this overrides EMTensorField.__call__, better would be to
    break EMTensorField into two parts, one for contracting, and
    another for implementing E and B fields.
    """

    transform: Transform
    field: EMTensorField
    """The field in local coordinates (i.e. before transformation)"""

    def contains(self, point: Cartesian3) -> SBool:
        return self.field.contains(self.transform.to_local(point))

    def signed_time_to_boundary(self, ray: Tangent[Cartesian3]) -> SFloat:
        return self.field.signed_time_to_boundary(self.transform.tangent_to_local(ray))

    def field_strength(
        self, point: Cartesian4
    ) -> tuple[Tangent[Cartesian3], Tangent[Cartesian3]]:
        """E and B of the transformed field at a global point

        Evaluates the local field at the local image of ``point`` (including the
        time shift), then rotates E and B back to global coordinates. This is
        valid for rotations and translations in space and time, which is all
        that :class:`Transform` constructs today; under a Lorentz boost E and B
        would mix and this would need to go through the full field tensor
        (as :meth:`__call__` effectively does). Rotations must be proper
        (determinant +1), since B is a pseudovector.

        :meth:`__call__` is cheaper when the field is only needed contracted
        with a four-momentum.
        """
        E, B = self.field.field_strength(self.transform.to_local(point))
        return self.transform.tangent_to_global(E), self.transform.tangent_to_global(B)

    def __call__(self, vec: Tangent[Cartesian4]) -> Tangent[Cartesian4]:
        in_local = self.transform.tangent_to_local(vec)
        out_local = self.field(in_local)
        return self.transform.tangent_to_global(out_local)

    def potential(self, point: Cartesian4) -> Tangent[Cartesian4]:
        """A^mu transforms as a four-vector: rotate the local potential back

        Valid for the rotations and translations :class:`Transform` constructs.
        """
        A_local = self.field.potential(self.transform.to_local(point))
        return self.transform.tangent_to_global(A_local)
