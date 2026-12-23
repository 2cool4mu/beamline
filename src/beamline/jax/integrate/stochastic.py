"""Stochastic muon propagation via operator splitting

This is a worked example of propagating a muon through electromagnetic fields
*and* material, where the material adds stochastic effects.
As with ``diffrax_solve`` in ``propagate.py``,
you will probably want to write your own driver per use case; this one
demonstrates the intended structure.

Why not a diffrax SDE term?  Landau straggling is one-sided and heavy-tailed and
the Moliere scattering tail is Rutherford-like; neither is a subdivision-
consistent diffusion, so they do not fit diffrax's ``ControlTerm`` / Brownian-
path machinery. Putting ``jax.random`` inside the ODE right-hand side is also
wrong under adaptive Runge-Kutta, which evaluates the RHS at every stage and on
*rejected* steps. Instead we use **operator splitting**: the deterministic
Lorentz-force ODE is integrated with diffrax (keeping the RHS pure), and the
stochastic kick is applied as a discrete update between steps.

Stepping is done manually with ``solver.step`` (see
https://docs.kidger.site/diffrax/usage/manual-stepping/) so that we keep PID
adaptive step control where there is no material, while segmenting the traversal
by the material's characteristic length where there is. The
``BoundaryAwareStepSizeController`` is keyed on a signed distance combined over
the EM field and the material volume, so steps also stop cleanly at material
boundaries.

The driver is a nested loop: an outer ``lax.scan`` over the requested save
intervals (each lands exactly on the next grid point, so saving needs no
interpolation), and an inner ``eqx.internal.while_loop`` of at most
``max_substeps`` solver steps that integrates the interval and applies kicks.
The while loop terminates naturally when the interval endpoint is reached, so
surplus iterations are never run.

PRNG convention: the ``key`` is an explicit argument and is ``jr.split`` once per
step inside the loop. Ensemble runs ``vmap`` over a batch of keys.

Differentiability: the substep loop (``eqx.internal.while_loop``) and the RK
stage loop inside ``solver.step`` (``scan_kind`` on ``Dopri5``) must be set up
for the same AD direction; ``forward_mode`` wires both. Reverse mode (the
default, suited to scalar losses) checkpoints for O(log n) memory; forward mode
uses ``lax`` loops, which cannot be reverse-differentiated. The reparameterized
samplers make the kicks differentiable in their distribution parameters. A step
ended by a field or material boundary ends at the crossing time, where the RHS
is discontinuous, so step times are differentiated; only the PID's proposed
step length is detached (a discretization choice).

TODO: a lot of the body of stochastic_solve is diffrax boilerplate, try to factorize
"""

import functools
from collections.abc import Callable
from functools import partial
from typing import Any, Protocol, Self, cast

import equinox as eqx
import equinox.internal as eqxi
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
from diffrax import Dopri5, ODETerm, PIDController
from jax import Array, lax

from beamline.jax.absorber.material import InteractionParams
from beamline.jax.absorber.volume import MaterialVolume
from beamline.jax.coordinates import Cartesian3, Cartesian4, Tangent, Transform
from beamline.jax.emfield import EMTensorField
from beamline.jax.geometry import Volume
from beamline.jax.integrate.propagate import frozen_status_interaction, update_status
from beamline.jax.integrate.stepsize import BoundaryAwareStepSizeController
from beamline.jax.kinematics import ParticleState
from beamline.jax.types import SFloat
from beamline.jax.util import profiling


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _probe_tangent(x: Array, tag: str) -> Array:
    """Pass-through identity; during ``jax.jvp`` prints the tangent of ``x``.

    Used only in debug mode to verify whether a quantity carries a gradient
    from upstream parameters.  The tangent printout is a side-effect of the
    JVP rule; the primal is unchanged so this is safe to insert anywhere.
    """
    return x


@_probe_tangent.defjvp
def _probe_tangent_jvp(tag: str, primals, tangents):
    (x,) = primals
    (tx,) = tangents
    jax.debug.print(f"  tangent[{tag}] = {{t}}", t=tx)
    return x, tx


def apply_energy_loss[T: ParticleState](state: T, dE: SFloat) -> T:
    """Reduce a particle's energy by ``dE`` [MeV], conserving direction

    The total energy is lowered by ``dE`` (floored at the rest mass), the
    momentum magnitude is recomputed from the on-shell relation, and the spatial
    momentum is rescaled to that magnitude (its direction unchanged). The
    position is untouched. This is a state update (cf. ``build_tangent``, which
    builds derivatives).

    ``dE`` is clamped at zero: collisions cannot add energy. A negative sample
    only comes from an energy-loss model used outside its validity (e.g. the
    Bethe formula at beta -> 0, where its logarithm turns negative and
    xi ~ 1/beta^2 diverges), and would otherwise accelerate a stopped particle.
    """
    coords = state.kin.t.coords
    p3 = coords[..., :3]
    energy = coords[..., 3]
    mass = state.mass
    pmag = jnp.sqrt(jnp.sum(p3**2, axis=-1))
    energy_new = jnp.maximum(energy - jnp.maximum(dE, 0.0), mass)
    # floor keeps the sqrt (and its derivative) finite under jax_debug_nans
    pmag_new = jnp.sqrt(jnp.maximum(energy_new**2 - mass**2, 0.0) + 1e-12)
    safe_pmag = jnp.where(pmag > 0.0, pmag, 1.0)
    scale = jnp.where(pmag > 0.0, pmag_new / safe_pmag, 0.0)
    new_coords = jnp.concatenate(
        [p3 * scale[..., None], energy_new[..., None]], axis=-1
    )
    return eqx.tree_at(lambda s: s.kin.t, state, Cartesian4(coords=new_coords))


def _perp_basis(n: Cartesian3) -> tuple[Cartesian3, Cartesian3]:
    """Orthonormal (u, v) spanning the plane perpendicular to unit vector n"""
    near_z = jnp.abs(n.z) >= 0.9
    ref = Cartesian3.make(
        x=jnp.where(near_z, 1.0, 0.0), y=0.0, z=jnp.where(near_z, 0.0, 1.0)
    )
    u = ref.cross(n)
    u = u * (1.0 / abs(u))
    return u, n.cross(u)


def apply_scattering[T: ParticleState](
    state: T, theta_x: SFloat, theta_y: SFloat, y_x: SFloat, y_y: SFloat
) -> T:
    """Deflect the momentum by projected angles and offset the position.

    Rotates about the particle's current direction (correct at any incidence),
    conserving |p| and energy. The in-material lateral offset is applied in the
    same (u, v) basis as the angles, so the per-plane angle/offset correlation
    (rho = sqrt(3)/2) is preserved.
    """
    p3 = Cartesian3(coords=state.kin.t.coords[..., :3])
    pmag = abs(p3)
    n = p3 * (1.0 / jnp.where(pmag > 0.0, pmag, 1.0))
    u, v = _perp_basis(n)
    theta2 = theta_x**2 + theta_y**2
    theta = jnp.where(theta2 > 0.0, jnp.sqrt(jnp.where(theta2 > 0.0, theta2, 1.0)), 0.0)
    axis_raw = v * theta_x - u * theta_y
    axis = Cartesian3(coords=jnp.where(theta > 0.0, axis_raw.coords, u.coords))
    rotation = Transform.make_axis_angle(axis, theta, Cartesian4.make())
    rotated = eqx.tree_at(lambda s: s.kin.t, state, rotation.to_global(state.kin.t))
    offset = u * y_x + v * y_y
    new_pos = Cartesian4.make(
        x=rotated.kin.p.x + offset.x,
        y=rotated.kin.p.y + offset.y,
        z=rotated.kin.p.z + offset.z,
        ct=rotated.kin.p.ct,
    )
    return eqx.tree_at(lambda s: s.kin.p, rotated, new_pos)


class Kick(Protocol):
    """A single stochastic process applied to a state: (state, params, key) -> state.

    Composes sampling and application; any weight it produces is accumulated
    into ``state.log_weight`` and carried in the returned state.
    """

    def __call__[T: ParticleState](
        self, state: T, params: InteractionParams, key: Array
    ) -> T: ...


def energy_loss_kick(
    sampler: Callable[[InteractionParams, Array], tuple[SFloat, SFloat]],
) -> Kick:
    """Adapt an energy-loss sampler ``(params, key) -> (dE, log_w)`` into a Kick."""

    def kick[T: ParticleState](state: T, params: InteractionParams, key: Array) -> T:
        dE, logw = sampler(params, key)
        state = apply_energy_loss(state, dE)
        return eqx.tree_at(lambda s: s.log_weight, state, state.log_weight + logw)

    return kick


def scattering_kick(
    sampler: Callable[
        [InteractionParams, Array], tuple[SFloat, SFloat, SFloat, SFloat]
    ],
) -> Kick:
    """Adapt a scattering sampler ``(params, key) -> (tx, ty, yx, yy)`` into a Kick."""

    def kick[T: ParticleState](state: T, params: InteractionParams, key: Array) -> T:
        tx, ty, yx, yy = sampler(params, key)
        return apply_scattering(state, tx, ty, yx, yy)

    return kick


class StochasticKick(eqx.Module):
    """Bundles a material's stochastic processes into one state update.

    Straggling and (optional) scattering are injected as ``Kick`` callables at
    construction, so algorithms can be swapped without a class per combination.
    Each Kick owns its own sample-and-apply; log_weight rides in the state.
    """

    straggling: Kick
    scattering: Kick | None = None

    def __call__[T: ParticleState](
        self, state: T, params: InteractionParams, key: Array
    ) -> T:
        k_strag, k_scat = jr.split(key)
        state = self.straggling(state, params, k_strag)
        if self.scattering is not None:
            state = self.scattering(state, params, k_scat)
        return state


def _combined_sdf(
    field: EMTensorField, material: MaterialVolume, state: ParticleState
) -> SFloat:
    """Signed time to the nearest EM-field *or* material boundary

    Not detached: a step ended on a boundary ends at the crossing time, which
    depends on both the ray and the scene.
    """
    with jax.named_scope(profiling.BOUNDARY):
        ray = state.ray()
        return jax.lax.min(
            field.signed_time_to_boundary(ray),
            material.signed_time_to_boundary(ray),
        )


class StepRecord(eqx.Module):
    """Per-step diagnostics of ``stochastic_solve`` (see ``record_steps``)

    Each field has shape ``(record_steps,)`` (plus any vmapped batch axes). Entry
    ``i`` describes the ``i``-th accepted step of a live particle, in order;
    entries at or beyond ``count`` are unused and zero. If ``count`` exceeds
    ``record_steps`` the record overflowed and only the first steps were kept.
    All values are detached from autodiff.
    """

    t_start: Array
    """Independent variable at the start of the step (e.g. z for MuonStateDz)"""
    t_end: Array
    """Independent variable at the end of the step"""
    thickness: Array
    """Path length in material over the step [mm]; 0 outside material"""
    kappa: Array
    """Vavilov kappa = xi / Wmax of the step (0 outside material)"""
    xi: Array
    """Landau xi of the step [MeV] (0 outside material)"""
    mean_energy_loss: Array
    """Bethe mean energy loss over the step [MeV] (0 outside material)"""
    kicked: Array
    """Whether the stochastic kick was applied on this step"""
    count: Array
    """Total accepted steps of a live particle, including any not stored"""

    @classmethod
    def empty(cls, size: int) -> Self:
        zeros = jnp.zeros(size)
        return cls(
            t_start=zeros,
            t_end=zeros,
            thickness=zeros,
            kappa=zeros,
            xi=zeros,
            mean_energy_loss=zeros,
            kicked=jnp.zeros(size, dtype=bool),
            count=jnp.array(0),
        )

    def append(self, record: Array, **values: Array) -> Self:
        """Store ``values`` at slot ``count`` if ``record``; drop past capacity"""
        idx = jnp.where(record, self.count, self.t_start.shape[-1])
        updated = {
            name: getattr(self, name).at[idx].set(lax.stop_gradient(v), mode="drop")
            for name, v in values.items()
        }
        return eqx.tree_at(
            lambda r: [getattr(r, n) for n in updated] + [r.count],
            self,
            [*updated.values(), self.count + jnp.where(record, 1, 0)],
        )


def stochastic_solve[T: ParticleState](
    field: EMTensorField,
    material: MaterialVolume,
    start: T,
    cts: Array,
    key: Array,
    *,
    kick: StochasticKick | None = None,
    aperture: Volume | None = None,
    forward_mode: bool = False,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    max_substeps: int = 512,
    throw: bool = True,
    debug: bool = False,
    record_steps: int = 0,
) -> tuple[T, dict[str, Any]]:
    """Propagate a muon through ``field`` and ``material`` with stochastic kicks

    Args:
        field: The electromagnetic field to propagate through.
        material: The material volume that adds stochastic energy loss.
        start: The initial particle state (at ``cts[0]``).
        cts: Ascending grid of independent-variable values to save at; ``cts[0]``
            is the start and ``cts[-1]`` the end of integration. Consecutive
            points define the integration sub-intervals.
        key: A JAX PRNG key (``vmap`` a batch of keys for an ensemble).
        kick: Optional StochasticKick applied each accepted in-material substep.
            Bundles the straggling and optional scattering samplers; the
            container owns the state update and log_weight accumulation. Gating
            to real in-material accepted steps happens in the solver. ``None``
            (default) is deterministic propagation only.
        aperture: If given, the particle is marked ``HIT_APERTURE`` after the
            first accepted step that ends outside this volume. Independently of
            this, a particle is marked ``STOPPED_IN_MATERIAL`` once
            ``material.is_stopped`` (checked right after each kick, before the
            next RHS evaluation), or ``REVERSED`` if its kinematics become
            invalid (see ``update_status``). Lost particles are frozen in place.
        forward_mode: If True, configure the solver for forward-mode autodiff
            (``jax.jvp`` / ``jax.jacfwd``); otherwise (default) reverse-mode
            (``jax.grad`` / ``jax.jacrev``). See the module docstring.
        rtol, atol: Tolerances for the inner PID controller.
        max_substeps: Maximum number of solver steps per sub-interval (safety
            bound on the inner while loop). Must be large enough for the
            controller (plus material segmenting) to cross each interval.
        throw: If True (default), raise a runtime error if any sub-interval
            exhausts ``max_substeps`` before reaching its endpoint (the saved
            states from then on would be stale). If False, only report it via
            ``stats["num_unfinished_intervals"]``.
        debug: If True, emit per-substep diagnostics via ``jax.debug.print``
            (JIT-compatible). Useful for verifying that kicks are applied and
            tracing where geometry gradients enter the computation.
        record_steps: If positive, record up to this many accepted steps of the
            live particle (step bounds, material thickness, Vavilov kappa, ...)
            and return them as ``stats["steps"]``, a ``StepRecord``. Useful for
            checking step sizes in material and the straggling regime. Static:
            changing it recompiles. 0 (default) records nothing.

    Returns:
        The saved states (batched along ``cts``) and a dict of solver stats.
    """
    # status is bookkeeping, not integrated: the solver sees y.without_status()
    # and the status rides in args (see frozen_status_interaction)
    term = ODETerm(frozen_status_interaction)
    # Both loops (inner substep while_loop and inner RK stage loop) need to be
    # configured for the same AD direction; forward_mode wires them together.
    kind = "lax" if forward_mode else "checkpointed"
    solver = Dopri5(scan_kind="lax" if forward_mode else None)
    error_order = solver.error_order(term)
    initial_step, max_step = 1.0 * u.mm, 1.0 * u.m

    controller = BoundaryAwareStepSizeController(
        PIDController(rtol=rtol, atol=atol, factormax=2.0),
        sdf=partial(_combined_sdf, field, material),
        max_step=max_step,
    )

    t0, t1 = cts[0], cts[-1]

    def ode_args(state: ParticleState):
        return (field, (state.status, state.lost_at))

    start_ode = start.without_status()
    tnext0, controller_state = controller.init(
        term, t0, t1, start_ode, initial_step, ode_args(start), solver.func, error_order
    )
    # tnext0 may be a boundary crossing time: keep it attached
    tnext0 = jnp.minimum(tnext0, t1)
    controller_state = lax.stop_gradient(controller_state)
    solver_state = solver.init(term, t0, tnext0, start_ode, ode_args(start))

    def in_material(state: ParticleState) -> Array:
        return material.contains(state.kin.p.to_cartesian3())

    def material_path(y: ParticleState, y_cand: ParticleState):
        """Signed boundary times at both step ends and the path length in material"""
        ray0 = y.ray()
        ray1 = y_cand.ray()
        sdf0 = material.signed_time_to_boundary(ray0)
        sdf1 = material.signed_time_to_boundary(ray1)
        # entirely in material: use displacement
        # when crossing a boundary: use signed_time_to_boundary
        # TODO: in both cases, assumes path length is displacement in a straight line
        # though in the boundary crossing case abs(sdf0) + abs(sdf1) >= abs(pos1 - pos0)
        # (guarded norm: a frozen particle has zero displacement, where the
        # gradient of sqrt is NaN)
        d2 = jnp.sum((ray1.p - ray0.p).coords ** 2, axis=-1)
        displacement = jnp.where(d2 > 0.0, jnp.sqrt(jnp.where(d2 > 0.0, d2, 1.0)), 0.0)
        # signed_time_to_boundary is measured in the ray parameter (the
        # integration variable, e.g. z for MuonStateDz), along the tangent
        # ray.t; |ray.t| converts it to a spatial path length, so a boundary-
        # crossing step is measured like an in-material one (displacement).
        tnorm2 = jnp.sum(ray0.t.coords**2, axis=-1)
        tnorm = jnp.sqrt(jnp.where(tnorm2 > 0.0, tnorm2, 1.0))
        # sdf0 is inf when the ray never meets the surface; make it finite
        # before scaling so the unselected branches stay NaN-free under grad.
        sdf0_finite = jnp.where(jnp.isfinite(sdf0), sdf0, 0.0)
        path0 = sdf0_finite * tnorm
        thickness = jnp.where(
            (sdf0 < 0.0) & (sdf1 < 0.0),
            displacement,
            jnp.where(
                # pick whichever is inside
                sdf0 < 0.0,
                jnp.minimum(-path0, displacement),
                jnp.where(
                    sdf1 < 0.0,
                    jnp.maximum(displacement - path0, 0.0),
                    0.0,  # not in material
                ),
            ),
        )
        return sdf0, sdf1, thickness

    def substep(carry, bound):
        """One manual solver step within a sub-interval ending at ``bound``"""
        (
            tprev,
            tnext,
            y,
            solver_state,
            controller_state,
            made_jump,
            key,
            num_steps,
            num_accepted,
            record,
        ) = carry
        y = cast(ParticleState, y)

        # Clamp the step to the interval end and (inside material) the
        # characteristic segment length.
        tnext_eff = jnp.minimum(tnext, bound)
        char_len = material.characteristic_length(y.regularized())
        tnext_eff = jnp.where(
            in_material(y), jnp.minimum(tnext_eff, tprev + char_len), tnext_eff
        )
        # lost particles are frozen (zero derivative): skip to the interval end
        tnext_eff = jnp.where(y.is_alive(), tnext_eff, bound)

        y_ode, args = y.without_status(), ode_args(y)
        with jax.named_scope(profiling.SOLVER_STEP):
            y_cand_ode, y_error, _dense, solver_state_cand, _ = solver.step(
                term, tprev, tnext_eff, y_ode, args, solver_state, made_jump
            )
        y_cand = cast(ParticleState, y_cand_ode).with_status(y.status, y.lost_at)
        y_error = jax.tree.map(lambda x: jnp.where(jnp.isnan(x), jnp.inf, x), y_error)

        with jax.named_scope(profiling.STEP_CONTROL):
            keep_step, tprev_next, tnext_next, ctrl_jump, controller_state, _ = (
                controller.adapt_step_size(
                    tprev,
                    tnext_eff,
                    y_ode,
                    y_cand_ode,
                    args,
                    y_error,
                    error_order,
                    controller_state,
                )
            )
        # Step times may be boundary crossing times: keep them attached (the
        # controller has already detached the PID's proposed step length).
        tprev_next = jnp.minimum(tprev_next, bound)
        controller_state = lax.stop_gradient(controller_state)

        def keep(a, b):
            return jnp.where(keep_step, a, b)

        y_kept = jax.tree.map(keep, y_cand, y)
        solver_state = jax.tree.map(keep, solver_state_cand, solver_state)

        # Stochastic kick over the segment just traversed (accepted, in material).
        with jax.named_scope(profiling.MATERIAL_PATH):
            sdf0, sdf1, thickness = material_path(y, y_cand)
        kick_applied = keep_step & (thickness > 0.0) & y.is_alive()
        in_mat_thickness = thickness
        thickness = jnp.where(thickness == 0.0, 1.0, thickness)
        # Evaluate the interaction parameters at whichever end of the step is
        # inside the material (outside it, composite volumes return a member's
        # params, so the masked kick stays finite). Lost particles are evaluated
        # on a placeholder
        # (and masked out below) so that e.g. Highland's 1/(beta p) stays
        # finite at p ~ 0.
        y_inside = jax.tree.map(lambda a, b: jnp.where(sdf1 < 0.0, a, b), y_kept, y)
        y_reg = y_kept.regularized()
        with jax.named_scope(profiling.INTERACTION_PARAMS):
            y_inside_reg = y_inside.regularized()
            params = material.interaction_params(y_inside_reg, thickness)
            # Evaluate them at the energy in the middle of the segment, where
            # the error of the mean energy loss is second order in the thickness.
            # In a segment longer than the range, that is half the kinetic energy:
            # at rest the parameters are not valid, and the particle would not stop.
            kinetic_energy = y_inside_reg.kin.t.ct - y_inside_reg.mass
            y_middle = apply_energy_loss(
                y_inside_reg, 0.5 * jnp.minimum(params.mean_energy_loss, kinetic_energy)
            )
            params = material.interaction_params(y_middle, thickness)

        y_new = y_kept
        if kick is not None:
            with jax.named_scope(profiling.KICK):
                key, subkey = jr.split(key)
                y_new = kick(y_reg, params, subkey)

        # Gate the whole kick on a real, accepted, in-material step (kick_applied
        # already includes keep_step, so rejected steps revert here too). This
        # also reverts log_weight accumulation outside material.
        y_new = jax.tree.map(lambda a, b: jnp.where(kick_applied, a, b), y_new, y_kept)

        if record is not None:
            in_mat = in_mat_thickness > 0.0
            with jax.named_scope(profiling.STEP_RECORD):
                record = record.append(
                    keep_step & y.is_alive(),
                    t_start=tprev,
                    t_end=tnext_eff,
                    thickness=in_mat_thickness,
                    kappa=jnp.where(in_mat, params.kappa, 0.0),
                    xi=jnp.where(in_mat, params.xi, 0.0),
                    mean_energy_loss=jnp.where(in_mat, params.mean_energy_loss, 0.0),
                    kicked=kick_applied,
                )

        # A kick perturbs y, so the solver's cached (FSAL) derivative is stale:
        # signal a jump so it is recomputed next step.
        made_jump = jnp.where(keep_step, ctrl_jump | kick_applied, made_jump)

        # On rejection the controller returns tprev_next == tprev and a shrunk
        # tnext_next; we must take it, or the same step is retried forever.
        tprev_out = tprev_next
        tnext_out = tnext_next

        # Post-step processing, right after the kick so that a particle which
        # ranged out is frozen before the RHS is evaluated on it again (on
        # rejection y_new is y, which was already checked)
        was_alive = y_new.is_alive()
        with jax.named_scope(profiling.STATUS):
            # Judge stopping where the kick was applied: the post-kick momentum
            # at the inside end of the step, where its params were evaluated.
            kicked_at = eqx.tree_at(lambda s: s.kin.p, y_new, y_inside.kin.p)
            kicked_at = jax.tree.map(
                lambda a, b: jnp.where(kick_applied, a, b), kicked_at, y_new
            )
            y_new = update_status(
                y_new,
                tprev_out,
                aperture=aperture,
                material=material,
                kicked_at=kicked_at,
            )
        # the cached (FSAL) derivative is stale once the particle is frozen
        made_jump = made_jump | (was_alive & ~y_new.is_alive())

        if debug:
            # _probe_tangent prints the JVP tangent in forward-mode AD, to verify
            # whether thickness carries a gradient from upstream geometry params.
            thick_p = _probe_tangent(thickness, "thick")
            sdf_val = _combined_sdf(field, material, y_new)
            jax.debug.print(
                "substep: [{tprev}, {tnext_eff}] -> [{tprev_out}, {tnext_out}]"
                "  keep={keep} sdf0={sdf0} sdf1={sdf1} kicked={kicked}"
                "  thick={thick} sdf={sdf}",
                tprev=tprev,
                tnext_eff=tnext_eff,
                tprev_out=tprev_out,
                tnext_out=tnext_out,
                keep=keep_step,
                sdf0=sdf0,
                sdf1=sdf1,
                kicked=kick_applied,
                thick=thick_p,
                sdf=sdf_val,
            )

        return (
            tprev_out,
            tnext_out,
            y_new,
            solver_state,
            controller_state,
            made_jump,
            key,
            num_steps + 1,
            num_accepted + jnp.where(keep_step, 1, 0),
            record,
        )

    def integrate_interval(carry, bound):
        """Integrate one sub-interval up to ``bound`` and emit the state there"""
        if debug:
            jax.debug.print(
                "interval: tprev={tprev} -> bound={bound}", tprev=carry[0], bound=bound
            )
        carry = eqxi.while_loop(
            lambda c: c[0] < bound,
            lambda c: substep(c, bound),
            carry,
            max_steps=max_substeps,
            kind=kind,
        )
        y = carry[2]
        finished = carry[0] >= bound
        return carry, (
            y.kin.p.coords,
            y.kin.t.coords,
            y.log_weight,
            y.status,
            y.lost_at,
            finished,
            carry[7],
        )

    init_carry = (
        t0,
        tnext0,
        start,
        solver_state,
        controller_state,
        jnp.array(False),
        key,
        jnp.array(0),
        jnp.array(0),
        StepRecord.empty(record_steps) if record_steps > 0 else None,
    )
    (
        final_carry,
        (saved_p, saved_t, saved_w, saved_status, saved_lost, finished, steps_so_far),
    ) = lax.scan(integrate_interval, init_carry, cts[1:])

    # Prepend the start state (at cts[0]) to the per-interval endpoints.
    save_p = jnp.concatenate([start.kin.p.coords[None], saved_p], axis=0)
    save_t = jnp.concatenate([start.kin.t.coords[None], saved_t], axis=0)
    save_w = jnp.concatenate([jnp.asarray(start.log_weight)[None], saved_w], axis=0)
    save_status = jnp.concatenate([jnp.asarray(start.status)[None], saved_status])
    save_lost = jnp.concatenate([jnp.asarray(start.lost_at)[None], saved_lost])
    if throw:
        save_p = eqx.error_if(
            save_p,
            ~jnp.all(finished),
            "stochastic_solve: a sub-interval exhausted max_substeps before "
            "reaching its endpoint; increase max_substeps",
        )
    ys = type(start)(
        kin=Tangent(p=Cartesian4(coords=save_p), t=Cartesian4(coords=save_t)),
        q=start.q,
        log_weight=save_w,
        status=save_status,
        lost_at=save_lost,
    )
    stats = {
        "num_steps": final_carry[7],
        # Inner-loop iterations in each sub-interval (len(cts) - 1): every solver
        # step, accepted or rejected, including those of lost (frozen) particles.
        # This is a cost measure, not physics: under vmap the inner while loop
        # runs until the slowest particle of the batch is done, so a batch's cost
        # tracks the per-interval maximum of this over particles.
        "num_steps_per_interval": jnp.diff(steps_so_far, prepend=0),
        "num_accepted_steps": final_carry[8],
        "num_rejected_steps": final_carry[7] - final_carry[8],
        "num_unfinished_intervals": jnp.sum(~finished),
    }
    if record_steps > 0:
        stats["steps"] = final_carry[9]
    return ys, stats
