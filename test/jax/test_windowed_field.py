"""WindowedField, TieredSolenoids and the ThickSolenoid rho-expansion model"""

import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from beamline.jax.coordinates import Cartesian3, Cartesian4, Tangent, Transform
from beamline.jax.emfield import StackedField, TransformEMField, WindowedField
from beamline.jax.magnet.solenoid import ThickSolenoid, TieredSolenoids, with_model
from beamline.jax.rfcavity.pillbox import PillboxCavity

# Benchmark 4 coil: 22 T on axis, bore 250 mm, beam within 81.6 mm
COIL = ThickSolenoid(
    Rin=250.0 * u.mm, Rout=419.3 * u.mm, jphi=500.0 * u.A / u.mm**2, L=140.0 * u.mm
)
APERTURE = 81.6 * u.mm
PITCH = 400.0 * u.mm


def _points(key, n: int, z_lo: float, z_hi: float, radius: float) -> Cartesian4:
    k1, k2, k3, k4 = jr.split(key, 4)
    r = radius * jnp.sqrt(jr.uniform(k1, (n,)))
    phi = 2 * jnp.pi * jr.uniform(k2, (n,))
    z = z_lo + (z_hi - z_lo) * jr.uniform(k3, (n,))
    ct = 1000.0 * u.mm * jr.uniform(k4, (n,))
    return Cartesian4(
        coords=jnp.stack([r * jnp.cos(phi), r * jnp.sin(phi), z, ct], axis=-1)
    )


def _B(field, points: Cartesian4) -> jax.Array:
    return jax.jit(jax.vmap(lambda p: field.field_strength(p)[1].t.coords))(points)


def _cavity(z0: float) -> TransformEMField:
    return TransformEMField(
        transform=Transform.make_translation(z=z0),
        field=PillboxCavity(
            length=183.6 * u.mm,
            frequency=704.0 * u.MHz,
            E0=30.0 * u.MV / u.m,
            mode="TM",
            m=0,
            n=1,
            p=0,
            phase=0.1 * z0 / u.mm,
        ),
    )


def test_windowed_cavities_match_full_stack():
    """k = 2 matches the full stack for non-overlapping members, boundary
    distances included"""
    zc = [i * 188.6 * u.mm for i in range(20)]
    full = StackedField.stack([_cavity(z) for z in zc])
    # given out of order: from_fields sorts
    windowed = WindowedField.from_fields([_cavity(z) for z in zc[::-1]], zc[::-1], k=2)
    pts = _points(jr.key(0), 400, -200.0 * u.mm, zc[-1] + 200.0 * u.mm, APERTURE)

    def all_outputs(field):
        def one(p):
            E, B = field.field_strength(p)
            p3 = p.to_cartesian3()
            rays = [
                Tangent(p=p3, t=Cartesian3.make(x=0.1, y=0.2, z=s)) for s in (1.0, -1.0)
            ]
            return (
                E.t.coords,
                B.t.coords,
                field.contains(p3),
                jnp.stack([field.signed_time_to_boundary(r) for r in rays]),
            )

        return jax.jit(jax.vmap(one))(pts)

    E0, B0, in0, d0 = all_outputs(full)
    E1, B1, in1, d1 = all_outputs(windowed)
    assert jnp.abs(E0).max() > 0.0
    assert in0.any()
    assert not in0.all()

    # same members, different array shapes: equal up to rounding in XLA's fusion
    def close(a, b):
        return jnp.allclose(a, b, rtol=1e-12, atol=0.0)

    assert close(E0, E1)
    assert close(B0, B1)
    assert jnp.array_equal(in0, in1)
    assert jnp.array_equal(jnp.isinf(d0), jnp.isinf(d1))
    finite = jnp.isfinite(d0)
    assert finite.any()
    assert close(d0[finite], d1[finite])


@pytest.mark.parametrize(("order", "tol_T"), [(4, 1e-5), (6, 1e-7)])
def test_thick_solenoid_rho_expansion(order: int, tol_T: float):
    """Inside the bore the expansion of the closed-form on-axis field converges to
    the elliptic shells, at any z (worst at the coil's own center)"""
    pts = _points(jr.key(1), 400, -1.5 * PITCH, 1.5 * PITCH, APERTURE)
    B_shells = _B(COIL, pts)
    B_series = _B(with_model(COIL, f"axial{order}"), pts)
    assert jnp.abs(B_shells).max() > 20 * u.tesla
    assert jnp.abs(B_series - B_shells).max() < tol_T * u.tesla


def _lattice(n_coils: int, model: str = "cel3x8") -> list[TransformEMField]:
    coils = []
    for i in range(n_coils):
        coil = ThickSolenoid(
            Rin=COIL.Rin,
            Rout=COIL.Rout,
            jphi=COIL.jphi * (-1) ** i,
            L=COIL.L,
            model=model,
        )
        coils.append(
            TransformEMField(
                transform=Transform.make_translation(z=i * PITCH), field=coil
            )
        )
    return coils


def test_tiered_solenoids_one_tier_is_the_stack():
    n = 12
    zc = [i * PITCH for i in range(n)]
    pts = _points(jr.key(2), 200, 4 * PITCH, 7 * PITCH, APERTURE)
    full = StackedField.stack(_lattice(n, "axial6"))
    tiered = TieredSolenoids.from_fields(_lattice(n), zc, tiers=((n, "axial6"),))
    assert jnp.allclose(_B(full, pts), _B(tiered, pts), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "z_range", [(-PITCH, PITCH), (5 * PITCH, 7 * PITCH), (10 * PITCH, 12 * PITCH)]
)
def test_tiered_solenoids_rings_cover_each_coil_once(z_range):
    """Disjoint tiers with one model sum to the full stack, also where the windows
    clip at either end of the stack"""
    n = 12
    zc = [i * PITCH for i in range(n)]
    pts = _points(jr.key(4), 100, *z_range, APERTURE)
    full = StackedField.stack(_lattice(n))
    tiers = ((3, "cel3x8"), (6, "cel3x8"), (n, "cel3x8"))
    tiered = TieredSolenoids.from_fields(_lattice(n), zc, tiers=tiers)
    assert jnp.allclose(_B(full, pts), _B(tiered, pts), rtol=1e-10, atol=1e-12)


def test_tiered_solenoids_accuracy_and_gradient():
    """The default tiers (near cel shells, then fewer shells, then the multipole)
    against every coil from cel3x8 shells; also the gradient with respect to the
    current"""
    n = 80
    zc = [i * PITCH for i in range(n)]
    pts = _points(jr.key(3), 100, 39 * PITCH, 40 * PITCH, APERTURE)
    tiers = ((4, "cel3x8"), (32, "cel2x4"), (n, "multipole7"))
    full = StackedField.stack(_lattice(n))
    tiered = TieredSolenoids.from_fields(_lattice(n), zc, tiers=tiers)
    assert jnp.abs(_B(tiered, pts) - _B(full, pts)).max() < 1e-9 * u.tesla

    def loss(scale, field_of):
        return jnp.sum(_B(field_of(scale), pts) ** 2)

    def scaled(stack_type):
        def field_of(scale):
            coils = [
                TransformEMField(
                    transform=c.transform,
                    field=ThickSolenoid(
                        Rin=c.field.Rin,
                        Rout=c.field.Rout,
                        jphi=c.field.jphi * scale,
                        L=c.field.L,
                    ),
                )
                for c in _lattice(n)
            ]
            if stack_type == "tiered":
                return TieredSolenoids.from_fields(coils, zc, tiers=tiers)
            return StackedField.stack(coils)

        return field_of

    g_full = jax.grad(loss)(1.0, scaled("full"))
    g_tiered = jax.grad(loss)(1.0, scaled("tiered"))
    assert g_tiered == pytest.approx(g_full, rel=1e-6)


@pytest.mark.parametrize(
    ("n", "tiers", "expected"),
    [
        (14, ((8, "axial6"), (32, "axial2")), ((8, "axial6"), (14, "axial2"))),
        (400, ((4, "cel3x8"), (32, "cel2x4")), ((4, "cel3x8"), (32, "cel2x4"))),
        (8, ((8, "axial6"), (32, "axial2")), ((8, "axial6"),)),
        (
            20,
            ((8, "axial6"), (8, "axial2"), (256, "axial1")),
            ((8, "axial6"), (20, "axial1")),
        ),
    ],
)
def test_tiered_solenoids_effective_tiers(n, tiers, expected):
    """Tiers clip to the stack; tiers covering the same coils collapse"""
    zc = [i * PITCH for i in range(n)]
    tiered = TieredSolenoids.from_fields(_lattice(n), zc, tiers=tiers)
    assert tiered.effective_tiers() == expected


@pytest.mark.parametrize(
    ("r_min", "nmax", "tol_T"), [(1600, 7, 1e-5), (6400, 7, 1e-11)]
)
def test_thick_solenoid_multipole(r_min: float, nmax: int, tol_T: float):
    """The exterior multipole against Carlson shells beyond r_min, rho up to 1 m"""
    rho, z = jnp.meshgrid(
        jnp.linspace(0.0, 1000.0, 21),
        jnp.concatenate(
            [-jnp.geomspace(r_min, 4 * r_min, 21), jnp.geomspace(r_min, 4 * r_min, 21)]
        ),
        indexing="ij",
    )
    ref = jnp.vectorize(
        lambda r, z: COIL.B_shells(r, z, num_shells=32, method="carlson")
    )
    mp = jnp.vectorize(lambda r, z: COIL.B_multipole(r, z, nmax))
    for a, b in zip(ref(rho, z), mp(rho, z), strict=True):
        assert jnp.abs(a - b).max() < tol_T * u.tesla
    # on axis it is the closed form's series
    zs = jnp.array([-4 * r_min, r_min, 2 * r_min])
    Bz = jax.vmap(lambda z: COIL.B_multipole(0.0, z, nmax)[1])(zs)
    assert Bz == pytest.approx(COIL.Bz_onaxis(zs), rel=1e-3 if r_min < 2000 else 1e-10)
