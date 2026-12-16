import json
import time
from functools import partial

import hepunits as u
import jax
import jax.numpy as jnp
import pytest
from matplotlib import pyplot as plt

from beamline.jax.magnet import solenoid as jsol
from beamline.jax.magnet.axial_expansion import B_rhoexpansion
from beamline.numpy import solenoid as nsol

REF_SOLENOID = nsol.ThinShellSolenoid(
    R=43.81 * u.mm,
    jphi=600 * u.ampere / (0.289 * u.mm),
    L=34.68 * u.mm,
)

# parameters from an example in the muon cooling benchmark
SOLENOID = jsol.ThinShellSolenoid(
    R=43.81 * u.mm,
    jphi=600 * u.ampere / (0.289 * u.mm),
    L=34.68 * u.mm,
)


def _get_bfun(solenoid: jsol.ThinShellSolenoid, fun: str):
    if fun == "elliptic":
        bfun = solenoid.B_elliptic
    elif fun.startswith("cel"):
        n_iter = int(fun.removeprefix("cel") or 7)
        bfun = partial(solenoid.B_cel, n_iter=n_iter)
    elif fun == "fukushima":
        bfun = solenoid.B_fukushima
    elif fun.startswith("rhoexpansion"):
        order = int(fun.removeprefix("rhoexpansion"))
        bfun = partial(solenoid.B_rhoexpansion, order=order)
    elif fun == "quadrature":
        bfun = solenoid.B_quadloop
    elif fun == "dA":
        bfun = solenoid.B_dA
    else:
        raise RuntimeError
    return jax.jit(jnp.vectorize(bfun))


def test_thin_shell_elliptic():
    ref = REF_SOLENOID
    solenoid = SOLENOID

    rho, z = jnp.meshgrid(
        jnp.linspace(0, 2 * solenoid.R, 200),
        jnp.linspace(-solenoid.L, solenoid.L, 101),
        indexing="ij",
    )

    Brho, Bz = jnp.vectorize(solenoid.B_elliptic)(rho, z)
    Brho_exp, Bz_exp = ref._B_Caciagli(rho, z)

    # actually here we're doing better for small rho than numpy
    assert Brho == pytest.approx(Brho_exp, abs=1e-10)
    assert Bz == pytest.approx(Bz_exp)


def test_thin_shell_rhoexpansion():
    ref = REF_SOLENOID
    solenoid = SOLENOID
    rho, z = jnp.meshgrid(
        jnp.linspace(0, 0.5 * solenoid.R, 100),
        jnp.linspace(-solenoid.L, solenoid.L, 100),
        indexing="ij",
    )

    Brho, Bz = jnp.vectorize(solenoid.B_rhoexpansion)(rho, z)
    Brho_exp, Bz_exp = ref._B_rhoexpansion(rho, z)
    assert Brho == pytest.approx(Brho_exp)
    assert Bz == pytest.approx(Bz_exp)


@pytest.mark.parametrize(
    ("ref", "cmp", "rholim", "rtol", "atol"),
    [
        # Try to tighten tolerances as much as possible, so this is a good reference
        # rho expansion is very good for small rho
        ("rhoexpansion8", "elliptic", 0.5, 5e-7, 1e-7),
        # but quickly becomes less accurate near R
        ("rhoexpansion8", "elliptic", 0.9, 0.034, 3e-3),
        ("rhoexpansion8", "quadrature", 0.5, 5e-7, 1e-7),
        # the other elliptic-integral methods agree with Carlson's to near rounding
        ("elliptic", "cel", 2.0, 1e-12, 1e-13),
        # Fukushima's J swap divides by (R - rho): ~1e-11 within a few % of the shell
        ("elliptic", "fukushima", 2.0, 1e-10, 1e-10),
        # ("rhoexpansion8", "dA", 0.5, 3e-10),
    ],
)
def test_thin_shell_comparison(
    ref: str, cmp: str, rholim: float, rtol: float, atol: float
):
    """Compare two different solenoid field calculation methods"""
    solenoid = SOLENOID
    B0 = solenoid.Bz_onaxis(0.0)

    rho, z = jnp.meshgrid(
        jnp.linspace(0, rholim * solenoid.R, 200),
        jnp.linspace(-solenoid.L, solenoid.L, 201),
        indexing="ij",
    )

    Brho, Bz = _get_bfun(solenoid, cmp)(rho, z)
    Brho_exp, Bz_exp = _get_bfun(solenoid, ref)(rho, z)
    # Scale to fraction of B0 so atol means something physical
    Brho /= B0
    Bz /= B0
    Brho_exp /= B0
    Bz_exp /= B0
    assert Brho == pytest.approx(Brho_exp, abs=atol, rel=rtol)
    assert Bz == pytest.approx(Bz_exp, abs=atol, rel=rtol)


@pytest.mark.skip("not ready")
def test_B_dA():
    solenoid = SOLENOID

    rho, z = jnp.array(0.0 * solenoid.R), jnp.array(0.4 * solenoid.L)
    A, dA_drho = jax.value_and_grad(solenoid.A, argnums=0)(rho, z)
    dA_dz = jax.grad(solenoid.A, argnums=1)(rho, z)
    assert jnp.isfinite(A)
    assert jnp.isfinite(dA_drho)
    assert jnp.isfinite(dA_dz)
    # Brho, Bz = solenoid.B_dA(rho, z)


@pytest.mark.parametrize("bfun", ["rhoexpansion2", "rhoexpansion8", "elliptic"])
def test_thin_shell_divergence(bfun: str):
    """Test the divergence is zero in the solenoid"""
    sol = SOLENOID

    fun = _get_bfun(sol, bfun)

    def rhoBrho(rho, z):
        Brho, _ = fun(rho, z)
        return rho * Brho

    def Bz(rho, z):
        _, Bz = fun(rho, z)
        return Bz

    def divergence(rho, z):
        drhoBrho_drho = jax.grad(rhoBrho, argnums=0)(rho, z)
        dBz_dz = jax.grad(Bz, argnums=1)(rho, z)
        return drhoBrho_drho / rho + dBz_dz

    rng_rho, rng_z = jax.random.split(jax.random.PRNGKey(1234), 2)
    npts = 1000
    # stay inside solenoid (where rho expansion converges)
    rhovals = jax.random.uniform(rng_rho, shape=(npts,), minval=0.0, maxval=sol.R)
    rhovals.at[::10].set(0.0)  # include some on-axis points
    zvals = jax.random.uniform(
        rng_z, shape=(npts,), minval=-2 * sol.L, maxval=2 * sol.L
    )

    div = jax.vmap(divergence)(rhovals, zvals)
    div_expected = jnp.zeros_like(div)
    assert div == pytest.approx(div_expected, rel=1e-15, abs=1e-15)


@pytest.mark.parametrize(
    "fun",
    [
        "elliptic",
        "cel",
        "cel3",
        "fukushima",
        "rhoexpansion1",
        "rhoexpansion2",
        "rhoexpansion4",
        "rhoexpansion8",
        "quadrature",
    ],
)
def test_solenoid_performance(benchmark, fun: str):
    solenoid = SOLENOID
    rho, z = jnp.meshgrid(
        jnp.linspace(0, 2 * solenoid.R, 200),
        jnp.linspace(-2 * solenoid.L, 2 * solenoid.L, 101),
        indexing="ij",
    )

    bfun = _get_bfun(solenoid, fun)

    def run_bfun():
        Brho, Bz = bfun(rho, z)
        (Brho + Bz).block_until_ready()

    # warmup
    run_bfun()
    benchmark(run_bfun)


ERRMAP_METHODS = ("cel", "cel3", "fukushima", "rhoexpansion8", "quadrature")


def test_method_errmap(artifacts_dir):
    """rho-z maps of each field method's error against Carlson's (``B_elliptic``)

    Writes ``solenoid_method_errmap.png``: max(|dBrho|, |dBz|) / B0 on a log
    scale, for rho in [0, 2R] and z in [-2L, 2L]. The grid does not hit the
    shell (rho = R) exactly.
    """
    sol = SOLENOID
    B0 = sol.Bz_onaxis(0.0)
    rho, z = jnp.meshgrid(
        jnp.linspace(0, 2 * sol.R, 200),
        jnp.linspace(-2 * sol.L, 2 * sol.L, 201),
        indexing="ij",
    )
    Brho0, Bz0 = _get_bfun(sol, "elliptic")(rho, z)

    fig, axes = plt.subplots(
        1,
        len(ERRMAP_METHODS),
        figsize=(2.6 * len(ERRMAP_METHODS) + 1, 3.6),
        sharey=True,
        layout="constrained",
    )
    maxerr = {}
    off_shell = jnp.abs(rho / sol.R - 1) > 0.1
    for ax, fun in zip(axes, ERRMAP_METHODS, strict=True):
        Brho, Bz = _get_bfun(sol, fun)(rho, z)
        err = jnp.maximum(jnp.abs(Brho - Brho0), jnp.abs(Bz - Bz0)) / B0
        maxerr[fun] = float(jnp.max(err))
        maxerr[fun + "_off_shell"] = float(jnp.max(jnp.where(off_shell, err, 0.0)))
        im = ax.pcolormesh(
            z / sol.L,
            rho / sol.R,
            jnp.log10(jnp.maximum(err, 1e-17)),
            vmin=-17,
            vmax=0,
            cmap="viridis",
        )
        ax.axhline(1.0, color="w", lw=0.8, ls="--")
        ax.set_title(f"{fun}\nmax {maxerr[fun]:.1e}", fontsize=9)
        ax.set_xlabel("z / L")
    axes[0].set_ylabel("rho / R")
    fig.colorbar(im, ax=axes, label="log10 max |dB| / B0 vs Carlson")
    fig.savefig(artifacts_dir / "solenoid_method_errmap.png", dpi=120)
    plt.close(fig)

    assert maxerr["cel"] < 1e-13
    assert maxerr["fukushima"] < 1e-10
    assert maxerr["fukushima_off_shell"] < 1e-13


def test_optimize_rho0limit(artifacts_dir):
    """How the rho -> 0 limit was optimized

    As rho gets smaller, the elliptic formula gets less accurate, with a minimum around 1e-6 in this example
    """

    solenoid = SOLENOID

    zpts = jnp.linspace(-2 * solenoid.L, 2 * solenoid.L, 201)

    @jnp.vectorize
    def maxdiff(rho):
        Bz0 = solenoid.Bz_onaxis(zpts)
        Brho_exp, Bz_exp = jax.vmap(solenoid.B_rhoexpansion, in_axes=(None, 0))(
            rho, zpts
        )
        Brho_cac, Bz_cac = jax.vmap(solenoid.B_elliptic, in_axes=(None, 0))(rho, zpts)
        return (
            jnp.max(jnp.abs(Bz_exp - Bz0)),
            jnp.max(jnp.abs(Brho_exp)),
            jnp.max(jnp.abs(Bz_cac - Bz0)),
            jnp.max(jnp.abs(Brho_cac)),
        )

    fig, ax = plt.subplots()

    rhovals = jnp.geomspace(1e-16, 1e-6 * solenoid.R, 100)
    dBz_exp, Brho_exp, dBz_cac, Brho_cac = maxdiff(rhovals)
    _, _, Bz0_cac, Brho0_cac = maxdiff(jnp.array(0.0))
    ax.plot(
        rhovals / solenoid.R,
        dBz_exp,
        color="C0",
        ls="--",
        label="|Bz expansion - Bz on-axis|",
    )
    ax.plot(
        rhovals / solenoid.R, Brho_exp, color="C1", ls="--", label="|Brho expansion|"
    )
    ax.plot(
        rhovals / solenoid.R, dBz_cac, color="C0", label="|Bz elliptic - Bz on-axis|"
    )
    ax.plot(rhovals / solenoid.R, Brho_cac, color="C1", label="|Brho elliptic|")
    ax.axhline(Bz0_cac, color="C0", ls=":", label="|Bz diff @rho=0|")
    ax.axhline(Brho0_cac, color="C1", ls=":", label=f"|Brho={Brho0_cac} @rho=0|")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rho / R")
    ax.set_ylabel("Max Difference (kT)")
    ax.legend()
    fig.savefig(artifacts_dir / "optimize_rho0limit.png")


@pytest.mark.parametrize("vmap", [True, False])
def test_thick_shell_onaxis(vmap: bool):
    """Gauss-Legendre shell quadrature vs the closed-form on-axis field"""
    solenoid = jsol.ThickSolenoid(
        Rin=250.0 * u.mm,
        Rout=419.3 * u.mm,
        jphi=500.0 * u.A / u.mm**2,
        L=140.0 * u.mm,
    )
    zpts = jnp.linspace(-4 * solenoid.L, 4 * solenoid.L, 101)
    Bz_expected = solenoid.Bz_onaxis(zpts)
    Brho, Bz = jax.vmap(lambda z: solenoid.B_shells(0.0, z, vmap=vmap))(zpts)
    assert Bz == pytest.approx(Bz_expected, rel=1e-12)
    assert Brho == pytest.approx(jnp.zeros_like(Brho), abs=1e-12 * jnp.max(Bz))
    assert Bz_expected[50] / u.tesla == pytest.approx(22.21, abs=0.01)


@pytest.mark.extended
@pytest.mark.parametrize("method", ["carlson", "cel", "fukushima"])
@pytest.mark.parametrize("shells", [4, 8, 16])
@pytest.mark.parametrize("vmap", ["vmap", "scan"])
@pytest.mark.parametrize("grad", ["grad", "val"])
def test_thick_shell_performance(
    benchmark, method: str, shells: int, vmap: str, grad: str
):
    """Performance of thick shell solenoid field/gradient calculation

    With Gauss-Legendre shells, vmap is ~10% faster than scan for values and
    ~30% faster for gradients. In this grid (rho up to 0.95 Rin) 8 shells give
    ~1e-6 accuracy (better far from the winding), vs ~1e-3 for the previous
    200 uniform shells at ~10x the cost.
    """

    solenoid = jsol.ThickSolenoid(
        Rin=250.0 * u.mm,
        Rout=419.3 * u.mm,
        jphi=500.0 * u.A / u.mm**2,
        L=140.0 * u.mm,
    )

    # field region inside the bore, where the shell quadrature converges exponentially
    rho, z = jnp.meshgrid(
        jnp.linspace(0, 0.95 * solenoid.Rin, 20),
        jnp.linspace(-2 * solenoid.L, 2 * solenoid.L, 10),
        indexing="ij",
    )

    @jax.jit
    @jnp.vectorize
    def bfun(rho, z):
        if grad == "grad":
            return jax.jacfwd(solenoid.B_shells, argnums=(0, 1))(
                rho, z, num_shells=shells, vmap=vmap == "vmap", method=method
            )
        return solenoid.B_shells(
            rho, z, num_shells=shells, vmap=vmap == "vmap", method=method
        )

    def run_bfun():
        jax.block_until_ready(bfun(rho, z))

    # warmup
    run_bfun()

    # field accuracy vs a converged (64 node) reference
    Brho, Bz = jax.jit(
        jnp.vectorize(partial(solenoid.B_shells, num_shells=shells, method=method))
    )(rho, z)
    Brho_ref, Bz_ref = jax.jit(
        jnp.vectorize(partial(solenoid.B_shells, num_shells=64, method="carlson"))
    )(rho, z)
    scale = jnp.max(jnp.abs(Bz_ref))
    benchmark.extra_info["max_rel_err"] = float(
        max(jnp.max(jnp.abs(Brho - Brho_ref)), jnp.max(jnp.abs(Bz - Bz_ref))) / scale
    )
    benchmark(run_bfun)


SHELLS = (4, 6, 8, 12, 16)


def _tradeoff_configs():
    """(family, knob label, ThickSolenoid -> (rho, z) -> (Brho, Bz))"""

    def shells(method, num_shells, **options):
        return lambda sol: partial(
            sol.B_shells, num_shells=num_shells, method=method, **options
        )

    def expansion(order):
        return lambda sol: partial(B_rhoexpansion, sol.Bz_onaxis, order=order)

    return [
        *[("Carlson, by shells", f"{n}", shells("carlson", n)) for n in SHELLS],
        *[
            (f"cel n_iter={k}, by shells", f"{n}", shells("cel", n, n_iter=k))
            for k in (2, 3, 4, 7)
            for n in SHELLS
        ],
        *[
            (
                "Fukushima, 8 shells, by halvings/terms",
                f"{h}/{t}",
                shells("fukushima", 8, n_half=h, n_terms=t),
            )
            for h, t in ((2, 8), (3, 8), (4, 10), (5, 12), (6, 12))
        ],
        *[
            ("axial (rho) expansion, by order", f"{o}", expansion(o))
            for o in (1, 2, 3, 4, 6, 8)
        ],
    ]


@pytest.mark.extended
def test_method_tradeoff(artifacts_dir):
    """Accuracy against time for every thick-coil field method and truncation option

    On the thick coil, not one shell: the elliptic-integral methods cost ~one thin
    shell per Gauss-Legendre node, while the axial expansion evaluates the coil's
    closed-form on-axis field once. The benchmark 4 coil, against Carlson with 32
    shells, in two regions: the aperture (rho < 81.6 mm, any z) and the far field
    (rho up to 3 Rout, |z| > 2L), which a tilted or offset coil sees outside its
    own aperture. Writes ``solenoid_method_tradeoff_{platform}.png`` and ``.json``.
    """
    sol = jsol.ThickSolenoid(
        Rin=250.0 * u.mm, Rout=419.3 * u.mm, jphi=500.0 * u.A / u.mm**2, L=140.0 * u.mm
    )
    Rout, L = sol.Rout, sol.L
    aperture = 81.6 * u.mm
    key_r, key_z, key_s = jax.random.split(jax.random.PRNGKey(0), 3)
    ntime = 10_000
    regions = {
        "aperture (rho < 81.6 mm, |z| < 1.5 m)": (
            jnp.meshgrid(
                jnp.linspace(0, aperture, 41),
                jnp.linspace(-1500.0, 1500.0, 301),
                indexing="ij",
            ),
            (
                aperture * jnp.sqrt(jax.random.uniform(key_r, (ntime,))),
                jax.random.uniform(key_z, (ntime,), minval=-1500.0, maxval=1500.0),
            ),
        ),
        "far field (rho < 3 Rout, 2L < |z| < 10L)": (
            jnp.meshgrid(
                jnp.linspace(0, 3 * Rout, 121),
                jnp.concatenate(
                    [
                        -jnp.linspace(10 * L, 2 * L, 41),
                        jnp.linspace(2 * L, 10 * L, 41),
                    ]
                ),
                indexing="ij",
            ),
            (
                3 * Rout * jax.random.uniform(key_r, (ntime,)),
                jnp.where(jax.random.bernoulli(key_s, shape=(ntime,)), 1, -1)
                * jax.random.uniform(key_z, (ntime,), minval=2 * L, maxval=10 * L),
            ),
        ),
    }
    ref = jax.jit(jnp.vectorize(partial(sol.B_shells, num_shells=32, method="carlson")))

    def time_per_point(fun, rho, z):
        jax.block_until_ready(fun(rho, z))
        best = float("inf")
        for _ in range(10):
            t0 = time.perf_counter()
            jax.block_until_ready(fun(rho, z))
            best = min(best, time.perf_counter() - t0)
        return best / rho.size

    results = {}
    for region, ((rho_g, z_g), (rho_t, z_t)) in regions.items():
        Brho0, Bz0 = ref(rho_g, z_g)
        rows = results[region] = []
        for family, knob, make in _tradeoff_configs():
            fun = jax.jit(jax.vmap(make(sol)))
            Brho, Bz = fun(rho_g.ravel(), z_g.ravel())
            err = jnp.maximum(jnp.abs(Brho - Brho0.ravel()), jnp.abs(Bz - Bz0.ravel()))
            rows.append(
                {
                    "family": family,
                    "knob": knob,
                    "max_err_T": float(jnp.max(err)) / u.tesla,
                    "ns_per_point": time_per_point(fun, rho_t, z_t) * 1e9,
                }
            )

    platform = jax.devices()[0].platform
    with open(artifacts_dir / f"solenoid_method_tradeoff_{platform}.json", "w") as f:
        json.dump(results, f, indent=1)

    families = list(dict.fromkeys(c[0] for c in _tradeoff_configs()))
    markers = "osDv^P<>"
    floor = 1e-16
    ymax = 1e2
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, (region, rows) in zip(axes, results.items(), strict=True):
        for i, family in enumerate(families):
            pts = [r for r in rows if r["family"] == family]
            x = [r["ns_per_point"] for r in pts]
            y = [max(r["max_err_T"], floor) for r in pts]
            ax.plot(x, y, marker=markers[i], color=f"C{i}", lw=1.2, ms=6, label=family)
            for k, (r, xi, yi) in enumerate(zip(pts, x, y, strict=True)):
                if yi > ymax:
                    continue
                # alternate above/below so clustered knobs stay readable
                ax.annotate(
                    r["knob"],
                    (xi, yi),
                    xytext=(3, 4 if k % 2 == 0 else -10),
                    textcoords="offset points",
                    fontsize=7,
                    color="0.3",
                )
        off: dict[str, list[str]] = {}
        for r in rows:
            if r["max_err_T"] > ymax:
                off.setdefault(r["family"].split(",")[0], []).append(r["knob"])
        if off:
            ax.text(
                0.02,
                0.02,
                "off scale (> 100 T): "
                + "; ".join(f"{f} {', '.join(k)}" for f, k in off.items()),
                transform=ax.transAxes,
                fontsize=7,
                color="0.3",
                wrap=True,
            )
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_yscale("log")
        ax.set_ylim(floor / 3, ymax)
        ax.grid(True, which="major", color="0.9")
        ax.set_title(region, fontsize=10)
        ax.set_xlabel(f"time per point [ns], {platform}, {ntime} points")
    axes[0].set_ylabel("max |dB| against Carlson, 32 shells [T]")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Benchmark 4 coil: field accuracy against cost"
        " (errors below 1e-16 T drawn at 1e-16)",
        fontsize=11,
    )
    fig.savefig(artifacts_dir / f"solenoid_method_tradeoff_{platform}.png", dpi=120)
    plt.close(fig)
