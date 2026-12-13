"""Benchmark 3.1: muon distributions in kinetic energy and x' after an absorber.

Table 1 of the cooling code benchmarking note.
"""

import cooling_common as cc
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from matplotlib import pyplot as plt

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import AbsorberCylinder
from beamline.jax.coordinates import Cartesian3, Cartesian4
from beamline.jax.emfield import SimpleEMField
from beamline.jax.integrate.stochastic import stochastic_solve
from beamline.jax.kinematics import MuonStateDz, TrackingStatus
from beamline.jax.util.table_io import write_table_csv

# (material key, thickness, momentum, max stopped fraction).
ABSORBERS = [
    ("lithium_hydride_MICE", 65.37 * u.mm, 171.55 * u.MeV, 0.02),
    ("lithium_hydride_MICE", 65.37 * u.mm, 199.93 * u.MeV, 0.02),
    ("lithium_hydride_MICE", 65.37 * u.mm, 239.76 * u.MeV, 0.02),
    ("liquid_hydrogen_H2", 349.6 * u.mm, 164.9 * u.MeV, 0.02),
    ("liquid_hydrogen_H2", 349.6 * u.mm, 199.0 * u.MeV, 0.02),
    ("liquid_hydrogen_H2", 349.6 * u.mm, 237.1 * u.MeV, 0.02),
    ("liquid_hydrogen_H2", 10.0 * u.mm, 30.0 * u.MeV, 1.0),
]


CHUNK = 50_000  # divides N_PARTICLES, so every chunk compiles to one shape
SEED = 20240701
N_BINS = 400
N_PARTICLES = 100_000
N_PROFILE = 20_000
N_STEPS_PARTICLES = 100_000
N_S = 21  # depth points through the absorber
N_USD = 100  # tracks drawn in the USD scene
STEP_COUNTS = [1, 10, 100]
THETA_EDGES = np.linspace(-200e-3, 200e-3, 161)
CHAR_LENGTH = 5.0 * u.mm  # in-material segment length (AbsorberCylinder default)
MIN_T_OUT = 0.01 * u.MeV  # see _arrived


def _arrived(status, T, xp, z, z_want, thickness):
    """Mask of muons that reached ``z_want`` alive and still moving

    Muons that range out in the absorber are marked STOPPED_IN_MATERIAL and
    frozen short of ``z_want``. The exception is the step that leaves the
    absorber: its kick is applied at the step end, which is already outside the
    material, so ``is_stopped`` does not flag a muon that the last energy-loss
    draw brings to rest (``apply_energy_loss`` floors it at the rest mass). Such
    muons stay ALIVE and are excluded by ``MIN_T_OUT`` instead (about 12% of all
    muons in the 30 MeV/c, 10 mm LH2 case).
    """
    return (
        (status == TrackingStatus.ALIVE)
        & np.isfinite(T)
        & np.isfinite(xp)
        & (np.abs(z - z_want) < 1e-3 * thickness)
        & (T > MIN_T_OUT)
    )


def _absorber_metadata(absorber, thickness, momentum, n_particles) -> dict:
    mat = absorber.material
    return {
        "material": mat.name,
        "density_g_cm3": f"{mat.density / (u.g / u.cm3):.5f}",
        "radiation_length_g_cm2": f"{mat.radiation_length / (u.g / u.cm2):.3f}",
        "mean_excitation_eV": f"{mat.mean_excitation / u.eV:.2f}",
        "thickness_mm": f"{thickness / u.mm:.3f}",
        "momentum_MeV": f"{momentum / u.MeV:.3f}",
        "n_particles": n_particles,
        "char_length_mm": f"{absorber.char_length / u.mm:.3f}",
        "straggling_sampler": cc.STRAGGLING_SAMPLER.__name__,
        "scattering_sampler": cc.SCATTERING_SAMPLER.__name__,
    }


@pytest.mark.extended
@pytest.mark.parametrize(
    ("material_key", "thickness", "momentum", "max_stopped"),
    ABSORBERS,
    ids=[f"{k}_{p / u.MeV:g}MeV" for k, _, p, _ in ABSORBERS],
)
def test_benchmark_3p1_absorber(
    artifacts_dir, material_key, thickness, momentum, max_stopped
):
    """Particles start on axis along +z and are histogrammed downstream.

    Single-interval save grid [-thickness, +thickness]: an interior save point
    would force a sub-interval boundary inside the absorber.
    """
    absorber = AbsorberCylinder(
        material=MATERIALS[material_key],
        radius=250.0 * u.mm,
        length=thickness,
        char_length=CHAR_LENGTH,
    )
    start = MuonStateDz.make(
        position=Cartesian4.make(z=-thickness),
        momentum=Cartesian3.make(z=momentum),
        q=1,
    )
    field = SimpleEMField(E0=Cartesian3.make(), B0=Cartesian3.make())
    zs = jnp.array([-thickness, thickness])

    # Analytic predictions from the same material entry.
    params = absorber.interaction_params(start, thickness)
    mean_dE = float(params.mean_energy_loss)
    theta0 = float(params.theta0)
    T_in = float(start.kin.t.ct) - float(start.mass)

    @jax.jit
    @jax.vmap
    def run(key):
        # Return three scalars per particle rather than the saved state
        # to conserve memory.
        ys, _ = stochastic_solve(field, absorber, start, zs, key, kick=cc.KICK)
        end = jax.tree.map(lambda a: a[-1], ys)
        return (
            end.kin.t.ct - start.mass,
            end.kin.t.x / end.kin.t.z,
            end.kin.p.z,
            end.status,
        )

    # Clamp at zero: 3*mean_dE exceeds the kinetic energy when the absorber is
    # comparable to the muon range.
    T_edges = np.linspace(max(0.0, T_in - 3.0 * mean_dE), T_in, N_BINS + 1)
    xp_edges = np.linspace(-6.0 * theta0, 6.0 * theta0, N_BINS + 1)
    T_counts = np.zeros(N_BINS, dtype=np.int64)
    xp_counts = np.zeros(N_BINS, dtype=np.int64)
    n_outside = 0
    n_stopped = 0

    keys = jr.split(jr.key(SEED), N_PARTICLES)
    for i in range(0, N_PARTICLES, CHUNK):
        T_out, xp, z_end, status = (np.asarray(a) for a in run(keys[i : i + CHUNK]))
        arrived = _arrived(status, T_out, xp, z_end, thickness, thickness)
        n_stopped += int((~arrived).sum())
        T_out, xp = T_out[arrived], xp[arrived]
        T_counts += np.histogram(T_out, bins=T_edges)[0]
        xp_counts += np.histogram(xp, bins=xp_edges)[0]
        n_outside += int(
            np.sum((T_out < T_edges[0]) | (T_out > T_edges[-1]))
            + np.sum((xp < xp_edges[0]) | (xp > xp_edges[-1]))
        )

    stopped_frac = n_stopped / N_PARTICLES
    assert stopped_frac < max_stopped, (
        f"{stopped_frac:.3%} stopped, above the {max_stopped:.1%} bound for "
        "this configuration"
    )

    stem = f"benchmark_3p1_{material_key}_{momentum / u.MeV:.2f}MeV"
    mat = absorber.material
    write_table_csv(
        artifacts_dir / f"{stem}.csv",
        {
            "T_lo_MeV": T_edges[:-1],
            "T_hi_MeV": T_edges[1:],
            "T_count": T_counts,
            "xprime_lo": xp_edges[:-1],
            "xprime_hi": xp_edges[1:],
            "xprime_count": xp_counts,
        },
        metadata={
            **_absorber_metadata(absorber, thickness, momentum, N_PARTICLES),
            "predicted_mean_dE_MeV": f"{mean_dE:.5f}",
            "predicted_theta0_mrad": f"{theta0 * 1e3:.5f}",
            "transmission": f"{1.0 - stopped_frac:.6f}",
            "n_outside_histogram_range": n_outside,
            "n_stopped_in_absorber": n_stopped,
            "stopped_fraction": f"{stopped_frac:.6f}",
        },
    )

    # Interior save points split the absorber into sub-intervals, which is fine
    # for drawing but would bias the histograms, hence a separate small run.
    zs_track = jnp.linspace(-thickness, thickness, 41)
    tracks = jax.jit(
        jax.vmap(
            lambda key: stochastic_solve(
                field, absorber, start, zs_track, key, kick=cc.KICK
            )[0]
        )
    )(jr.split(jr.key(SEED + 3), N_USD))
    cc.export_usd(artifacts_dir, stem, {"absorber": absorber}, tracks, width=0.5 * u.mm)

    # Plot results
    T_mid = 0.5 * (T_edges[:-1] + T_edges[1:])
    xp_mid = 0.5 * (xp_edges[:-1] + xp_edges[1:])

    fig, (axT, axX) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Benchmark 3.1: {momentum / u.MeV:.2f} MeV/c muons through "
        f"{thickness / u.mm:.2f} mm {mat.name}"
    )

    axT.step(T_mid, T_counts, where="mid", color="#4c72b0")
    axT.axvline(
        T_in - mean_dE,
        color="#c44e52",
        lw=2,
        label=f"predicted mean loss = {mean_dE:.3f} MeV",
    )
    axT.set(xlabel="kinetic energy [MeV]", ylabel="count")
    axT.legend(fontsize=8)
    axT.grid(alpha=0.3)
    axX.step(xp_mid * 1e3, xp_counts, where="mid", color="#937860")
    axX.set(xlabel="x' [mrad]", ylabel="count")
    # Near the range limit almost nothing arrives, so skip the reference curve
    # and the log axis rather than dividing by a zero maximum.
    if xp_counts.max() > 0:
        gauss = np.exp(-0.5 * (xp_mid / theta0) ** 2)
        axX.plot(
            xp_mid * 1e3,
            gauss * xp_counts.max() / gauss.max(),
            color="k",
            lw=2,
            label=f"Highland $\\theta_0$ = {theta0 * 1e3:.3f} mrad",
        )
        axX.set_yscale("log")
        axX.legend(fontsize=8)
    axX.grid(alpha=0.3)
    axX.annotate(
        f"stopped in absorber: {stopped_frac:.3%}\n"
        f"transmission: {1.0 - stopped_frac:.3%}",
        xy=(0.02, 0.97),
        xycoords="axes fraction",
        va="top",
        fontsize=8,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(artifacts_dir / f"{stem}.png", dpi=130)
    plt.close(fig)


SLIDE_PANELS = [
    ("s8", "lithium_hydride_MICE", 65.37 * u.mm, 95.8, 0.02),
    ("s8", "lithium_hydride_MICE", 65.37 * u.mm, 120.5, 0.02),
    ("s8", "lithium_hydride_MICE", 65.37 * u.mm, 156.4, 0.02),
    ("s12", "lithium_hydride_MICE", 65.37 * u.mm, 96.0, 0.02),
    ("s12", "lithium_hydride_MICE", 65.37 * u.mm, 156.0, 0.02),
    ("s6", "liquid_hydrogen_H2", 349.6 * u.mm, 90.2, 0.02),
    ("s6", "liquid_hydrogen_H2", 349.6 * u.mm, 120.4, 0.02),
    ("s6", "liquid_hydrogen_H2", 349.6 * u.mm, 153.9, 0.02),
    ("s12", "liquid_hydrogen_H2", 349.6 * u.mm, 90.0, 0.02),
    ("s12", "liquid_hydrogen_H2", 349.6 * u.mm, 120.0, 0.02),
    ("s12", "liquid_hydrogen_H2", 349.6 * u.mm, 156.0, 0.02),
    ("s6", "liquid_hydrogen_H2", 10.0 * u.mm, 4.2, 1.0),
    ("s12", "liquid_hydrogen_H2", 10.0 * u.mm, 4.0, 1.0),
]


@pytest.mark.extended
@pytest.mark.parametrize(
    ("slide", "material_key", "thickness", "T_in", "max_stopped"),
    SLIDE_PANELS,
    ids=[f"{s}_{k.split('_')[0]}_{t:g}MeV" for s, k, _, t, _ in SLIDE_PANELS],
)
def test_benchmark_3p1_profiles(
    artifacts_dir, slide, material_key, thickness, T_in, max_stopped
):
    """Mean kinetic energy and RMS x-scattering angle vs depth.

    Momentum is derived from the slide's E_Kin(0) so the panel annotations
    match exactly: p = sqrt((T + m)^2 - m^2).
    """
    absorber = AbsorberCylinder(
        material=MATERIALS[material_key], radius=250.0 * u.mm, length=thickness
    )
    mass = float(
        MuonStateDz.make(
            position=Cartesian4.make(),
            momentum=Cartesian3.make(z=200.0 * u.MeV),
            q=1,
        ).mass
    )
    momentum = float(np.sqrt((T_in * u.MeV + mass) ** 2 - mass**2))
    start = MuonStateDz.make(
        position=Cartesian4.make(z=-thickness),
        momentum=Cartesian3.make(z=momentum),
        q=1,
    )
    field = SimpleEMField(E0=Cartesian3.make(), B0=Cartesian3.make())

    # The cylinder is centered on the origin, so depth s into the material maps
    # to z = s - thickness/2. Prepend the start plane for the vacuum drift in.
    s_grid = jnp.linspace(0.0, thickness, N_S)
    zs = jnp.concatenate([jnp.array([-thickness]), s_grid - thickness / 2])

    @jax.jit
    @jax.vmap
    def run(key):
        ys, _ = stochastic_solve(field, absorber, start, zs, key, kick=cc.KICK)
        T = ys.kin.t.ct - start.mass
        thx = ys.kin.t.x / ys.kin.t.z
        return T[1:], thx[1:], ys.kin.p.z[1:], ys.status[1:]

    z_want = np.asarray(zs[1:])

    T_all, th_all, ok_all = [], [], []
    keys = jr.split(jr.key(SEED + 1 + int(T_in * 10)), N_PROFILE)
    for i in range(0, N_PROFILE, CHUNK):
        T, thx, z, status = (np.asarray(a) for a in run(keys[i : i + CHUNK]))
        T_all.append(T)
        th_all.append(thx)
        ok_all.append(_arrived(status, T, thx, z, z_want, thickness))
    T = np.concatenate(T_all)
    thx = np.concatenate(th_all)
    ok = np.concatenate(ok_all)

    n = ok.sum(axis=0)
    mean_T = np.array([T[ok[:, j], j].mean() for j in range(N_S)])
    # The Landau mean is divergent. Compare on median and mode.
    med_T = np.array([np.median(T[ok[:, j], j]) for j in range(N_S)])
    mode_T = np.empty(N_S)
    for j in range(N_S):
        v = T[ok[:, j], j]
        h, e = np.histogram(v, bins=200)
        mode_T[j] = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
    sigma_T = np.array([T[ok[:, j], j].std() for j in range(N_S)])
    rms_thx = np.array([np.sqrt((thx[ok[:, j], j] ** 2).mean()) for j in range(N_S)])

    stem = f"benchmark_3p1_profile_{slide}_{material_key}_{T_in:g}MeV"

    write_table_csv(
        artifacts_dir / f"{stem}.csv",
        {
            "s_mm": np.asarray(s_grid) / u.mm,
            "n_alive": n,
            "mean_T_MeV": mean_T,
            "median_T_MeV": med_T,
            "mode_T_MeV": mode_T,
            "sigma_T_MeV": sigma_T,
            "rms_thetax_mrad": rms_thx * 1e3,
        },
        metadata={
            "slide": slide,
            **_absorber_metadata(absorber, thickness, momentum, N_PROFILE),
            "T_in_MeV": f"{float(start.kin.t.ct) - float(start.mass):.4f}",
        },
    )


@pytest.mark.extended
@pytest.mark.parametrize("n_steps", STEP_COUNTS)
def test_benchmark_3p1_step_scan(artifacts_dir, n_steps):
    """theta_x distribution vs number of in-material integration steps.

    char_length = thickness / n_steps reproduces their "steps" axis. A
    convolutional scattering model gives the same distribution at every step
    count; one whose log term is re-evaluated per segment does not.
    """
    thickness, momentum = 349.6 * u.mm, 164.9 * u.MeV
    absorber = AbsorberCylinder(
        material=MATERIALS["liquid_hydrogen_H2"],
        radius=250.0 * u.mm,
        length=thickness,
        char_length=thickness / n_steps,
    )
    start = MuonStateDz.make(
        position=Cartesian4.make(z=-thickness),
        momentum=Cartesian3.make(z=momentum),
        q=1,
    )
    field = SimpleEMField(E0=Cartesian3.make(), B0=Cartesian3.make())
    zs = jnp.array([-thickness, thickness])

    @jax.jit
    @jax.vmap
    def run(key):
        ys, _ = stochastic_solve(field, absorber, start, zs, key, kick=cc.KICK)
        end = jax.tree.map(lambda a: a[-1], ys)
        return (
            end.kin.t.ct - start.mass,
            end.kin.t.x / end.kin.t.z,
            end.kin.p.z,
            end.status,
        )

    counts = np.zeros(len(THETA_EDGES) - 1, dtype=np.int64)
    n_stopped = 0
    keys = jr.split(jr.key(SEED + 2), N_STEPS_PARTICLES)
    for i in range(0, N_STEPS_PARTICLES, CHUNK):
        T, thx, z_end, status = (np.asarray(a) for a in run(keys[i : i + CHUNK]))
        ok = _arrived(status, T, thx, z_end, thickness, thickness)
        n_stopped += int((~ok).sum())
        counts += np.histogram(thx[ok], bins=THETA_EDGES)[0]

    params = absorber.interaction_params(start, thickness)
    write_table_csv(
        artifacts_dir / f"benchmark_3p1_steps_{n_steps:04d}.csv",
        {
            "theta_lo_mrad": THETA_EDGES[:-1] * 1e3,
            "theta_hi_mrad": THETA_EDGES[1:] * 1e3,
            "count": counts,
        },
        metadata={
            **_absorber_metadata(absorber, thickness, momentum, N_STEPS_PARTICLES),
            "n_steps": n_steps,
            "n_stopped": n_stopped,
            "predicted_theta0_mrad": f"{float(params.theta0) * 1e3:.5f}",
        },
    )
