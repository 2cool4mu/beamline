"""Shared definitions for the cooling code benchmarks.

Reference:
https://indico.cern.ch/event/1446644/attachments/2918391/5121897/Cooling_Code_Benchmarking-1.pdf
"""

import importlib.util
from types import SimpleNamespace

import equinox as eqx
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from matplotlib import pyplot as plt

from beamline.jax.absorber.scattering import (
    highland_scattering_sampler,  # noqa: F401
    mixture_scattering_sampler,
)
from beamline.jax.absorber.straggling import landau_energy_loss_sampler
from beamline.jax.coordinates import Cartesian3, Cartesian4, Transform
from beamline.jax.emfield import EMTensorField, StackedField, SumField, TransformEMField
from beamline.jax.integrate.stochastic import (
    StochasticKick,
    energy_loss_kick,
    scattering_kick,
)
from beamline.jax.kinematics import MuonStateDz
from beamline.jax.magnet.solenoid import ThickSolenoid
from beamline.jax.rfcavity.pillbox import PillboxCavity
from beamline.jax.types import SFloat
from beamline.jax.util.beam import beam_moments
from beamline.jax.util.table_io import write_states_csv, write_table_csv

SOLENOID = ThickSolenoid(
    Rin=250.0 * u.mm,
    Rout=419.3 * u.mm,
    jphi=500.0 * u.A / u.mm**2,
    L=140.0 * u.mm,
)

# Swap these two lines to change straggling/scattering models
STRAGGLING_SAMPLER = landau_energy_loss_sampler
SCATTERING_SAMPLER = mixture_scattering_sampler  # or highland

KICK = StochasticKick(
    straggling=energy_loss_kick(STRAGGLING_SAMPLER),
    scattering=scattering_kick(SCATTERING_SAMPLER),
)

CELL_LENGTH = 800.0 * u.mm
COIL_Z = (100.7 * u.mm, 699.3 * u.mm)  # Table 4 gives the first; second by symmetry
RF_CENTERS = (211.4 * u.mm, 400.0 * u.mm, 588.6 * u.mm)  # 188.6 mm pitch about 400
APERTURE = 81.6 * u.mm  # beam pipe and iris radius are both this
N_FRINGE = 3  # cells added up and downstream for correct fringe overlap
ABSORBER_HALF = 5.0 * u.mm  # half the Table 5 thickness, one at each end
RF_PHASE_DEG = 20.0  # Table 4, relative to bunching mode
REF_MOMENTUM = 200.0 * u.MeV


def reference_muon() -> MuonStateDz:
    """An on-axis 200 MeV/c muon at the origin."""
    return MuonStateDz.make(
        position=Cartesian4.make(),
        momentum=Cartesian3.make(z=REF_MOMENTUM),
        q=1,
    )


def cooling_cell_field(phase_deg: float = RF_PHASE_DEG) -> EMTensorField:
    """Coils plus the three-cell RF cavity for the demonstrator cell.

    Coils alternate polarity with an 800 mm period. N_FRINGE cells are added
    up and downstream so the overlapping fringe fields at the tracking
    boundaries are right (section 4).

    Each cavity's phase is derived from the reference particle's arrival time
    at that cavity's own center. This reproduces the required 180 deg adjacent
    phasing: the 188.6 mm pitch is beta*lambda/2 = 188.26 mm at beta = 0.8842,
    so consecutive phases differ by very nearly pi.
    """
    frequency = 704.0 * u.MHz
    beta = reference_muon().beta()
    phase_turns = phase_deg / 360.0

    # Coils: one list, stacked, because they are the expensive part to compile.
    coil_pos = SOLENOID
    coil_neg = eqx.tree_at(lambda s: s.jphi, SOLENOID, -SOLENOID.jphi)
    coils = [
        TransformEMField(
            transform=Transform.make_translation(z=zc + n * CELL_LENGTH),
            field=coil,
        )
        for n in range(-N_FRINGE, N_FRINGE + 1)
        for zc, coil in zip(COIL_Z, (coil_pos, coil_neg), strict=True)
    ]

    def place_cavity(zc: SFloat) -> EMTensorField:
        tc = zc / (beta * u.c_light)
        return TransformEMField(
            transform=Transform.make_translation(z=zc),
            field=PillboxCavity(
                length=183.6 * u.mm,
                frequency=frequency,
                E0=30.0 * u.MV / u.m,
                mode="TM",
                m=0,
                n=1,
                p=0,
                phase=-2 * u.pi * ((tc * frequency - 0.25 + phase_turns) % 1.0),
            ),
        )

    cavities = StackedField(fields=eqx.filter_vmap(place_cavity)(jnp.array(RF_CENTERS)))
    return SumField([StackedField.stack(coils), cavities])


def make_beam(
    key, n: int, *, momentum, beta_perp, eps_perp, sigma_t, sigma_E
) -> MuonStateDz:
    """Cylindrically symmetric Gaussian beam with alpha = 0 and L_kin = 0.

        sigma_x  = sqrt(beta_perp * eps_perp * m / p)
        sigma_px = sqrt(eps_perp * m * p / beta_perp)

    With alpha = 0 and L_kin = 0 there are no correlations, so x, px, y, py are
    independent.

    Targets: Table 4 gives sigma_x = 0.375923 mm, sigma_px = 0.702660 MeV/c;
    Table 5 gives sigma_x = 11.887730 mm, sigma_px = 22.220050 MeV/c.
    """
    ref = MuonStateDz.make(
        position=Cartesian4.make(),
        momentum=Cartesian3.make(z=momentum),
        q=1,
    )
    m, E0 = ref.mass, ref.kin.t.ct

    kx, kpx, ky, kpy, kt, kE = jr.split(key, 6)
    sig_x = jnp.sqrt(beta_perp * eps_perp * m / momentum)
    sig_p = jnp.sqrt(eps_perp * m * momentum / beta_perp)

    x = sig_x * jr.normal(kx, (n,))
    y = sig_x * jr.normal(ky, (n,))
    px = sig_p * jr.normal(kpx, (n,))
    py = sig_p * jr.normal(kpy, (n,))
    E = E0 + sigma_E * jr.normal(kE, (n,))
    ct = u.c_light * sigma_t * jr.normal(kt, (n,))
    pz = jnp.sqrt(E**2 - m**2 - px**2 - py**2)

    # MuonState.make computes the energy via coords.dot(coords), which is only
    # valid for a single 3-vector, so build the ensemble one particle at a time.
    @jax.vmap
    def one(x, y, ct, px, py, pz) -> MuonStateDz:
        return MuonStateDz.make(
            position=Cartesian4.make(x=x, y=y, z=0.0 * u.mm, ct=ct),
            momentum=Cartesian3.make(x=px, y=py, z=pz),
            q=1,
        )

    return one(x, y, ct, px, py, pz)


def write_cell_artifacts(artifacts_dir, stem, zs, track, survived, metadata):
    """Beam moments vs z (CSV + figure) and the surviving end-plane states.

    Returns the moments dict (arrays over save points) for assertions.
    """
    mass = reference_muon().mass
    moments = jax.vmap(beam_moments, in_axes=(1, None))(track, jnp.asarray(survived))
    moments = {k: np.asarray(v) for k, v in moments.items()}
    for i, name in enumerate("xyz"):
        moments[f"plane_normal_{name}"] = moments["plane_normal"][:, i]
    del moments["plane_normal"]
    # benchmark note units: Tables 4 and 5 quote eps_long in eV*ms
    moments["eps_long_eV_ms"] = moments["eps_l"] * mass / u.c_light / (u.eV * u.ms)
    moments["survivors"] = np.asarray(track.is_alive()).mean(axis=0)

    write_table_csv(
        artifacts_dir / f"{stem}_moments.csv",
        {"z_mm": np.asarray(zs) / u.mm, **moments},
        metadata=metadata,
    )
    end = jax.tree.map(lambda a: a[np.asarray(survived), -1], track)
    write_states_csv(artifacts_dir / f"{stem}_end_states.csv", end)

    panels = {
        r"$\beta_\perp$ [mm]": moments["beta_t"],
        r"$\alpha_\perp$": moments["alpha_t"],
        r"$L_{kin}$ [mm MeV/c]": moments["l_kin"],
        r"$\epsilon_\perp$ [mm]": moments["eps_t"],
        r"$\epsilon_L$ [eV ms]": moments["eps_long_eV_ms"],
        r"$\langle p_z \rangle$ [MeV/c]": moments["pz_mean"],
        r"$\sigma_E$ [MeV]": moments["energy_rms"],
        "survivors": moments["survivors"],
    }
    zmm = np.asarray(zs) / u.mm
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
    for ax, (label, values) in zip(axes.flat, panels.items(), strict=True):
        ax.plot(zmm, values, lw=1.2)
        ax.set(ylabel=label)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("z [mm]")
    fig.suptitle(stem.replace("_", " "))
    fig.tight_layout()
    fig.savefig(artifacts_dir / f"{stem}_moments.png", dpi=140)
    plt.close(fig)
    return moments


def export_usd(
    artifacts_dir,
    stem: str,
    volumes: dict,
    track,
    *,
    select=None,
    n_tracks: int = 100,
    max_points: int = 200,
    width: float = 2.0 * u.mm,
) -> None:
    """Write ``<stem>.usdz``: the beamline volumes plus a sample of the tracks

    ``track`` is a state with leaves shaped (n_particles, n_save, ...), as
    returned by a vmapped solve. Tracks are restricted to ``select`` (a boolean
    mask over particles, e.g. the survivors) and then thinned to at most
    ``n_tracks`` evenly spaced particles and ``max_points`` points per track,
    so the scene stays light enough to open and render.

    Skipped when usd-core is not installed, since it is an optional extra.
    """
    if importlib.util.find_spec("pxr") is None:
        return
    from beamline.jax.export.usd import (
        add_trajectories,
        add_volume,
        make_stage,
        save_usdz,
    )

    positions = np.asarray(track.kin.p.coords)  # (n_particles, n_save, 4)
    candidates = np.arange(positions.shape[0])
    if select is not None:
        candidates = candidates[np.asarray(select)]
    if len(candidates) > n_tracks:
        candidates = candidates[
            np.linspace(0, len(candidates) - 1, n_tracks).astype(int)
        ]
    n_save = positions.shape[1]
    steps = np.unique(np.linspace(0, n_save - 1, min(n_save, max_points)).astype(int))
    # add_trajectories wants (n_save, n_particles, 4) under states.kin.p.coords
    coords = positions[candidates][:, steps].swapaxes(0, 1)
    thinned = SimpleNamespace(kin=SimpleNamespace(p=SimpleNamespace(coords=coords)))

    stage = make_stage(str(artifacts_dir / f"{stem}.usdz"))
    for name, vol in volumes.items():
        add_volume(stage, f"/beamline/{name}", vol)
    add_trajectories(stage, "/trajectories", thinned, width=width)
    save_usdz(stage)
