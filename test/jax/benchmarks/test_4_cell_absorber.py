"""Benchmark 4: nominal-emittance beam through the cooling cell with absorbers.

Table 5 of the cooling code benchmarking note.
"""

import cooling_common as cc
import equinox as eqx
import gradient_check_common as gradcheck
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import (
    AbsorberCylinder,
    StackedMaterialVolume,
    TransformMaterialVolume,
)
from beamline.jax.coordinates import Transform
from beamline.jax.export.usd import add_trajectories, add_volume, make_stage, save_usdz
from beamline.jax.geometry import BeamPipe
from beamline.jax.integrate.stochastic import stochastic_solve
from beamline.jax.kinematics import MuonStateDz

N_BEAM = 2000
N_Z = 201
SEED = 20240703


@pytest.mark.extended
def test_benchmark_4_cooling_cell_absorber(artifacts_dir):
    """Two LiH absorbers of half the Table 5 thickness, one at each end, so the
    beam crosses one full absorber length per cell.

    Predicted for 10 mm of the PDG LiH entry (rho = 0.82) at 200 MeV/c:
      dE = 1.7145 MeV, X0 = 970.9 mm, x/X0 = 0.0103
      transverse: cooling -0.970%, heating +0.247%, net -0.72%
      longitudinal: sigma_E 11.680 -> 11.688 MeV (+0.065%)
      RF: transit-time factor 0.652, gain 3.687 MeV, net +1.97 MeV per cell
    """
    field = cc.cooling_cell_field()
    lih = MATERIALS["lithium_hydride_LiH"]

    # An absorber at each end, as one vmapped volume
    def place(zc):
        return TransformMaterialVolume(
            transform=Transform.make_translation(z=zc),
            material=AbsorberCylinder(
                material=lih, radius=cc.APERTURE, length=cc.ABSORBER_HALF
            ),
        )

    absorbers = StackedMaterialVolume(
        volumes=eqx.filter_vmap(place)(
            jnp.array([cc.ABSORBER_HALF / 2, cc.CELL_LENGTH - cc.ABSORBER_HALF / 2])
        )
    )

    beam = cc.make_beam(
        jr.key(SEED),
        N_BEAM,
        momentum=cc.REF_MOMENTUM,
        beta_perp=107.0 * u.mm,
        eps_perp=2.5 * u.mm,
        sigma_t=0.1117 * u.ns,
        sigma_E=11.68 * u.MeV,
    )
    zs = jnp.linspace(0.0 * u.mm, cc.CELL_LENGTH, N_Z)
    keys = jr.split(jr.key(SEED + 1), N_BEAM)

    def make_run(kick):
        @jax.jit
        @jax.vmap
        def run(start: MuonStateDz, key) -> MuonStateDz:
            ys, _ = stochastic_solve(
                field,
                absorbers,
                start,
                zs,
                key,
                kick=kick,
                aperture=BeamPipe(radius=cc.APERTURE),
            )
            return ys

        return run

    track = make_run(cc.KICK)(beam, keys)
    baseline = make_run(None)(beam, keys)

    survived = np.asarray(track.is_alive()[:, -1] & baseline.is_alive()[:, -1])
    transmission = float(np.asarray(track.is_alive()[:, -1]).mean())

    metadata = {
        "benchmark": "4, Table 5 (nominal emittance), 5 mm LiH at each end",
        "material": lih.name,
        "density_g_cm3": f"{lih.density / (u.g / u.cm3):.5f}",
        "note": "density is the PDG 0.82 g/cm3; benchmark Table 1 specifies 0.69",
        "absorber_half_thickness_mm": cc.ABSORBER_HALF / u.mm,
        "n_particles": N_BEAM,
        "transmission": f"{transmission:.6f}",
        "rf_phase_deg": cc.RF_PHASE_DEG,
    }
    moments = cc.write_cell_artifacts(
        artifacts_dir, "benchmark_4_cell_absorber", zs, track, survived, metadata
    )

    base = cc.write_cell_artifacts(
        artifacts_dir,
        "benchmark_4_cell_absorber_no_kicks",
        zs,
        baseline,
        survived,
        metadata,
    )
    # The moments are only meaningful at a common reference plane
    for m in (moments, base):
        assert np.max(m["plane_residual_max"]) < 0.1 * u.mm
    assert transmission > 0.5, f"transmission {transmission:.3f} implausibly low"

    def across(i0, i1):
        """eps_t change between save points i0 and i1, relative to transport alone"""
        kicked = moments["eps_t"][i1] / moments["eps_t"][i0]
        bare = base["eps_t"][i1] / base["eps_t"][i0]
        return kicked / bare - 1.0

    z = np.asarray(zs)
    after_first = int(np.searchsorted(z, cc.ABSORBER_HALF))
    before_second = int(np.searchsorted(z, cc.CELL_LENGTH - cc.ABSORBER_HALF)) - 1
    d1, d2 = across(0, after_first), across(before_second, -1)
    assert d1 < 0, f"first absorber did not cool: {d1:+.3%}"
    assert d2 < 0, f"second absorber did not cool: {d2:+.3%}"


def test_benchmark_4_usd(artifacts_dir):
    """Export the benchmark 4 cell, with 20 tracked muons, to a .usdz scene"""
    pytest.importorskip("pxr", reason="usd-core not installed")
    field = cc.cooling_cell_field()
    absorbers = cc.cooling_cell_absorbers()
    beam = cc.make_beam(
        jr.key(SEED),
        20,
        momentum=cc.REF_MOMENTUM,
        beta_perp=107.0 * u.mm,
        eps_perp=2.5 * u.mm,
        sigma_t=0.1117 * u.ns,
        sigma_E=11.68 * u.MeV,
    )
    zs = jnp.linspace(0.0 * u.mm, cc.CELL_LENGTH, N_Z)
    aperture = BeamPipe(radius=cc.APERTURE)

    @jax.jit
    @jax.vmap
    def run(start: MuonStateDz, key) -> MuonStateDz:
        ys, _ = stochastic_solve(
            field, absorbers, start, zs, key, kick=cc.KICK, aperture=aperture
        )
        return ys

    track = run(beam, jr.split(jr.key(SEED + 1), 20))

    stage = make_stage(str(artifacts_dir / "benchmark_4_cell_absorber.usdz"))
    add_volume(stage, "/beamline/field", field)
    add_volume(stage, "/beamline/absorbers", absorbers)
    # add_trajectories wants (time, particle), run returns (particle, time)
    add_trajectories(
        stage, "/trajectories", jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), track)
    )
    save_usdz(stage)
    for i in range(2):
        assert stage.GetPrimAtPath(f"/beamline/absorbers/absorber_cylinder_{i}")


@pytest.mark.extended
def test_benchmark_4_gradients(artifacts_dir):
    """Autodiff vs measured slopes through the benchmark 4 cell

    Mean energy loss, no scattering and tight solver tolerances make tracking
    deterministic, so the slope of an observable through runs at shifted
    parameter values (+/-0.1%) measures its derivative.
    """
    n_muons = 4
    n_points = 5  # runs per parameter, symmetric about nominal
    nominal = {
        "jphi": cc.SOLENOID.jphi,
        "phase_deg": cc.RF_PHASE_DEG,
        "E0": 30.0 * u.MV / u.m,
        "half_thickness": cc.ABSORBER_HALF,
        "p_ref": cc.REF_MOMENTUM,
    }
    Q = gradcheck.Quantity
    E_mean = Q("mean final energy", r"\langle E \rangle", "⟨E⟩", u.MeV, "MeV")
    r2_mean = Q("mean final radius²", r"\langle r^2 \rangle", "⟨r²⟩", u.mm**2, "mm²")
    checks = {  # parameter: (how to label it, the observable it drives)
        "jphi": (
            Q("coil current density", r"J_\phi", "J_φ", u.A / u.mm**2, "A/mm²"),
            ("r2_mean", r2_mean),
        ),
        "phase_deg": (
            Q("RF phase", r"\phi_\mathrm{RF}", "φ_RF", 1.0, "deg"),
            ("E_mean", E_mean),
        ),
        "E0": (
            Q("cavity peak field", "E_0", "E₀", u.MV / u.m, "MV/m"),
            ("E_mean", E_mean),
        ),
        "half_thickness": (
            Q("thickness of each absorber", r"t_\mathrm{abs}", "t_abs", u.mm, "mm"),
            ("E_mean", E_mean),
        ),
        "p_ref": (
            Q("beam reference momentum", r"p_\mathrm{ref}", "p_ref", u.MeV, "MeV/c"),
            ("E_mean", E_mean),
        ),
    }
    # only the end state: save points on the 4 mm grid make <E> jump with thickness
    zs = jnp.array([0.0 * u.mm, cc.CELL_LENGTH])
    keys = jr.split(jr.key(SEED + 1), n_muons)
    aperture = BeamPipe(radius=cc.APERTURE)

    def observables(p, forward_mode):
        field = cc.cooling_cell_field(
            phase_deg=p["phase_deg"], jphi=p["jphi"], E0=p["E0"]
        )
        absorbers = cc.cooling_cell_absorbers(p["half_thickness"])
        beam = cc.make_beam(
            jr.key(SEED),
            n_muons,
            momentum=p["p_ref"],
            beta_perp=107.0 * u.mm,
            eps_perp=2.5 * u.mm,
            sigma_t=0.1117 * u.ns,
            sigma_E=11.68 * u.MeV,
        )

        @jax.vmap
        def run(start: MuonStateDz, key) -> MuonStateDz:
            ys, _ = stochastic_solve(
                field,
                absorbers,
                start,
                zs,
                key,
                kick=gradcheck.MEAN_KICK,
                aperture=aperture,
                forward_mode=forward_mode,
                rtol=1e-11,
                atol=1e-13,
                max_substeps=2048,
            )
            return jax.tree.map(lambda a: a[-1], ys)

        end = run(beam, keys)
        return {
            "E_mean": jnp.mean(end.kin.t.ct),
            "r2_mean": jnp.mean(end.kin.p.x**2 + end.kin.p.y**2),
            "n_alive": jnp.sum(end.is_alive()).astype(float),
        }

    sim = jax.jit(lambda p: observables(p, forward_mode=False))
    assert float(sim(nominal)["n_alive"]) == n_muons, "a muon was lost at nominal"
    jac_fwd = jax.jit(jax.jacfwd(lambda p: observables(p, forward_mode=True)))(nominal)
    jac_rev = jax.jit(jax.jacrev(lambda p: observables(p, forward_mode=False)))(nominal)

    scans = {}
    for name, (parameter, (obs, observable)) in checks.items():
        dx = np.linspace(-1e-3, 1e-3, n_points) * nominal[name]
        ys = [float(sim({**nominal, name: nominal[name] + d})[obs]) for d in dx]
        scans[name] = {
            "parameter": parameter,
            "observable": observable,
            "dx": dx,
            "ys": ys,
            "forward": float(jac_fwd[obs][name]),
            "reverse": float(jac_rev[obs][name]),
        }
    results = gradcheck.write_gradient_artifacts(
        artifacts_dir,
        "benchmark_4_gradients",
        scans,
        f"Benchmark 4 cell: {n_muons} muons from z = 0 (absorber mid-plane),"
        " mean energy loss, no scattering\n"
        f"slopes measured from {n_points} runs per parameter over ±0.1%"
        " of nominal, vs autodiff",
    )

    for name, r in results.items():
        assert r["forward"] == pytest.approx(r["reverse"], rel=1e-6), name
        tol = max(3 * r["err"], 1e-3 * abs(r["slope"]))
        assert abs(r["forward"] - r["slope"]) <= tol, (
            f"{name}: AD {r['forward']:.6e} vs measured {r['slope']:.6e}"
            f" +/- {r['err']:.1e}"
        )
