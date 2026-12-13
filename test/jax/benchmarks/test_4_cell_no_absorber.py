"""Benchmark 4: low-emittance beam through the cooling cell, no absorber.

Table 4 of the cooling code benchmarking note.
"""

import cooling_common as cc
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from beamline.jax.geometry import BeamPipe
from beamline.jax.integrate.propagate import diffrax_solve
from beamline.jax.kinematics import MuonStateDz

N_BEAM = 10_000
N_Z = 201  # 4 mm save spacing
SEED = 20240702


@pytest.mark.extended
def test_benchmark_4_cooling_cell_no_absorber(artifacts_dir):
    """With no material the transport is symplectic, so emittance growth
    measures integrator error.

    The entry-plane assertions cross-check the beam generator against the
    moment diagnostics: if either drops a factor of the muon mass or beta, the
    recovered emittance and beta function will not match Table 4.
    """
    field = cc.cooling_cell_field()
    aperture = BeamPipe(radius=cc.APERTURE)

    beam = cc.make_beam(
        jr.key(SEED),
        N_BEAM,
        momentum=cc.REF_MOMENTUM,
        beta_perp=107.0 * u.mm,
        eps_perp=2.5e-3 * u.mm,
        sigma_t=0.003532 * u.ns,
        sigma_E=0.3692 * u.MeV,
    )
    zs = jnp.linspace(0.0 * u.mm, cc.CELL_LENGTH, N_Z)

    @jax.jit
    @jax.vmap
    def run(start: MuonStateDz) -> MuonStateDz:
        ys, _ = diffrax_solve(
            field=field, start=start, cts=zs, aperture=aperture, rtol=1e-7, atol=1e-9
        )
        return ys

    track = run(beam)
    survived = np.asarray(track.is_alive()[:, -1])
    transmission = float(survived.mean())

    metadata = {
        "benchmark": "4, Table 4 (low emittance), no absorber",
        "n_particles": N_BEAM,
        "transmission": f"{transmission:.6f}",
        "rf_phase_deg": cc.RF_PHASE_DEG,
        "n_fringe_cells": cc.N_FRINGE,
        "aperture_mm": cc.APERTURE / u.mm,
    }
    moments = cc.write_cell_artifacts(
        artifacts_dir, "benchmark_4_cell_no_absorber", zs, track, survived, metadata
    )

    # Table 4 sigma_x is 0.376 mm, so draw thin tracks to resolve the beam
    cc.export_usd(
        artifacts_dir,
        "benchmark_4_cell_no_absorber",
        {"field": field},
        track,
        select=survived,
        width=0.1 * u.mm,
    )

    # The moments are only meaningful at a common reference plane
    assert np.max(moments["plane_residual_max"]) < 0.1 * u.mm
    # Generator and diagnostics agree with Table 4.
    assert moments["eps_t"][0] == pytest.approx(2.5e-3 * u.mm, rel=0.05)
    assert moments["beta_t"][0] == pytest.approx(107.0 * u.mm, rel=0.05)
    assert moments["eps_long_eV_ms"][0] == pytest.approx(1.304e-3, rel=0.05)
    # Symplectic transport conserves both emittances.
    assert moments["eps_t"][-1] == pytest.approx(moments["eps_t"][0], rel=0.01)
    assert moments["eps_l"][-1] == pytest.approx(moments["eps_l"][0], rel=0.01)
    # A flipped coil polarity shows up here and almost nowhere else.
    assert abs(moments["l_kin"][-1]) < 0.05 * u.mm * u.MeV
    # RF sign convention: 20 deg off bunching must accelerate.
    assert moments["energy_mean"][-1] > moments["energy_mean"][0]
    # Table 4 sigma_x is 0.376 mm, so the aperture is 217 sigma away.
    assert transmission == pytest.approx(1.0)
