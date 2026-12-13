"""Profile benchmark 4 (cooling cell with absorbers) by named scope.

Writes the per-scope breakdown and the raw profiler trace to test_artifacts, for
the default field model ("tiered" coils and windowed RF) and for "elliptic"
(every coil from elliptic-integral shells and every cavity) to compare.
The batch defaults to 2000 particles on GPU and 100 on CPU; override it with
BEAMLINE_PROFILE_N. The ``*.trace.json.gz`` under the trace directory opens
in Perfetto (ui.perfetto.dev).

On GPU, turn off XLA's command buffers (CUDA graphs), which are on by default:

    XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_command_buffer=" pytest -m extended ...

A command buffer appears in the trace as a single event, so the kernels inside it
cannot be attributed to scopes; with the cheaper tiered field XLA wraps most of
the field in one, leaving ~90% of busy time unscoped. The test skips on GPU
without the flag. Command buffers make the run ~20% faster, so wall times here
are a little pessimistic.
"""

import json
import os
import shutil

import cooling_common as cc
import jax
import jax.random as jr
import pytest

from beamline.jax.geometry import BeamPipe
from beamline.jax.integrate.stochastic import stochastic_solve
from beamline.jax.util import profiling

N_Z = 201
SEED = 20240703
DEFAULT_N = {"gpu": 2000, "cpu": 100}


@pytest.mark.extended
@pytest.mark.parametrize("coil_model", ["tiered", "elliptic"])
def test_benchmark_4_cell_profile(artifacts_dir, coil_model: str):
    platform = jax.devices()[0].platform
    flags = os.environ.get("XLA_FLAGS", "").split()
    if platform == "gpu" and "--xla_gpu_enable_command_buffer=" not in flags:
        pytest.skip(
            "set XLA_FLAGS=--xla_gpu_enable_command_buffer= (see module docstring)"
        )
    n = int(os.environ.get("BEAMLINE_PROFILE_N", DEFAULT_N.get(platform, 100)))

    field = cc.cooling_cell_field(coil_model=coil_model)
    absorbers = cc.cell_absorbers()
    beam = cc.make_beam(jr.key(SEED), n)
    keys = jr.split(jr.key(SEED + 1), n)
    zs = jax.numpy.linspace(0.0, cc.CELL_LENGTH, N_Z)

    @jax.vmap
    def run(start, key):
        ys, stats = stochastic_solve(
            field,
            absorbers,
            start,
            zs,
            key,
            kick=cc.KICK,
            aperture=BeamPipe(radius=cc.APERTURE),
        )
        return ys, stats["num_steps_per_interval"]

    stem = f"benchmark_4_{coil_model}_{platform}_{n}"
    trace_dir = artifacts_dir / f"{stem}_trace"
    shutil.rmtree(trace_dir, ignore_errors=True)
    prof = profiling.profile_scopes(run, beam, keys, trace_dir=trace_dir)

    # How long the batch waits on its slowest particle (see num_steps_per_interval)
    _, steps = jax.jit(run)(beam, keys)
    lockstep_iterations = int(steps.max(axis=0).sum())
    mean_steps = float(steps.sum(axis=1).mean())

    summary = prof.to_json() | {
        "n_particles": n,
        "ms_per_particle": prof.wall_s / n * 1e3,
        "lockstep_iterations": lockstep_iterations,
        "mean_steps_per_particle": mean_steps,
        "ms_per_lockstep_iteration": prof.wall_s / lockstep_iterations * 1e3,
    }
    (artifacts_dir / f"{stem}_profile.json").write_text(json.dumps(summary, indent=1))
    table = (
        prof.table()
        + f"\n{n} particles: {summary['ms_per_particle']:.2f} ms/particle,"
        + f" {lockstep_iterations} lockstep iterations"
        + f" ({summary['ms_per_lockstep_iteration']:.2f} ms each),"
        + f" {mean_steps:.0f} mean steps/particle"
    )
    (artifacts_dir / f"{stem}_profile.txt").write_text(table + "\n")

    # Catch scopes lost to a refactor: most of the time should be attributed
    scoped = 1.0 - prof.by_scope_s.get(profiling.UNSCOPED, 0.0) / prof.busy_s
    assert scoped > 0.5, f"only {scoped:.0%} of busy time is in a named scope"
    assert prof.by_scope_s.get(profiling.FIELD, 0.0) > 0.0
