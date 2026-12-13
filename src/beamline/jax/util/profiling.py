"""Named profiling scopes and a per-scope breakdown of a jitted function

Hot code paths wrap their parts in ``jax.named_scope`` with the names below.
The scope only tags the traced operations' metadata: it does not change the
computation, and XLA still fuses across scope boundaries.

``profile_scopes`` runs a function once under ``jax.profiler`` and attributes
the time of each executed XLA operation to the innermost of these scopes found
in its metadata, on CPU and GPU alike. A fused operation built from several
scopes is split between them in proportion to its member operations, so the
breakdown is approximate where XLA fused across a boundary.
"""

import collections
import dataclasses
import glob
import gzip
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax

# Scope names. Keep them distinct identifiers: they are matched as path
# components of an operation's ``op_name`` metadata.
SOLVER_STEP = "bl_solver_step"
"""One Runge-Kutta step (all stages), excluding the field evaluations"""
FIELD = "bl_field"
"""Field evaluation contracted with the four-momentum (inside each RK stage)"""
STEP_CONTROL = "bl_step_control"
"""Step-size adaptation, excluding the boundary distance query"""
BOUNDARY = "bl_boundary"
"""Signed distance to the nearest field or material boundary"""
MATERIAL_PATH = "bl_material_path"
"""Path length through material over the step (material boundary queries)"""
INTERACTION_PARAMS = "bl_interaction_params"
"""Material interaction parameters (Bethe, Landau/Vavilov, scattering)"""
KICK = "bl_kick"
"""Sampling and applying the stochastic energy loss and scattering kick"""
STATUS = "bl_status"
"""Particle status update (aperture, range-out, reversal)"""
STEP_RECORD = "bl_step_record"
"""Optional per-step diagnostics record"""

ALL_SCOPES = (
    SOLVER_STEP,
    FIELD,
    STEP_CONTROL,
    BOUNDARY,
    MATERIAL_PATH,
    INTERACTION_PARAMS,
    KICK,
    STATUS,
    STEP_RECORD,
)
UNSCOPED = "(unscoped)"
"""Operations outside every scope: loop control, copies, setup"""


@dataclasses.dataclass
class ScopeProfile:
    """Time per scope from one profiled call (see ``profile_scopes``)"""

    platform: str
    wall_s: float
    """Wall time of the profiled call"""
    busy_s: float
    """Summed self time of the function's operations (all threads/streams)"""
    by_scope_s: dict[str, float]
    """Busy time attributed to each scope, plus ``UNSCOPED``"""
    top_unscoped: list[tuple[str, float]]
    """The largest unscoped operations by self time"""
    trace_dir: str

    def table(self) -> str:
        busy_frac = self.busy_s / self.wall_s
        lines = [
            (
                f"platform {self.platform}: wall {self.wall_s:.3f} s, "
                f"busy {self.busy_s:.3f} s ({busy_frac:.0%} of wall)"
            ),
            f"{'scope':<24}{'seconds':>10}{'of busy':>10}",
        ]
        for name, t in sorted(self.by_scope_s.items(), key=lambda kv: -kv[1]):
            lines.append(f"{name:<24}{t:>10.3f}{t / self.busy_s:>10.1%}")
        lines.append("largest unscoped operations:")
        lines += [f"  {t:>8.3f} s  {op}" for op, t in self.top_unscoped]
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# One HLO instruction per line: "[ROOT] [%]name = type op(...), ... metadata={...}"
_INSTRUCTION = re.compile(r"^\s*(?:ROOT\s+)?%?([\w.\-]+) = (.*)$")
_OP_NAME = re.compile(r'op_name="([^"]*)"')
_CALLS = re.compile(r"\bcalls=%?([\w.\-]+)")


def _parse_hlo(hlo: str) -> tuple[str, dict[str, list[str]]]:
    """Module name, and for each instruction the op_names it is built from

    A fusion's op_names are those of the instructions in its fused computation.
    """
    module = re.search(r"^HloModule\s+([\w.\-]+)", hlo, re.MULTILINE)
    own: dict[str, str] = {}
    calls: dict[str, str] = {}
    members: dict[str, list[str]] = collections.defaultdict(list)
    computation = None
    for line in hlo.splitlines():
        if line and not line[0].isspace() and line.rstrip().endswith("{"):
            computation = line.removeprefix("ENTRY ").lstrip("%").split()[0]
            continue
        m = _INSTRUCTION.match(line)
        if not m:
            continue
        name, rest = m.groups()
        if op := _OP_NAME.search(rest):
            own[name] = op.group(1)
            if computation:
                members[computation].append(op.group(1))
        if c := _CALLS.search(rest):
            calls[name] = c.group(1)
    built: dict[str, list[str]] = {}
    for name in own.keys() | calls.keys():
        ops = members.get(calls.get(name, ""), []) or [own.get(name, "")]
        built[name] = ops
    return (module.group(1) if module else ""), built


def _innermost_scope(op_name: str, scopes: tuple[str, ...]) -> str:
    for part in reversed(op_name.split("/")):
        for scope in scopes:
            # transformed scopes appear wrapped, e.g. "jvp(bl_field)"
            if part == scope or part.endswith(f"({scope})"):
                return scope
    return UNSCOPED


def _self_times(events: list[dict]) -> list[tuple[dict, float]]:
    """Each event's duration minus that of events nested in it on its thread"""
    out = []
    by_thread = collections.defaultdict(list)
    for e in events:
        by_thread[(e.get("pid"), e.get("tid"))].append(e)
    for evs in by_thread.values():
        evs.sort(key=lambda e: (e["ts"], -e["dur"]))
        stack: list[list] = []  # [event, end, child time]
        for e in evs:
            while stack and e["ts"] >= stack[-1][1]:
                done = stack.pop()
                out.append((done[0], done[0]["dur"] - done[2]))
            if stack:
                stack[-1][2] += e["dur"]
            stack.append([e, e["ts"] + e["dur"], 0.0])
        out += [(d[0], d[0]["dur"] - d[2]) for d in stack]
    return out


def profile_scopes(
    fn: Callable,
    *args: Any,
    trace_dir: str | Path,
    scopes: tuple[str, ...] = ALL_SCOPES,
    n_top_unscoped: int = 8,
) -> ScopeProfile:
    """Run ``jax.jit(fn)(*args)`` once under the profiler and break it down by scope

    The function is compiled and run once untraced first, so the profile holds
    one steady-state call. The raw trace is kept in ``trace_dir``; its
    ``*.trace.json.gz`` opens in Perfetto (ui.perfetto.dev).
    """
    compiled = jax.jit(fn).lower(*args).compile()
    module, built = _parse_hlo(compiled.as_text())
    jax.block_until_ready(compiled(*args))

    trace_dir = Path(trace_dir)
    with jax.profiler.trace(str(trace_dir), create_perfetto_trace=True):
        t0 = time.perf_counter()
        jax.block_until_ready(compiled(*args))
        wall = time.perf_counter() - t0

    path = max(
        glob.glob(f"{trace_dir}/**/*.trace.json.gz", recursive=True),
        key=lambda p: Path(p).stat().st_mtime,
    )
    with gzip.open(path) as f:
        trace = json.load(f)
    events = [
        e
        for e in trace["traceEvents"]
        if e.get("ph") == "X"
        and e.get("args", {}).get("hlo_module") == module
        and "hlo_op" in e.get("args", {})
    ]
    by_scope: collections.Counter[str] = collections.Counter()
    unscoped_ops: collections.Counter[str] = collections.Counter()
    for e, self_us in _self_times(events):
        op = e["args"]["hlo_op"]
        shares = collections.Counter(
            _innermost_scope(n, scopes) for n in built.get(op, [""])
        )
        total = sum(shares.values())
        for scope, count in shares.items():
            by_scope[scope] += self_us * 1e-6 * count / total
        if UNSCOPED in shares:
            unscoped_ops[op] += self_us * 1e-6 * shares[UNSCOPED] / total

    return ScopeProfile(
        platform=jax.devices()[0].platform,
        wall_s=wall,
        busy_s=sum(by_scope.values()),
        by_scope_s=dict(by_scope),
        top_unscoped=unscoped_ops.most_common(n_top_unscoped),
        trace_dir=str(trace_dir),
    )
