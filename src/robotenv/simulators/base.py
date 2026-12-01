"""Simulator protocol and capability checks. No heavy imports.

A simulator is a physics engine realized as code (``robotenv.simulators.<name>``). Which tasks exist is the business of task providers (``config.providers``); a provider
checks its own tasks against the simulator (``TaskProvider.validate``), so a simulator never lists task ids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..errors import Problem


_TASK_STREAM = 0x5DEECE66D  # offset of the task's random stream from ``sim.seed``, so the two streams differ


def task_seed(seed: int) -> int:
    """Seed of the task's random stream, shared by every simulator so the same seed gives the same task draws."""
    return (int(seed) + _TASK_STREAM) % (2**63)


@dataclass(frozen=True)
class Capabilities:
    control_modes: frozenset[str]
    devices: frozenset[str]  # {"cpu"}; "cuda" matches any "cuda:N"
    robot_kinds: frozenset[str]  # {"parametric"}
    integrators: frozenset[str]


@runtime_checkable
class Simulator(Protocol):
    name: str

    def capabilities(self) -> Capabilities: ...

    def validate(self, cfg: Any) -> list[Problem]:
        """Engine-specific checks beyond the capabilities."""
        ...

    def make_env(self, cfg: Any) -> Any:
        """Return a torchrl ``EnvBase``."""
        ...


def _modes(control: Any) -> list[tuple[str | None, str]]:
    """``(member name or None, mode)`` of a ``ControlConfig`` or of each member of a ``MultiControl``."""
    controls = getattr(control, "controls", None)
    return [(None, control.mode)] if controls is None else [(name, c.mode) for name, c in controls]


def member_configs(cfg: Any) -> list[tuple[str, Any]]:
    """For a ``MultiRobot`` config: ``(name, EnvConfig)`` of each member as if it ran alone (its robot, its control, its
    mount; the simulator's default options and no scene). The simulators compile and check a member through it; nothing
    here imports an engine."""
    from dataclasses import replace

    from ..config import EnvConfig, MultiControl

    robot, control = cfg.robot, cfg.control
    defaults = getattr(type(cfg.sim.options), "default", None)
    sim = replace(cfg.sim, scene="empty", options=defaults() if defaults is not None else cfg.sim.options)
    out = []
    slices = robot.joint_slices
    for name, member in robot.members:
        c = control[name] if isinstance(control, MultiControl) else _sliced(control, slices[name])
        task = replace(cfg.task, mount=cfg.task.mount[name])
        out.append((name, EnvConfig(robot=member, control=c, task=task, sim=sim)))
    return out


def _sliced(control: Any, part: slice) -> Any:
    """One ``ControlConfig`` for every member: per-joint gains cover all joints in member order, so a member takes its part."""
    from dataclasses import replace

    gains = control.gains
    per_joint = {k: getattr(gains, k)[part] for k in ("kp", "kd") if isinstance(getattr(gains, k, None), tuple)}
    return replace(control, gains=replace(gains, **per_joint)) if per_joint else control


def _robot_kind(robot: Any) -> str:
    kinds = {"ParametricArm": "parametric", "ExternalRobot": "external", "MultiRobot": "multi"}
    return kinds.get(type(robot).__name__, type(robot).__name__)


def check_capabilities(cfg: Any, caps: Capabilities, simulator: str = "") -> list[Problem]:
    """Every way ``cfg`` falls outside ``caps``, as problems naming the config path."""
    who = f"simulator {simulator!r}" if simulator else "this simulator"
    problems: list[Problem] = []

    def check(path: str, value: str, allowed: frozenset[str], what: str) -> None:
        if value not in allowed:
            problems.append(Problem(path, f"{who} does not support {what} {value!r}; supported: {sorted(allowed)}"))

    for name, mode in _modes(cfg.control):
        check("control.mode" if name is None else f"control.{name}.mode", mode, caps.control_modes, "control mode")
    check("sim.integrator", cfg.sim.integrator, caps.integrators, "integrator")
    check("robot", _robot_kind(cfg.robot), caps.robot_kinds, "robot kind")

    device = cfg.sim.device
    family = "cuda" if device.startswith("cuda") else device
    if family not in caps.devices:
        problems.append(
            Problem("sim.device", f"{who} does not support device {device!r}; supported: {sorted(caps.devices)}")
        )
    return problems
