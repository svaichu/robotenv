"""The complete, declarative description of one environment, with one hash."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .._canon import HASH_DISPLAY_LENGTH, canonical_json, check_keys, sha256_hex, within
from .._pretty import indent, pre_html
from .control import NATIVE_MODES, ControlConfig, MultiControl, NativeGains, control_from_dict
from ..errors import ConfigError
from ..robot import ExternalRobot, MultiRobot, ParametricArm, robot_from_dict
from .mount import check_mount_fits_robot
from .sim import SimConfig
from .task import TaskConfig


@dataclass(frozen=True, slots=True)
class EnvConfig:
    robot: ParametricArm | ExternalRobot | MultiRobot
    control: ControlConfig | MultiControl
    task: TaskConfig
    sim: SimConfig

    def __post_init__(self):
        for name, cls in (
            ("robot", (ParametricArm, ExternalRobot, MultiRobot)),
            ("control", (ControlConfig, MultiControl)),
            ("task", TaskConfig),
            ("sim", SimConfig),
        ):
            if not isinstance(getattr(self, name), cls):
                names = " or ".join(c.__name__ for c in (cls if isinstance(cls, tuple) else (cls,)))
                raise ConfigError(name, f"expected {names}")

        self._check_control_against_robot()
        check_mount_fits_robot(self.task.mount, self.robot)
        self._check_options_against_robot()

    def _member_controls(self) -> list[tuple[str | None, Any, ControlConfig]]:
        """``(member name or None, robot, its ControlConfig)``: one entry per member of a ``MultiRobot``, else one."""
        robot, control = self.robot, self.control
        if not isinstance(robot, MultiRobot):
            return [(None, robot, control)]
        if isinstance(control, MultiControl):
            return [(name, member, control[name]) for name, member in robot.members]
        return [(name, member, control) for name, member in robot.members]

    def _check_control_against_robot(self) -> None:
        control, robot = self.control, self.robot
        if isinstance(control, MultiControl):
            if not isinstance(robot, MultiRobot):
                raise ConfigError("control", "a MultiControl is for a MultiRobot; one robot takes a ControlConfig")
            if control.names != robot.names:
                raise ConfigError(
                    "control", f"name the members in their order, {list(robot.names)}; got {list(control.names)}"
                )
            for name, member, c in self._member_controls():
                self._check_gains(c, member.n, f"control.{name}")
                self._check_gains_against_member(c, member, f"robot {name!r}", f"control.{name}")
            return
        self._check_gains(control, robot.n, "control")  # one ControlConfig: per-joint values cover every joint, in member order
        for name, member, c in self._member_controls():
            self._check_gains_against_member(c, member, "the model" if name is None else f"robot {name!r}", "control")

    @staticmethod
    def _check_gains(control: ControlConfig, n: int, path: str) -> None:
        for name in ("kp", "kd"):
            v = getattr(control.gains, name, None)
            if isinstance(v, tuple) and len(v) != n:
                raise ConfigError(f"{path}.gains.{name}", f"expected {n} per-joint values, got {len(v)}")

    @staticmethod
    def _check_gains_against_member(control: ControlConfig, robot, who: str, path: str) -> None:
        """``path`` is where ``control`` sits: ``control``, or ``control.<member>`` in a ``MultiControl``."""
        gains = control.gains
        if isinstance(robot, ExternalRobot):
            # FixedGains and InertiaScaledGains replace the model's actuators with ours, so any mode fits; NativeGains
            # drives the model's own actuators, so the mode must fit their kind.
            if isinstance(gains, NativeGains):
                fits = NATIVE_MODES[robot.actuator_kind]
                if control.mode not in fits:
                    hint = (
                        f"the modes that fit are {list(fits)}" if fits else
                        "no mode fits: restrict robot.joints to joints with one kind of actuator, or use FixedGains"
                    )
                    raise ConfigError(
                        f"{path}.mode",
                        f"mode {control.mode!r} does not fit {who}'s {robot.actuator_kind!r} actuators; {hint}",
                    )
        elif isinstance(gains, NativeGains):
            raise ConfigError(f"{path}.gains", f"NativeGains drives a model's own actuators: it needs an ExternalRobot, not {who}")

    def _check_options_against_robot(self) -> None:
        """Collision options that name members (``self_collision`` as a mapping, ``member_collision``) need a MultiRobot
        with those members."""
        options = self.sim.options
        named = getattr(options, "self_collision_by_member", {})
        if not isinstance(self.robot, MultiRobot):
            if named:
                raise ConfigError("sim.options.self_collision", "naming members is for a MultiRobot; one robot takes a bool")
            if getattr(options, "member_collision", True) is False:
                raise ConfigError("sim.options.member_collision", "is for a MultiRobot: one robot has no other member to collide with")
            return
        unknown = [n for n in named if n not in self.robot.names]
        if unknown:
            raise ConfigError(
                "sim.options.self_collision", f"unknown members {unknown}; the members are {list(self.robot.names)}"
            )

    # --- printing ------------------------------------------------------------------

    def __repr__(self) -> str:
        """The hash, then each section as it prints itself, indented."""
        return "\n".join([
            f"EnvConfig  env_hash={self.env_hash}",
            *(indent(repr(s)) for s in (self.robot, self.control, self.task, self.sim)),
        ])

    def _repr_html_(self) -> str:
        return pre_html(repr(self))

    # --- resolution and hashing ----------------------------------------------------

    def resolve(self) -> "EnvConfig":
        """A concrete config with region policies resolved into numbers. Idempotent.

        Nothing needs resolving yet; later policies (family-reachable regions) will be turned into
        numbers here, before hashing.
        """
        return self

    def hash_dict(self) -> dict[str, Any]:
        r = self.resolve()
        return {
            "robot_hash": r.robot.full_hash,
            "control": r.control.to_dict(),
            "task": r.task.to_dict(),
            "sim": r.sim.to_dict(),
        }

    @property
    def full_env_hash(self) -> str:
        return sha256_hex(canonical_json(self.hash_dict()))

    @property
    def env_hash(self) -> str:
        return self.full_env_hash[:HASH_DISPLAY_LENGTH]

    # --- serialization -------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot": self.robot.to_dict(),
            "control": self.control.to_dict(),
            "task": self.task.to_dict(),
            "sim": self.sim.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EnvConfig":
        check_keys(d, {"robot", "control", "task", "sim"}, "")
        return cls(
            robot=within("robot", robot_from_dict, d["robot"]),
            control=within("control", control_from_dict, d["control"]),
            task=within("task", TaskConfig.from_dict, d["task"]),
            sim=within("sim", SimConfig.from_dict, d["sim"]),
        )
