"""Control interface configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .._canon import as_float, check_keys, within
from .._pretty import kv
from ..errors import ConfigError

CONTROL_MODES = (
    "joint_pos_abs",
    "joint_pos_delta",
    "joint_torque",
    "joint_vel",
    "ee_pos_delta",
    "ee_pose_delta",
)
_SCALED_MODES = frozenset({"joint_pos_delta", "joint_vel"})
# the control modes that drive the model's own actuators of each kind (NativeGains); "mixed" fits none
NATIVE_MODES = {
    "position": ("joint_pos_abs", "joint_pos_delta"),
    "torque": ("joint_torque",),
    "velocity": ("joint_vel",),
    "mixed": (),
}


def _gain(x: Any, name: str) -> float | tuple[float, ...]:
    try:
        items = tuple(x)
    except TypeError:
        v = as_float(x, name)
        if v < 0.0:
            raise ConfigError(name, "must be >= 0") from None
        return v
    out = tuple(as_float(v, f"{name}[{i}]") for i, v in enumerate(items))
    if not out:
        raise ConfigError(name, "must not be empty")
    for i, v in enumerate(out):
        if v < 0.0:
            raise ConfigError(f"{name}[{i}]", "must be >= 0")
    return out


@dataclass(frozen=True, slots=True)
class FixedGains:
    """Actuator gains. Scalars apply to every joint; sequences are per joint."""

    kp: float | tuple[float, ...]
    kd: float | tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "kp", _gain(self.kp, "kp"))
        object.__setattr__(self, "kd", _gain(self.kd, "kd"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "fixed",
            "kp": list(self.kp) if isinstance(self.kp, tuple) else self.kp,
            "kd": list(self.kd) if isinstance(self.kd, tuple) else self.kd,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FixedGains":
        check_keys(d, {"kind", "kp", "kd"}, "")
        if d["kind"] != "fixed":
            raise ConfigError("kind", f"unsupported gains {d['kind']!r}")
        return cls(kp=d["kp"], kd=d["kd"])


@dataclass(frozen=True, slots=True)
class InertiaScaledGains:
    """Gains derived from the inertia each joint sees, evaluated at ``home_qpos`` by the simulator.

    ``kp_i = bandwidth^2 * M_ii``, ``kd_i = max(2 * damping_ratio * sqrt(kp_i * M_ii) - damping_i, 0)``,
    with ``M`` the joint-space mass matrix of the compiled model (armature included). An approximation:
    ``M`` changes with configuration.
    """

    bandwidth: float  # rad/s
    damping_ratio: float  # dimensionless

    def __post_init__(self):
        for name in ("bandwidth", "damping_ratio"):
            v = as_float(getattr(self, name), name)
            if v <= 0.0:
                raise ConfigError(name, "must be > 0")
            object.__setattr__(self, name, v)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "inertia_scaled", "bandwidth": self.bandwidth, "damping_ratio": self.damping_ratio}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "InertiaScaledGains":
        check_keys(d, {"kind", "bandwidth", "damping_ratio"}, "")
        if d["kind"] != "inertia_scaled":
            raise ConfigError("kind", f"expected 'inertia_scaled', got {d['kind']!r}")
        return cls(bandwidth=d["bandwidth"], damping_ratio=d["damping_ratio"])


@dataclass(frozen=True, slots=True)
class NativeGains:
    """Drive the model with its own actuators and gains: nothing is replaced. Only an ``ExternalRobot`` takes it, and
    an ``ExternalRobot`` takes nothing else until re-actuation exists."""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "native"}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "NativeGains":
        check_keys(d, {"kind"}, "")
        if d["kind"] != "native":
            raise ConfigError("kind", f"expected 'native', got {d['kind']!r}")
        return cls()


Gains = FixedGains | InertiaScaledGains | NativeGains


def gains_from_dict(d: Mapping[str, Any]) -> Gains:
    if not isinstance(d, Mapping) or "kind" not in d:
        raise ConfigError("", "expected a mapping with a 'kind' key")
    kinds = {"fixed": FixedGains, "inertia_scaled": InertiaScaledGains, "native": NativeGains}
    if d["kind"] not in kinds:
        raise ConfigError("kind", f"unknown gains {d['kind']!r}; expected one of {sorted(kinds)}")
    return kinds[d["kind"]].from_dict(d)


@dataclass(frozen=True, slots=True)
class ControlConfig:
    mode: str
    gains: Gains
    action_scale: float | None

    def __post_init__(self):
        if self.mode not in CONTROL_MODES:
            raise ConfigError("mode", f"unknown mode {self.mode!r}; expected one of {list(CONTROL_MODES)}")
        if not isinstance(self.gains, (FixedGains, InertiaScaledGains, NativeGains)):
            raise ConfigError("gains", "expected FixedGains, InertiaScaledGains or NativeGains")
        if self.mode in _SCALED_MODES:
            if self.action_scale is None:
                raise ConfigError("action_scale", f"required for mode {self.mode!r}")
            scale = as_float(self.action_scale, "action_scale")
            if scale <= 0.0:
                raise ConfigError("action_scale", "must be > 0")
            object.__setattr__(self, "action_scale", scale)
        elif self.action_scale is not None:
            raise ConfigError("action_scale", f"must be None for mode {self.mode!r}")

    def __repr__(self) -> str:
        return "\n".join(["ControlConfig", *kv([("mode", self.mode), ("gains", self.gains), ("action_scale", self.action_scale)])])

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "gains": self.gains.to_dict(), "action_scale": self.action_scale}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ControlConfig":
        check_keys(d, {"mode", "gains", "action_scale"}, "")
        return cls(
            mode=d["mode"],
            gains=within("gains", gains_from_dict, d["gains"]),
            action_scale=d["action_scale"],
        )


@dataclass(frozen=True, slots=True)
class MultiControl:
    """The control of each member of a :class:`~robotenv.robot.MultiRobot`: one :class:`ControlConfig` per member name,
    in the order of the members. ``controls`` is a mapping ``{name: ControlConfig}`` (kept in order) or a sequence of
    ``(name, ControlConfig)`` pairs; it is stored as a tuple of pairs. A member's action block is its joints in its own
    mode, scaled by its own ``action_scale``. A single ``ControlConfig`` on a ``MultiRobot`` applies to every member."""

    controls: tuple[tuple[str, ControlConfig], ...]

    def __post_init__(self):
        raw = self.controls
        if isinstance(raw, Mapping):
            raw = tuple(raw.items())
        elif isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
            raise ConfigError("controls", "expected a mapping {name: ControlConfig} or a sequence of (name, ControlConfig) pairs")
        pairs = []
        for i, item in enumerate(raw):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ConfigError(f"controls[{i}]", "expected a (name, ControlConfig) pair")
            name, control = item
            if not isinstance(name, str) or not name.isidentifier():
                raise ConfigError(f"controls[{i}]", f"the name must be an identifier, got {name!r}")
            if not isinstance(control, ControlConfig):
                raise ConfigError(f"controls.{name}", f"expected a ControlConfig, got {type(control).__name__}")
            pairs.append((name, control))
        if len(pairs) < 2:
            raise ConfigError("controls", f"a MultiControl needs at least two controls, got {len(pairs)}")
        names = [n for n, _ in pairs]
        for i, n in enumerate(names):
            if n in names[:i]:
                raise ConfigError(f"controls[{i}]", f"duplicate member name {n!r}")
        object.__setattr__(self, "controls", tuple(pairs))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.controls)

    @property
    def modes(self) -> tuple[str, ...]:
        return tuple(c.mode for _, c in self.controls)

    def __getitem__(self, name: str) -> ControlConfig:
        for key, control in self.controls:
            if key == name:
                return control
        raise KeyError(f"no control for {name!r}; the members are {list(self.names)}")

    def __iter__(self):
        """The member names, in order (as a mapping iterates its keys)."""
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.controls)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def _oneline(self) -> str:
        def one(c: ControlConfig) -> str:
            scale = "" if c.action_scale is None else f", action_scale={c.action_scale}"
            return f"ControlConfig({c.mode!r}, {c.gains!r}{scale})"

        return "MultiControl(" + ", ".join(f"{n}={one(c)}" for n, c in self.controls) + ")"

    def __repr__(self) -> str:
        lines = ["MultiControl"]
        for name, control in self.controls:
            lines.append(f"  {name}:")
            lines += [f"    {line}" for line in repr(control).splitlines()[1:]]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "multi_control", "controls": [{"name": n, "control": c.to_dict()} for n, c in self.controls]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MultiControl:
        check_keys(d, {"controls"}, "", optional={"kind"})
        controls = d["controls"]
        if isinstance(controls, (str, bytes, Mapping)) or not hasattr(controls, "__iter__"):
            raise ConfigError("controls", "expected a list of {name, control}")
        pairs = []
        for i, c in enumerate(controls):
            check_keys(c, {"name", "control"}, f"controls[{i}]")
            pairs.append((c["name"], within(f"controls[{i}].control", ControlConfig.from_dict, c["control"])))
        return cls(controls=tuple(pairs))


def control_from_dict(d: Any) -> ControlConfig | MultiControl:
    """A ``ControlConfig``, or a ``MultiControl`` when the dict says ``"kind": "multi_control"`` (or has ``controls``)."""
    if not isinstance(d, Mapping):
        raise ConfigError("", f"expected a mapping, got {type(d).__name__}")
    if d.get("kind") == "multi_control" or ("controls" in d and "kind" not in d):
        return MultiControl.from_dict(d)
    if "kind" in d:
        raise ConfigError("kind", f"unknown control kind {d['kind']!r}; a ControlConfig has no kind, a MultiControl 'multi_control'")
    return ControlConfig.from_dict(d)
