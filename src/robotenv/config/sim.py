"""Simulation settings, including the options of the chosen simulator. Nothing here has a default value.

``SimConfig.simulator`` names the simulator (a physics engine, for example ``"mujoco"``), never a source of tasks;
tasks come from task providers (``config.providers``). ``SimConfig.options`` holds the settings that exist for that
simulator only, as an instance of the options class registered for its name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Any, Mapping

from .._canon import as_bool, as_float, as_int, as_str, check_keys, within
from .._pretty import kv
from ..errors import ConfigError

INTEGRATORS = ("euler", "implicit", "implicitfast", "rk4")
_DEVICE = re.compile(r"cpu|cuda:\d+")


def check_self_collision(value: Any) -> bool | tuple[tuple[str, bool], ...]:
    """``self_collision`` as stored: a bool, or (for a ``MultiRobot``) ``{member name: bool}`` as a tuple of pairs."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        value = tuple(value.items())
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ConfigError("self_collision", "expected a bool, or {member name: bool} for a MultiRobot")
    pairs = []
    for i, item in enumerate(value):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ConfigError(f"self_collision[{i}]", "expected a (member name, bool) pair")
        name, on = item
        if not isinstance(name, str) or not name.isidentifier():
            raise ConfigError(f"self_collision[{i}]", f"the name must be a member name, got {name!r}")
        if name in (n for n, _ in pairs):
            raise ConfigError(f"self_collision[{i}]", f"duplicate member name {name!r}")
        pairs.append((name, as_bool(on, f"self_collision.{name}")))
    if not pairs:
        raise ConfigError("self_collision", "an empty mapping: give a bool, or name at least one member")
    return tuple(pairs)


@dataclass(frozen=True, slots=True)
class MujocoOptions:
    """``self_collision``: whether a robot's parts collide with each other. A bool applies to every ``ParametricArm``; an
    ``ExternalRobot`` keeps the collision filter of its own model. For a ``MultiRobot`` it may instead name members,
    ``{"arm": True}``: a named member is set (an external one too, which then drops its model's own filter), an unnamed one
    keeps its default (off for an arm, the model's own for an external robot). ``member_collision``: whether the members
    of a ``MultiRobot`` collide with each other (default on; only for a ``MultiRobot``)."""

    self_collision: bool | tuple[tuple[str, bool], ...]
    member_collision: bool = True

    def __post_init__(self):
        object.__setattr__(self, "self_collision", check_self_collision(self.self_collision))
        as_bool(self.member_collision, "member_collision")

    @property
    def self_collision_by_member(self) -> dict[str, bool]:
        """The members named in ``self_collision`` (empty when it is a bool)."""
        return {} if isinstance(self.self_collision, bool) else dict(self.self_collision)

    @classmethod
    def default(cls) -> "MujocoOptions":
        """The options ``BaseEnvConfig`` uses (an optional hook of every options class)."""
        return cls(self_collision=False)

    def to_dict(self) -> dict[str, Any]:
        sc = self.self_collision
        d: dict[str, Any] = {"self_collision": sc if isinstance(sc, bool) else dict(sc)}
        if not self.member_collision:  # written only when off: the hash of every config without it is unchanged
            d["member_collision"] = False
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MujocoOptions":
        check_keys(d, {"self_collision"}, "", optional={"member_collision"})
        return cls(**d)


@dataclass(frozen=True, slots=True)
class WarpOptions:
    """Settings of the MuJoCo Warp (GPU) simulator. Capacities are per world, so ``num_envs`` can change freely."""

    njmax: int  # constraint rows allocated per world; no world may exceed it
    nconmax: int  # contacts allocated per world; the simulation allocates nconmax * num_envs
    cuda_graph: bool  # capture the physics sub-steps of one policy step in a CUDA graph

    def __post_init__(self):
        for name in ("njmax", "nconmax"):
            value = as_int(getattr(self, name), name)
            if value < 1:
                raise ConfigError(name, "must be >= 1")
            object.__setattr__(self, name, value)
        as_bool(self.cuda_graph, "cuda_graph")

    @classmethod
    def default(cls) -> "WarpOptions":
        # Plain choices from benchmarks/bench_warp.py (the task counts are in docs/configs/sim.md): the largest counts per world
        # over a random-policy rollout of a table-top scene with one or two objects were 32 to 52 constraint rows and 8 to 13
        # contacts, so 128 / 32 leaves about 2.5x headroom; scenes with many contacts need larger options. Counts do not
        # depend on the device. The CUDA graph is on: it replays the physics sub-steps of a step as one launch, which was 12 to 13 times
        # faster per step than stepping kernel by kernel in the Lift sweep of benchmarks/bench_warp.py (CUDA only; resets are not captured).
        return cls(njmax=128, nconmax=32, cuda_graph=True)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WarpOptions":
        check_keys(d, {f.name for f in fields(cls)}, "")
        return cls(**d)


# One typed options class per simulator name. Simulators outside this package may register theirs.
SIMULATOR_OPTIONS: dict[str, type] = {"mujoco": MujocoOptions, "warp": WarpOptions}


def register_simulator_options(simulator: str, cls: type) -> None:
    """Declare the options class of a simulator. It needs ``to_dict`` and ``from_dict``, and may have a ``default()``
    classmethod: ``BaseEnvConfig.sim(simulator=...)`` uses it to reset the options when the simulator changes."""
    SIMULATOR_OPTIONS[simulator] = cls


def _options_class(simulator: str) -> type:
    cls = SIMULATOR_OPTIONS.get(simulator)
    if cls is None:
        raise ConfigError(
            "simulator", f"no options registered for simulator {simulator!r}; known: {sorted(SIMULATOR_OPTIONS)}"
        )
    return cls


@dataclass(frozen=True, slots=True)
class SimConfig:
    simulator: str
    num_envs: int
    device: str
    dt: float
    integrator: str
    control_freq: float
    seed: int
    scene: str
    options: Any

    def __post_init__(self):
        as_str(self.simulator, "simulator")
        as_str(self.scene, "scene")
        n = as_int(self.num_envs, "num_envs")
        if n < 1:
            raise ConfigError("num_envs", "must be >= 1")
        object.__setattr__(self, "num_envs", n)
        if not isinstance(self.device, str) or not _DEVICE.fullmatch(self.device):
            raise ConfigError("device", f"must be 'cpu' or 'cuda:N', got {self.device!r}")
        if self.integrator not in INTEGRATORS:
            raise ConfigError("integrator", f"unknown {self.integrator!r}; expected one of {list(INTEGRATORS)}")
        dt = as_float(self.dt, "dt")
        if dt <= 0.0:
            raise ConfigError("dt", "must be > 0")
        object.__setattr__(self, "dt", dt)
        freq = as_float(self.control_freq, "control_freq")
        if freq <= 0.0:
            raise ConfigError("control_freq", "must be > 0")
        object.__setattr__(self, "control_freq", freq)
        substeps = 1.0 / (freq * dt)
        if substeps < 1.0 - 1e-9 or abs(substeps - round(substeps)) > 1e-9:
            raise ConfigError(
                "control_freq",
                f"1 / (control_freq * dt) must be a positive integer, got {substeps:.9g} "
                f"(control_freq={freq}, dt={dt})",
            )
        object.__setattr__(self, "seed", as_int(self.seed, "seed"))
        options_cls = _options_class(self.simulator)
        if not isinstance(self.options, options_cls):
            raise ConfigError("options", f"simulator {self.simulator!r} requires {options_cls.__name__}")

    @property
    def n_substeps(self) -> int:
        return round(1.0 / (self.control_freq * self.dt))

    def __repr__(self) -> str:
        rows = [
            ("num_envs", self.num_envs), ("device", self.device), ("dt", self.dt), ("integrator", self.integrator),
            ("control_freq", self.control_freq), ("n_substeps", self.n_substeps), ("seed", self.seed),
            ("scene", self.scene), ("options", self.options),
        ]
        return "\n".join([f"SimConfig  {self.simulator}", *kv(rows)])

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "options"}
        d["options"] = self.options.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SimConfig":
        check_keys(d, {f.name for f in fields(cls)}, "")
        options_cls = _options_class(as_str(d["simulator"], "simulator"))
        rest = {k: v for k, v in d.items() if k != "options"}
        return cls(**rest, options=within("options", options_cls.from_dict, d["options"]))
