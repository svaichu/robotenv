"""Where the robot base stands in a scene: a mount relative to the scene's mount frame. Numpy only.

The scene owns a *mount frame* (``TaskProvider.mount_frame(params)``, a world pose). A task adds only what differs
from it:

- :class:`Mount` for a fixed-base arm: ``offset``, a :class:`Pose` in the mount frame (identity: snapped exactly);
- :class:`MobileMount` for a robot with a floating base: ``spawn`` (x, y[, z]) in the mount frame and ``heading``
  (yaw, rad, about the frame's +z; 0 faces the frame's +x). ``z`` is added to the robot's own home base height.

- :class:`MultiMount` for a :class:`~robotenv.robot.MultiRobot`: one of the two above for each member, by name.

``world_mount`` is the only function that composes them: ``T_world_base = T_frame @ T_mount``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .._canon import as_float, as_vector, check_keys, within
from ..errors import ConfigError
from ..robot import ExternalRobot, MultiRobot, Pose

__all__ = [
    "MobileMount", "Mount", "MultiMount", "is_mobile", "mount_from_dict", "mount_in", "mount_pose", "primary_mount", "scene_frame",
    "snapped", "world_mount", "world_mounts",
]

_MIGRATION = (
    "mounts are relative to the scene's mount frame now: write Mount(offset=Pose(...)) for a fixed-base arm "
    "(Mount() snaps it onto the frame) or MobileMount(spawn=(x, y), heading=...) for a mobile robot"
)


@dataclass(frozen=True, slots=True)
class Mount:
    """A fixed-base robot: ``offset`` is the base relative to the scene's mount frame (identity: snapped exactly)."""

    offset: Pose = Pose.identity()

    def __post_init__(self):
        if not isinstance(self.offset, Pose):
            raise ConfigError("offset", "expected a Pose: the robot base in the scene's mount frame")

    def _short(self) -> str:
        return f"Mount({self.offset._short()})"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "mount", "offset": self.offset.to_dict()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Mount:
        check_keys(d, {"offset"}, "", optional={"kind"})
        return cls(offset=within("offset", Pose.from_dict, d["offset"]))


@dataclass(frozen=True, slots=True)
class MobileMount:
    """A robot with a floating base: it spawns at ``spawn`` (m, in the mount frame; ``z`` is added to the robot's own
    home base height, default 0) facing ``heading`` (rad, yaw about the frame's +z, 0 = the frame's +x)."""

    spawn: tuple[float, ...] = (0.0, 0.0, 0.0)
    heading: float = 0.0

    def __post_init__(self):
        spawn = self.spawn
        if isinstance(spawn, (str, bytes)) or not hasattr(spawn, "__len__") or len(spawn) not in (2, 3):
            raise ConfigError("spawn", "expected (x, y) or (x, y, z) in metres")
        spawn = as_vector(spawn, len(spawn), "spawn")
        object.__setattr__(self, "spawn", spawn if len(spawn) == 3 else (*spawn, 0.0))
        object.__setattr__(self, "heading", as_float(self.heading, "heading"))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "mobile_mount", "spawn": list(self.spawn), "heading": self.heading}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MobileMount:
        check_keys(d, {"spawn", "heading"}, "", optional={"kind"})
        return cls(spawn=d["spawn"], heading=d["heading"])


@dataclass(frozen=True, slots=True)
class MultiMount:
    """The mounts of a :class:`~robotenv.robot.MultiRobot`: one :class:`Mount` or :class:`MobileMount` per member name.
    ``mounts`` is a mapping ``{name: mount}`` (kept in order) or a sequence of ``(name, mount)`` pairs; it is stored as a
    tuple of pairs. The first member is the *primary* one: target regions and ``world_mount(cfg)`` follow it."""

    mounts: tuple[tuple[str, Mount | MobileMount], ...]

    def __post_init__(self):
        raw = self.mounts
        if isinstance(raw, Mapping):
            raw = tuple(raw.items())
        elif isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
            raise ConfigError("mounts", "expected a mapping {name: mount} or a sequence of (name, mount) pairs")
        pairs = []
        for i, item in enumerate(raw):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ConfigError(f"mounts[{i}]", "expected a (name, mount) pair")
            name, mount = item
            if not isinstance(name, str) or not name.isidentifier():
                raise ConfigError(f"mounts[{i}]", f"the name must be an identifier, got {name!r}")
            if isinstance(mount, MultiMount):
                raise ConfigError(f"mounts.{name}", "a MultiMount cannot contain a MultiMount")
            check_mount(mount, f"mounts.{name}")
            pairs.append((name, mount))
        if len(pairs) < 2:
            raise ConfigError("mounts", f"a MultiMount needs at least two mounts, got {len(pairs)}")
        names = [n for n, _ in pairs]
        for i, n in enumerate(names):
            if n in names[:i]:
                raise ConfigError(f"mounts[{i}]", f"duplicate member name {n!r}")
        object.__setattr__(self, "mounts", tuple(pairs))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.mounts)

    def __getitem__(self, name: str) -> Mount | MobileMount:
        for key, mount in self.mounts:
            if key == name:
                return mount
        raise KeyError(f"no mount for {name!r}; the members are {list(self.names)}")

    def __iter__(self):
        """The member names, in order (as a mapping iterates its keys)."""
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.mounts)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __repr__(self) -> str:
        return "MultiMount({" + ", ".join(f"{n!r}: {m!r}" for n, m in self.mounts) + "})"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "multi_mount", "mounts": [{"name": n, "mount": m.to_dict()} for n, m in self.mounts]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MultiMount:
        check_keys(d, {"mounts"}, "", optional={"kind"})
        mounts = d["mounts"]
        if isinstance(mounts, (str, bytes, Mapping)) or not hasattr(mounts, "__iter__"):
            raise ConfigError("mounts", "expected a list of {name, mount}")
        pairs = []
        for i, m in enumerate(mounts):
            check_keys(m, {"name", "mount"}, f"mounts[{i}]")
            sub = m["mount"]
            if isinstance(sub, Mapping) and sub.get("kind") == "multi_mount":
                raise ConfigError(f"mounts[{i}].mount", "a MultiMount cannot contain a MultiMount")
            pairs.append((m["name"], within(f"mounts[{i}].mount", mount_from_dict, sub)))
        return cls(mounts=tuple(pairs))


def mount_from_dict(d: Any) -> Mount | MobileMount | MultiMount:
    """Inverse of ``to_dict``. The old absolute form (``pos`` / ``quat``) is an error that shows the replacement."""
    if isinstance(d, Pose) or (isinstance(d, Mapping) and ({"pos", "quat"} & set(d))):
        raise ConfigError("", f"an absolute pose is no longer a mount: {_MIGRATION}")
    if not isinstance(d, Mapping):
        raise ConfigError("", f"expected a mapping, got {type(d).__name__}")
    kind = d.get("kind", "mount" if "offset" in d else "multi_mount" if "mounts" in d else None)
    if kind == "mount":
        return Mount.from_dict(d)
    if kind == "mobile_mount":
        return MobileMount.from_dict(d)
    if kind == "multi_mount":
        return MultiMount.from_dict(d)
    raise ConfigError("kind", f"unknown mount kind {kind!r}; expected 'mount', 'mobile_mount' or 'multi_mount'")


def check_mount(mount: Any, path: str = "mount", allow_multi: bool = False) -> None:
    """Raise a ``ConfigError`` unless ``mount`` is a :class:`Mount` or a :class:`MobileMount` (or, with ``allow_multi``, a
    :class:`MultiMount`)."""
    if isinstance(mount, Pose):
        raise ConfigError(path, f"got a Pose: {_MIGRATION}")
    kinds = (Mount, MobileMount, MultiMount) if allow_multi else (Mount, MobileMount)
    if not isinstance(mount, kinds):
        names = ", ".join(k.__name__ for k in kinds[:-1]) + f" or {kinds[-1].__name__}"
        raise ConfigError(path, f"expected {names}, got {type(mount).__name__}")


def is_mobile(robot: Any) -> bool:
    """Whether ``robot`` has a floating base (a model with a free joint, ``home_root`` set). A planar base built from
    slide joints is part of the model's own joints and is not detected."""
    return isinstance(robot, ExternalRobot) and robot.home_root is not None


def snapped(robot: Any) -> Mount | MobileMount | MultiMount:
    """The mount that snaps ``robot`` onto the scene's mount frame: ``Mount()`` for a fixed-base robot,
    ``MobileMount()`` (spawn at the frame, heading 0) for a floating-base one, and for a ``MultiRobot`` a ``MultiMount``
    that snaps every member there (move a member with its own mount; two snapped members overlap)."""
    if isinstance(robot, MultiRobot):
        return MultiMount(tuple((name, snapped(r)) for name, r in robot.members))
    return MobileMount() if is_mobile(robot) else Mount()


def check_mount_fits_robot(mount: Mount | MobileMount | MultiMount, robot: Any) -> None:
    """A fixed-base robot takes a :class:`Mount`, a floating-base one a :class:`MobileMount`; a ``MultiRobot`` takes a
    :class:`MultiMount` with one fitting mount for each member, under the same names."""
    if isinstance(robot, MultiRobot):
        if not isinstance(mount, MultiMount):
            raise ConfigError(
                "task.mount",
                f"a MultiRobot needs a MultiMount with one mount for each of {list(robot.names)}, got {type(mount).__name__}",
            )
        missing = [n for n in robot.names if n not in mount.names]
        extra = [n for n in mount.names if n not in robot.names]
        if missing or extra:
            raise ConfigError(
                "task.mount", f"the mounts must name the members {list(robot.names)}: missing {missing}, unknown {extra}"
            )
        if mount.names != robot.names:  # the first is the primary member, and the order is hashed: one way to write it
            raise ConfigError(
                "task.mount", f"list the mounts in the order of the members, {list(robot.names)}; got {list(mount.names)}"
            )
        for name, member in robot.members:
            try:
                check_mount_fits_robot(mount[name], member)
            except ConfigError as e:
                raise ConfigError(f"task.mount.{name}", e.reason) from None
        return
    if isinstance(mount, MultiMount):
        raise ConfigError("task.mount", "a MultiMount is for a MultiRobot; one robot takes a Mount or a MobileMount")
    if is_mobile(robot) and isinstance(mount, Mount):
        raise ConfigError(
            "task.mount", f"robot {robot.name!r} has a floating base: use MobileMount(spawn=(x, y), heading=...)"
        )
    if not is_mobile(robot) and isinstance(mount, MobileMount):
        raise ConfigError("task.mount", "MobileMount is for a robot with a floating base; a fixed-base robot takes Mount(offset=...)")


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _qrot(q, v):
    w, x, y, z = q
    t = (2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0]))
    return (
        v[0] + w * t[0] + (y * t[2] - z * t[1]),
        v[1] + w * t[1] + (z * t[0] - x * t[2]),
        v[2] + w * t[2] + (x * t[1] - y * t[0]),
    )


def compose(a: Pose, b: Pose) -> Pose:
    """``a @ b``: the pose ``b`` expressed in the frame ``a``, as a world pose."""
    p = _qrot(a.quat, b.pos)
    return Pose(tuple(a.pos[i] + p[i] for i in range(3)), _qmul(a.quat, b.quat))


def primary_mount(mount: Mount | MobileMount | MultiMount) -> Mount | MobileMount:
    """The mount itself, or the first member's mount of a :class:`MultiMount`."""
    return mount.mounts[0][1] if isinstance(mount, MultiMount) else mount


def mount_pose(mount: Mount | MobileMount) -> Pose:
    """The mount as a pose in the scene's mount frame. A ``MultiMount`` has one pose per member: pick one first
    (``mount[name]``, or ``primary_mount(mount)``)."""
    if isinstance(mount, MultiMount):
        raise TypeError(f"a MultiMount has one pose per member {list(mount.names)}: pass mount[name] or primary_mount(mount)")
    if isinstance(mount, Mount):
        return mount.offset
    h = 0.5 * mount.heading
    return Pose(mount.spawn, (math.cos(h), 0.0, 0.0, math.sin(h)))


def scene_frame(cfg: Any) -> Pose:
    """The scene's mount frame, as the task provider names it (a world pose). ``cfg`` is an ``EnvConfig`` or a ``TaskConfig``."""
    from .providers import get_task_provider

    task = getattr(cfg, "task", cfg)
    return get_task_provider(task.params.provider).mount_frame(task.params)


def mount_in(frame: Pose, mount: Mount | MobileMount) -> Pose:
    """The robot base in the world, given the mount frame (the one the engine read from the model, or the provider's)."""
    return compose(frame, mount_pose(mount))


def world_mount(cfg: Any) -> Pose:
    """The robot base in the world: the scene's mount frame composed with the mount (the primary member's for a
    ``MultiRobot``; ``world_mounts`` gives every member). ``cfg`` is an ``EnvConfig`` or a ``TaskConfig``. This is the
    config-side pose (what ``viz`` and the kinematics oracle use); the simulator reads the frame from the model's marker and checks that it agrees (``simulators.mujoco.mount``)."""
    return mount_in(scene_frame(cfg), primary_mount(getattr(cfg, "task", cfg).mount))


def world_mounts(cfg: Any) -> dict[str, Pose]:
    """The base of every member of a ``MultiRobot`` in the world, by name, in member order. ``cfg`` is an ``EnvConfig``."""
    robot, mount = cfg.robot, cfg.task.mount
    if not isinstance(robot, MultiRobot):
        raise TypeError(f"world_mounts() needs a MultiRobot config, got {type(robot).__name__}: use world_mount()")
    frame = scene_frame(cfg)
    return {name: mount_in(frame, mount[name]) for name in robot.names}
