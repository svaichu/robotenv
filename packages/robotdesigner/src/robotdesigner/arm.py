"""Robot embodiments as frozen, validated, hashable data. No simulator is imported here."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from ._canon import (
    HASH_DISPLAY_LENGTH,
    as_float,
    as_vector,
    canonical_json,
    check_keys,
    sha256_hex,
    within,
)
from ._pretty import kv, num, table
from .camera import CameraMount, cameras_from_dict, check_cameras
from .errors import ConfigError
from .gripper import TwoFingerGripper
from .pose import Pose, _normalize_quat

SUPPORTED_SCHEMA_VERSIONS = frozenset({1})


@dataclass(frozen=True, slots=True)
class Capsule:
    """Capsule running from the link origin to ``tip_offset``."""

    radius: float

    def __post_init__(self):
        r = as_float(self.radius, "radius")
        if r <= 0.0:
            raise ConfigError("radius", "must be > 0")
        object.__setattr__(self, "radius", r)

    def _short(self) -> str:
        return f"capsule r={num(self.radius)}"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "capsule", "radius": self.radius}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Capsule":
        check_keys(d, {"kind", "radius"}, "")
        if d["kind"] != "capsule":
            raise ConfigError("kind", f"unsupported geometry {d['kind']!r}")
        return cls(radius=d["radius"])


@dataclass(frozen=True, slots=True)
class JointSpec:
    """Hinge joint. ``axis`` is in the joint frame; ``range`` is ``None`` (unlimited) or ``(lo, hi)`` in rad."""

    axis: tuple[float, float, float]
    range: tuple[float, float] | None
    damping: float
    armature: float
    frictionloss: float
    effort_limit: float

    def __post_init__(self):
        axis = as_vector(self.axis, 3, "axis")
        norm = math.sqrt(sum(c * c for c in axis))
        if norm == 0.0:
            raise ConfigError("axis", "must be non-zero")
        object.__setattr__(self, "axis", tuple(c / norm for c in axis))

        if self.range is not None:
            lo, hi = as_vector(self.range, 2, "range")
            if not lo < hi:
                raise ConfigError("range", "lo must be < hi")
            object.__setattr__(self, "range", (lo, hi))

        for name in ("damping", "armature", "frictionloss"):
            v = as_float(getattr(self, name), name)
            if v < 0.0:
                raise ConfigError(name, "must be >= 0")
            object.__setattr__(self, name, v)
        effort = as_float(self.effort_limit, "effort_limit")
        if effort <= 0.0:
            raise ConfigError("effort_limit", "must be > 0")
        object.__setattr__(self, "effort_limit", effort)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": list(self.axis),
            "range": None if self.range is None else list(self.range),
            "damping": self.damping,
            "armature": self.armature,
            "frictionloss": self.frictionloss,
            "effort_limit": self.effort_limit,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "JointSpec":
        check_keys(d, {"axis", "range", "damping", "armature", "frictionloss", "effort_limit"}, "")
        return cls(**{k: d[k] for k in d})


@dataclass(frozen=True, slots=True)
class LinkSpec:
    """A rigid link.

    ``joint_frame`` is the pose of the joint frame relative to the previous link's end frame (the
    base frame for the first segment). ``tip_offset`` is the position of the link's end frame in the
    link frame; the end frame has the link frame's orientation. ``inertia`` is ``None`` (derived from
    geometry and mass) or the three principal moments about the centre of mass.
    """

    joint_frame: Pose
    tip_offset: tuple[float, float, float]
    mass: float
    geometry: Capsule
    inertia: tuple[float, float, float] | None

    def __post_init__(self):
        if not isinstance(self.joint_frame, Pose):
            raise ConfigError("joint_frame", "expected a Pose")
        object.__setattr__(self, "tip_offset", as_vector(self.tip_offset, 3, "tip_offset"))
        m = as_float(self.mass, "mass")
        if m <= 0.0:
            raise ConfigError("mass", "must be > 0")
        object.__setattr__(self, "mass", m)
        if not isinstance(self.geometry, Capsule):
            raise ConfigError("geometry", "expected a Capsule")
        if self.inertia is not None:
            inertia = as_vector(self.inertia, 3, "inertia")
            if any(v <= 0.0 for v in inertia):
                raise ConfigError("inertia", "principal moments must be > 0")
            object.__setattr__(self, "inertia", inertia)

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint_frame": self.joint_frame.to_dict(),
            "tip_offset": list(self.tip_offset),
            "mass": self.mass,
            "geometry": self.geometry.to_dict(),
            "inertia": None if self.inertia is None else list(self.inertia),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LinkSpec":
        check_keys(d, {"joint_frame", "tip_offset", "mass", "geometry", "inertia"}, "")
        return cls(
            joint_frame=within("joint_frame", Pose.from_dict, d["joint_frame"]),
            tip_offset=d["tip_offset"],
            mass=d["mass"],
            geometry=within("geometry", Capsule.from_dict, d["geometry"]),
            inertia=d["inertia"],
        )


@dataclass(frozen=True, slots=True)
class Segment:
    joint: JointSpec
    link: LinkSpec

    def __post_init__(self):
        if not isinstance(self.joint, JointSpec):
            raise ConfigError("joint", "expected a JointSpec")
        if not isinstance(self.link, LinkSpec):
            raise ConfigError("link", "expected a LinkSpec")

    def to_dict(self) -> dict[str, Any]:
        return {"joint": self.joint.to_dict(), "link": self.link.to_dict()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Segment":
        check_keys(d, {"joint", "link"}, "")
        return cls(
            joint=within("joint", JointSpec.from_dict, d["joint"]),
            link=within("link", LinkSpec.from_dict, d["link"]),
        )


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A gripper mounted on the end effector.

    Part of the robot's identity: it is stored and hashed. The MuJoCo simulator does not build a gripper, so it has no
    effect on the simulation yet.
    """

    gripper: str
    mount_pos: tuple[float, float, float]
    mount_quat: tuple[float, float, float, float]

    def __post_init__(self):
        if not isinstance(self.gripper, str) or not self.gripper:
            raise ConfigError("gripper", "must be a non-empty string")
        object.__setattr__(self, "mount_pos", as_vector(self.mount_pos, 3, "mount_pos"))
        quat = as_vector(self.mount_quat, 4, "mount_quat")
        object.__setattr__(self, "mount_quat", _normalize_quat(quat, "mount_quat"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "gripper": self.gripper,
            "mount_pos": list(self.mount_pos),
            "mount_quat": list(self.mount_quat),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ToolSpec":
        check_keys(d, {"gripper", "mount_pos", "mount_quat"}, "")
        return cls(**{k: d[k] for k in d})


@dataclass(frozen=True, slots=True)
class ParametricArm:
    """A serial chain of hinge joints and capsule links on a fixed base.

    The MuJoCo simulator names the elements ``base``, ``link_{i}`` and ``joint_{i}``; the end effector is the ``ee``
    site.
    ``gripper`` is a parametric two-finger gripper mounted on the end effector (built by the MuJoCo simulator, adds one
    action dimension); ``tool`` is a named gripper that the simulator ignores. At most one of them is set.
    ``cameras`` are :class:`CameraMount` s fixed to ``base``, ``ee`` or ``link_{i}``; the MuJoCo simulator adds them to the
    model under their own names. ``label`` is metadata and does not enter the hash.
    """

    schema_version: int
    segments: tuple[Segment, ...]
    home_qpos: tuple[float, ...]
    end_effector: Pose
    tool: ToolSpec | None
    label: str = ""
    gripper: TwoFingerGripper | None = None
    cameras: tuple[CameraMount, ...] = ()

    def __post_init__(self):
        if isinstance(self.schema_version, bool) or self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ConfigError(
                "schema_version",
                f"unsupported {self.schema_version!r}; supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}",
            )
        segments = tuple(self.segments)
        if len(segments) < 1:
            raise ConfigError("segments", "need at least one segment (n >= 1)")
        for i, s in enumerate(segments):
            if not isinstance(s, Segment):
                raise ConfigError(f"segments[{i}]", "expected a Segment")
        object.__setattr__(self, "segments", segments)

        for name in ("end_effector",):
            if not isinstance(getattr(self, name), Pose):
                raise ConfigError(name, "expected a Pose")
        if self.tool is not None and not isinstance(self.tool, ToolSpec):
            raise ConfigError("tool", "expected a ToolSpec or None")
        if self.gripper is not None and not isinstance(self.gripper, TwoFingerGripper):
            raise ConfigError("gripper", "expected a TwoFingerGripper or None")
        if self.gripper is not None and self.tool is not None:
            raise ConfigError("gripper", "give a gripper or a tool, not both")

        cameras = check_cameras(self.cameras)
        for i, c in enumerate(cameras):
            ok = c.parent in ("base", "ee") or any(c.parent == f"link_{k}" for k in range(len(segments)))
            if not ok:
                raise ConfigError(
                    f"cameras[{i}].parent",
                    f"{c.parent!r} is not a frame of this arm; use 'base', 'ee' or 'link_0' to 'link_{len(segments) - 1}'",
                )
        object.__setattr__(self, "cameras", cameras)

        home = as_vector(self.home_qpos, len(segments), "home_qpos")
        for i, (q, s) in enumerate(zip(home, segments)):
            rng = s.joint.range
            if rng is not None and not rng[0] <= q <= rng[1]:
                raise ConfigError(f"home_qpos[{i}]", f"{q} is outside the joint range {list(rng)}")
        object.__setattr__(self, "home_qpos", home)

        if not isinstance(self.label, str):
            raise ConfigError("label", "must be a string")

    @property
    def n(self) -> int:
        return len(self.segments)

    # --- printing ------------------------------------------------------------------

    def _oneline(self) -> str:
        label = f", label={self.label!r}" if self.label else ""
        return f"ParametricArm(n={self.n}, hash={self.config_hash}{label})"

    def __repr__(self) -> str:
        """The arm as a header, one table row per joint and, below it, the parts that are set. Empty columns and
        unset parts are left out (see ``robotdesigner._pretty``)."""
        head = f"ParametricArm  n={self.n}  hash={self.config_hash}" + (f"  label={self.label}" if self.label else "")
        identity = Pose.identity()
        rows = [
            [
                i, s.joint.axis, s.joint.range, s.joint.damping, s.joint.armature, s.joint.frictionloss,
                s.joint.effort_limit, s.link.tip_offset, s.link.mass, s.link.geometry,
                None if s.link.joint_frame == identity else s.link.joint_frame, s.link.inertia, self.home_qpos[i],
            ]
            for i, s in enumerate(self.segments)
        ]
        headers = [
            "joint", "axis", "range", "damping", "armature", "frictionloss", "effort_limit", "tip_offset", "mass",
            "geometry", "joint_frame", "inertia", "home_q",
        ]
        extras = kv([
            ("end_effector", None if self.end_effector == identity else self.end_effector),
            ("tool", self.tool),
            ("gripper", self.gripper),
            ("cameras", list(self.cameras) or None),
        ])
        return "\n".join([head, *table(headers, rows), *extras])

    # --- serialization and hashing -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d = {
            "kind": "parametric_arm",
            "schema_version": self.schema_version,
            "segments": [s.to_dict() for s in self.segments],
            "home_qpos": list(self.home_qpos),
            "end_effector": self.end_effector.to_dict(),
            "tool": None if self.tool is None else self.tool.to_dict(),
            "label": self.label,
        }
        if self.gripper is not None:  # absent when None, so the hash of an arm without a gripper is unchanged
            d["gripper"] = self.gripper.to_dict()
        if self.cameras:  # likewise absent when empty
            d["cameras"] = [c.to_dict() for c in self.cameras]
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ParametricArm":
        check_keys(
            d,
            {"kind", "schema_version", "segments", "home_qpos", "end_effector", "tool"},
            "",
            optional={"label", "gripper", "cameras"},
        )
        if d["kind"] != "parametric_arm":
            raise ConfigError("kind", f"expected 'parametric_arm', got {d['kind']!r}")
        segs = d["segments"]
        if isinstance(segs, (str, bytes)) or not hasattr(segs, "__iter__"):
            raise ConfigError("segments", "expected a sequence")
        tool = d["tool"]
        gripper = d.get("gripper")
        return cls(
            schema_version=d["schema_version"],
            segments=tuple(within(f"segments[{i}]", Segment.from_dict, s) for i, s in enumerate(segs)),
            home_qpos=d["home_qpos"],
            end_effector=within("end_effector", Pose.from_dict, d["end_effector"]),
            tool=None if tool is None else within("tool", ToolSpec.from_dict, tool),
            label=d.get("label", ""),
            gripper=None if gripper is None else within("gripper", TwoFingerGripper.from_dict, gripper),
            cameras=cameras_from_dict(d.get("cameras", ())),
        )

    def hash_dict(self) -> dict[str, Any]:
        """The dict that is hashed: everything except the label."""
        d = self.to_dict()
        del d["label"]
        return d

    def canonical_json(self) -> str:
        return canonical_json(self.hash_dict())

    @property
    def full_hash(self) -> str:
        return sha256_hex(self.canonical_json())

    @property
    def config_hash(self) -> str:
        return self.full_hash[:HASH_DISPLAY_LENGTH]
