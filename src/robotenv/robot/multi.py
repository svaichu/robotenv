"""Several robots in one environment: ``MultiRobot``. Numpy only.

A ``MultiRobot`` is an ordered set of *named* members, each a :class:`ParametricArm` or an :class:`ExternalRobot`, for
example a mobile robot and a stationary arm. It is data like its members: frozen, validated, hashable, and without a pose.
Where each member stands is ``TaskConfig.mount`` (a :class:`~robotenv.config.mount.MultiMount`, one mount per name).

The order of the members is part of the identity: it is the order of the concatenated joints (``n`` is their sum), so
``control.gains`` given per joint reads member by member, and it is the order of the hash.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from robotdesigner import ParametricArm

from .._canon import HASH_DISPLAY_LENGTH, canonical_json, check_keys, sha256_hex, within
from .._pretty import indent, oneline
from ..errors import ConfigError
from .external import ExternalRobot

__all__ = ["MEMBER_KINDS", "MultiRobot", "member_from_dict"]

MEMBER_KINDS = {"parametric_arm": ParametricArm, "external_robot": ExternalRobot}
MEMBER_TYPES = (ParametricArm, ExternalRobot)


def member_from_dict(d: Mapping[str, Any]) -> ParametricArm | ExternalRobot:
    """A member robot from its dict. A ``multi_robot`` is not a member: they do not nest."""
    if not isinstance(d, Mapping):
        raise ConfigError("", f"expected a mapping, got {type(d).__name__}")
    kind = d.get("kind")
    if kind == "multi_robot":
        raise ConfigError("kind", "a MultiRobot cannot contain a MultiRobot: list the members in one MultiRobot")
    if kind not in MEMBER_KINDS:
        raise ConfigError("kind", f"unknown robot kind {kind!r}; expected one of {sorted(MEMBER_KINDS)}")
    return MEMBER_KINDS[kind].from_dict(d)


def _pairs(members: Any) -> tuple[tuple[str, Any], ...]:
    if isinstance(members, Mapping):
        return tuple(members.items())
    if isinstance(members, (str, bytes)) or not hasattr(members, "__iter__"):
        raise ConfigError("members", "expected a mapping {name: robot} or a sequence of (name, robot) pairs")
    out = []
    for i, item in enumerate(members):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ConfigError(f"members[{i}]", "expected a (name, robot) pair")
        out.append((item[0], item[1]))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class MultiRobot:
    """Two or more robots acting in one scene. ``members`` is a mapping ``{name: robot}`` (kept in order) or a sequence of
    ``(name, robot)`` pairs; it is stored as a tuple of pairs. A name is an identifier: the engine uses it as the prefix of
    the member's bodies, joints and actuators. ``label`` is metadata and does not enter the hash."""

    members: tuple[tuple[str, ParametricArm | ExternalRobot], ...]
    label: str = ""

    def __post_init__(self):
        pairs = _pairs(self.members)
        if len(pairs) < 2:
            raise ConfigError("members", f"a MultiRobot needs at least two robots, got {len(pairs)}: use the robot itself for one")
        seen: set[str] = set()
        for i, (name, robot) in enumerate(pairs):
            if not isinstance(name, str) or not name.isidentifier():
                raise ConfigError(f"members[{i}]", f"the name must be an identifier (letters, digits, '_'), got {name!r}")
            if name in seen:
                raise ConfigError(f"members[{i}]", f"duplicate member name {name!r}")
            seen.add(name)
            if isinstance(robot, MultiRobot):
                raise ConfigError(f"members.{name}", "a MultiRobot cannot contain a MultiRobot: list the members in one MultiRobot")
            if not isinstance(robot, MEMBER_TYPES):
                raise ConfigError(f"members.{name}", f"expected a ParametricArm or an ExternalRobot, got {type(robot).__name__}")
        object.__setattr__(self, "members", pairs)
        if not isinstance(self.label, str):
            raise ConfigError("label", "must be a string")

    # --- access ----------------------------------------------------------------------

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.members)

    @property
    def robots(self) -> tuple[ParametricArm | ExternalRobot, ...]:
        return tuple(robot for _, robot in self.members)

    @property
    def n(self) -> int:
        """The number of driven joints of all members together."""
        return sum(r.n for r in self.robots)

    @property
    def joint_slices(self) -> dict[str, slice]:
        """Where each member's joints sit in the concatenated joint vector."""
        out, start = {}, 0
        for name, robot in self.members:
            out[name] = slice(start, start + robot.n)
            start += robot.n
        return out

    def __getitem__(self, name: str) -> ParametricArm | ExternalRobot:
        for key, robot in self.members:
            if key == name:
                return robot
        raise KeyError(f"no member {name!r}; the members are {list(self.names)}")

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __iter__(self):
        """The member names, in order (as a mapping iterates its keys)."""
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.members)

    # --- printing --------------------------------------------------------------------

    def _oneline(self) -> str:
        """One line for a table row (``BaseEnvConfig.explain()``): each member's own one-line form."""
        label = f", label={self.label!r}" if self.label else ""
        body = ", ".join(f"{name}={oneline(robot)}" for name, robot in self.members)
        return f"MultiRobot({body}, n={self.n}, hash={self.config_hash}{label})"

    def __repr__(self) -> str:
        head = f"MultiRobot  n={self.n}  hash={self.config_hash}" + (f"  label={self.label}" if self.label else "")
        body = [f"{name}:\n{indent(repr(robot))}" for name, robot in self.members]
        return "\n".join([head, *(indent(b) for b in body)])

    # --- serialization and hashing ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "multi_robot",
            "members": [{"name": name, "robot": robot.to_dict()} for name, robot in self.members],
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MultiRobot:
        check_keys(d, {"kind", "members"}, "", optional={"label"})
        if d["kind"] != "multi_robot":
            raise ConfigError("kind", f"expected 'multi_robot', got {d['kind']!r}")
        members = d["members"]
        if isinstance(members, (str, bytes, Mapping)) or not hasattr(members, "__iter__"):
            raise ConfigError("members", "expected a list of {name, robot}")
        pairs = []
        for i, m in enumerate(members):
            check_keys(m, {"name", "robot"}, f"members[{i}]")
            pairs.append((m["name"], within(f"members[{i}].robot", member_from_dict, m["robot"])))
        return cls(members=tuple(pairs), label=d.get("label", ""))

    def hash_dict(self) -> dict[str, Any]:
        """What is hashed: the member names and the hashes of the members, in order (no labels)."""
        return {"kind": "multi_robot", "members": [[name, robot.full_hash] for name, robot in self.members]}

    def canonical_json(self) -> str:
        return canonical_json(self.hash_dict())

    @property
    def full_hash(self) -> str:
        return sha256_hex(self.canonical_json())

    @property
    def config_hash(self) -> str:
        return self.full_hash[:HASH_DISPLAY_LENGTH]
