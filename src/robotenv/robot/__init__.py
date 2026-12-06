"""Robot embodiments as frozen, validated, hashable data (numpy only; no simulator is imported)."""

from __future__ import annotations

from typing import Any, Mapping

from robotdesigner import (
    CameraMount,
    Capsule,
    JointSpec,
    LinkSpec,
    ParametricArm,
    Pose,
    Segment,
    ToolSpec,
    TwoFingerGripper,
    chain,
)

from ..errors import ConfigError
from .external import ACTUATOR_KINDS, EndEffectorRef, ExternalJoint, ExternalRobot
from .multi import MultiRobot

__all__ = [
    "ACTUATOR_KINDS", "CameraMount", "Capsule", "EndEffectorRef", "ExternalJoint", "ExternalRobot", "JointSpec", "LinkSpec",
    "MultiRobot", "ParametricArm", "Pose", "Segment", "ToolSpec", "TwoFingerGripper", "chain", "robot_from_dict",
]

_KINDS = {"parametric_arm": ParametricArm, "external_robot": ExternalRobot, "multi_robot": MultiRobot}


def robot_from_dict(d: Mapping[str, Any]) -> ParametricArm | ExternalRobot | MultiRobot:
    """The robot ``d`` describes, dispatching on its ``kind`` (``parametric_arm``, ``external_robot`` or ``multi_robot``)."""
    if not isinstance(d, Mapping):
        raise ConfigError("", f"expected a mapping, got {type(d).__name__}")
    if "kind" not in d:
        raise ConfigError("kind", f"missing; expected one of {sorted(_KINDS)}")
    if d["kind"] not in _KINDS:
        raise ConfigError("kind", f"unknown robot kind {d['kind']!r}; expected one of {sorted(_KINDS)}")
    return _KINDS[d["kind"]].from_dict(d)
