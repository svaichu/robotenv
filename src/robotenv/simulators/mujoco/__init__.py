"""CPU MuJoCo simulator: the reference and debugging simulator."""

from __future__ import annotations

from typing import Any

from ..base import Capabilities, Problem


def _member_path(name: str, path: str) -> str:
    """A member's problem at ``robot.joints`` is at ``robot.<name>.joints`` in the MultiRobot config."""
    if path == "robot" or path.startswith("robot."):
        return f"robot.{name}{path[len('robot'):]}"
    return f"robot.{name}: {path}" if path else f"robot.{name}"


class MujocoSimulator:
    name = "mujoco"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            control_modes=frozenset({"joint_pos_abs", "joint_pos_delta", "joint_torque", "joint_vel"}),
            devices=frozenset({"cpu"}),
            robot_kinds=frozenset({"parametric", "external", "multi"}),
            integrators=frozenset({"euler", "implicit", "implicitfast", "rk4"}),
        )

    def validate(self, cfg: Any) -> list[Problem]:
        from .scenes import SCENES

        problems = []
        if cfg.sim.scene not in SCENES:
            problems.append(Problem("sim.scene", f"unknown scene {cfg.sim.scene!r}; available: {sorted(SCENES)}"))
        if type(cfg.robot).__name__ == "ExternalRobot":
            from .external import problems_of

            problems += problems_of(cfg)
        if type(cfg.robot).__name__ == "MultiRobot":
            from ..base import member_configs
            from .external import problems_of

            for name, member_cfg in member_configs(cfg):  # each member is checked as it would be alone
                if type(member_cfg.robot).__name__ == "ExternalRobot":
                    problems += [Problem(_member_path(name, p.path), p.message) for p in problems_of(member_cfg)]
        return problems

    def make_env(self, cfg: Any):
        from ...config.providers import get_task_provider
        from .env import MujocoEnv

        provider = get_task_provider(cfg.task.params.provider)
        return MujocoEnv(cfg, provider.build(cfg, self.name))
