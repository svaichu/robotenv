"""Environment construction. Importing this module never imports mujoco, torch or torchrl."""

from __future__ import annotations

from typing import Any

from ..simulators import check_capabilities, get_simulator
from ..config import ConfigError, EnvConfig
from ..config.providers import get_task_provider


def multi_robot_problems(cfg: EnvConfig, provider: Any) -> list:
    """A task runs a ``MultiRobot`` only when its provider says it can (``supports_multi_robot = True``): a task written
    for one robot reads one base frame and one end effector, so every other provider rejects it here."""
    from ..config import MultiRobot
    from ..errors import Problem

    if not isinstance(cfg.robot, MultiRobot) or getattr(provider, "supports_multi_robot", False):
        return []
    return [Problem("task", f"task {cfg.task.id!r} is written for one robot and does not run a MultiRobot "
                            f"{list(cfg.robot.names)}; its provider must set supports_multi_robot = True")]


def make_env(cfg: EnvConfig) -> Any:
    """Build the environment of ``cfg``: the simulator named by ``cfg.sim.simulator`` running the task ``cfg.task.id``.

    ``cfg`` is complete data (robot, control, task, sim), so ``env = make_env(cfg)`` is the only step. Every
    incompatibility, of the config with the simulator and of the task with the simulator, is collected before raising,
    so one error lists all of them.
    """
    simulator = get_simulator(cfg.sim.simulator)
    provider = get_task_provider(cfg.task.params.provider)
    problems = check_capabilities(cfg, simulator.capabilities(), simulator.name)
    problems += simulator.validate(cfg)
    problems += provider.validate(cfg, simulator.name)
    problems += multi_robot_problems(cfg, provider)
    if problems:
        lines = "\n".join(f"  - {p}" for p in problems)
        raise ConfigError(
            "",
            f"simulator {simulator.name!r} cannot run this config ({len(problems)} problem"
            f"{'s' if len(problems) != 1 else ''}):\n{lines}",
        )
    return simulator.make_env(cfg)


__all__ = ["make_env", "multi_robot_problems"]
