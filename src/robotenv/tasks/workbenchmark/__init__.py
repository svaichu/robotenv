"""The Workbenchmark LEGO assembly benchmark as a source of tasks. Imports neither MuJoCo, torch nor the benchmark.

``workbenchmark/<product>`` takes the scene of the benchmark (table, assembly plate, loose Duplo bricks) and the product named
``<product>`` (which bricks, where each must end up) from https://github.com/WorkBenchMark/robot and runs them in the
simulation named by ``SimConfig.simulator``, with **your** robot and control law. The benchmark's Panda, ROS interfaces
and reference controller are not used. The source is fetched at a pinned commit on first use, never copied into this
repository (``_source.py``). See ``params.py`` for what the task config holds.
"""

from __future__ import annotations

from typing import Any

from ...errors import ConfigError, Problem
from ...robot import Pose
from .params import XY_TOL, YAW_TOL_DEG, Z_TOL, WorkbenchmarkParams

__all__ = ["PROVIDER", "WorkbenchmarkParams", "WorkbenchmarkTasks", "XY_TOL", "YAW_TOL_DEG", "Z_TOL"]

SCENE = "empty"  # the scene brings its own floor, so the simulator adds none


class WorkbenchmarkTasks:
    SIMULATORS = frozenset({"mujoco"})  # the engine side is written against SimView; only the MuJoCo simulator has run it

    def task_names(self) -> tuple[str, ...]:
        return ("<product>",)

    def params_class(self, name: str) -> type | None:
        return WorkbenchmarkParams if name else None

    def mount_frame(self, params: Any) -> Pose:
        return Pose.identity()  # the benchmark's Panda is rooted at the world origin, in front of the table

    def validate(self, cfg: Any, simulator: str) -> list[Problem]:
        if simulator not in self.SIMULATORS:
            return [Problem("sim.simulator", f"task {cfg.task.id!r} runs on {sorted(self.SIMULATORS)}, not on {simulator!r}")]
        try:
            import yaml  # noqa: F401
        except ImportError:
            return [Problem("task.params.name", "pyyaml is not installed; install robotenv[workbenchmark]")]
        problems: list[Problem] = []
        if getattr(cfg.robot, "end_effector", True) is None:  # an ExternalRobot without an end effector
            problems.append(Problem("robot.end_effector", f"task {cfg.task.id!r} reads the end effector, the robot has none"))
        if cfg.sim.scene != SCENE:
            problems.append(Problem("sim.scene", f"must be {SCENE!r} for workbenchmark tasks: the scene brings its own floor"))
        from . import scene

        try:
            scene.episode(scene.load_product(cfg.task.params.name), cfg.sim.seed)
        except ConfigError as e:
            problems.append(Problem("task.params." + e.path if e.path in ("name",) else "task", e.reason))
        return problems

    def build(self, cfg: Any, simulator: str) -> Any:
        from .task import WorkbenchmarkTask

        return WorkbenchmarkTask(cfg)


PROVIDER = WorkbenchmarkTasks()
