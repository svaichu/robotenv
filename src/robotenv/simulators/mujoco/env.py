"""The CPU MuJoCo simulator's environment: any task of any provider, on any robot of the config.

Owns what is the same for every task: the compiled robot, the batched simulation, the control law, resets with
a mask, episode bookkeeping and rendering. The task (``tasks.base.TaskImpl``) adds its scene assets before the model
is compiled and supplies the ``task`` observation group, success and reward. Never autoresets; honours
``td["_reset"]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Binary, Bounded, Composite, Unbounded
from torchrl.envs import EnvBase

from ...config import EnvConfig
from ...tasks.base import mount_site_of as _mount_site
from ...envs.spaces import SpacesMixin
from ..base import task_seed
from .compile import compile_robot
from .sim import BatchedSim

class MujocoEnv(SpacesMixin, EnvBase):
    """Batched TorchRL environment: ``cfg.robot`` under ``cfg.control`` doing ``task`` in MuJoCo."""

    batch_locked = True

    def __init__(self, cfg: EnvConfig, task):
        cfg = cfg.resolve()
        self.cfg = cfg
        self.robot_hash = cfg.robot.config_hash
        self.env_hash = cfg.env_hash
        N = cfg.sim.num_envs
        super().__init__(device=torch.device("cpu"), batch_size=torch.Size([N]))

        self._task = task
        self._compiled = compile_robot(cfg, scene_hook=task.attach, mount_site=_mount_site(task))
        self._iface = self._compiled.interface
        members = self._iface.members
        # the base in the world, read from the compiled model; recorded with env_hash. A MultiRobot: one per member.
        self.world_mounts = None if members is None else {name: i.mount for name, i in members}
        self.world_mount = self._iface.mount if members is None else None
        self._sim = BatchedSim(self._compiled, N, cfg.sim.n_substeps)
        self._renderer = None  # created by the first render()
        n = self._iface.n
        self._n = n
        task.bind(self._sim)

        # Action [-1, 1] -> actuator control, one block per robot (one block, or one per member of a MultiRobot, in
        # member order): the robot's joint commands, then its gripper opening when it has a gripper.
        self._blocks = _blocks(cfg, self._iface)
        self._has_gripper = any(b.gripper_col is not None for b in self._blocks)
        m = self._iface.action_dim
        self._q_target = np.zeros((N, n))
        self._held = np.zeros(self._compiled.model.nu) if self._iface.held_ctrl is None else self._iface.held_ctrl

        params = cfg.task.params
        self._max_episode_steps = cfg.task.max_episode_steps
        self._reset_noise = float(getattr(params, "reset_noise", 0.0))
        self._terminate_on_success = bool(getattr(params, "terminate_on_success", False))

        # Two seeded streams. ``_gen`` draws the reset noise of the robot (its shape depends on the number of joints).
        # ``_task_gen`` is for the task alone: what the task draws (an object placement, a goal) is then the same for
        # every embodiment that runs it with the same seed and ``num_envs``, whatever the robot.
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(cfg.sim.seed)
        self._task_gen = torch.Generator(device="cpu")
        self._task_gen.manual_seed(task_seed(cfg.sim.seed))
        self._episode_step = torch.zeros(N, 1, dtype=torch.int64)

        f32 = torch.float32
        self.observation_spec = Composite(
            task=task.observation_spec(N),
            proprio=Composite(
                qpos=Unbounded(shape=(N, n), dtype=f32),
                qvel=Unbounded(shape=(N, n), dtype=f32),
                effort=Unbounded(shape=(N, n), dtype=f32),
                # one column per gripper: the robot's, or each member's that has one (in member order)
                **({"gripper": Unbounded(shape=(N, sum(b.gripper_col is not None for b in self._blocks)), dtype=f32)}
                   if self._has_gripper else {}),
                shape=(N,),
            ),
            success=Binary(shape=(N, 1), dtype=torch.bool),
            episode_step=Unbounded(shape=(N, 1), dtype=torch.int64),
            shape=(N,),
        )
        self.action_spec = Bounded(low=-1.0, high=1.0, shape=(N, m), dtype=f32)
        self.reward_spec = Unbounded(shape=(N, 1), dtype=f32)
        self.done_spec = Composite(
            done=Binary(shape=(N, 1), dtype=torch.bool),
            terminated=Binary(shape=(N, 1), dtype=torch.bool),
            truncated=Binary(shape=(N, 1), dtype=torch.bool),
            shape=(N,),
        )

    @property
    def q_target(self) -> np.ndarray:
        """Position targets, ``(N, n)``; meaningful in ``joint_pos_delta`` mode."""
        return self._q_target.copy()

    @property
    def interface(self):
        return self._iface

    @property
    def task(self):
        """The engine side of the task (``tasks.base.TaskImpl``)."""
        return self._task

    # --- sampling -------------------------------------------------------------------

    def _rand(self, *shape, dtype=torch.float64) -> torch.Tensor:
        return torch.rand(*shape, generator=self._gen, dtype=dtype)

    def _task_rand(self, *shape, dtype=torch.float64) -> torch.Tensor:
        return torch.rand(*shape, generator=self._task_gen, dtype=dtype)

    # --- observations ---------------------------------------------------------------

    def _observe(self) -> tuple[TensorDict, dict]:
        s = self._sim
        task_obs = self._task.observe(s)
        out = TensorDict(
            {
                "task": TensorDict(dict(task_obs), batch_size=self.batch_size),
                "proprio": TensorDict(
                    {
                        "qpos": torch.from_numpy(s.qpos).to(torch.float32),
                        "qvel": torch.from_numpy(s.qvel).to(torch.float32),
                        "effort": torch.from_numpy(s.actuator_force).to(torch.float32),
                        **(
                            {"gripper": torch.from_numpy(s.gripper_opening).to(torch.float32)}
                            if self._has_gripper
                            else {}
                        ),
                    },
                    batch_size=self.batch_size,
                ),
                "success": self._task.success(s, task_obs),
                "episode_step": self._episode_step.clone(),
            },
            batch_size=self.batch_size,
        )
        return out, task_obs

    # --- EnvBase interface ----------------------------------------------------------

    def _reset(self, tensordict: TensorDictBase | None = None, **kwargs) -> TensorDictBase:
        N, n = self.batch_size[0], self._n
        mask = torch.ones(N, dtype=torch.bool)
        if tensordict is not None and tensordict.get("_reset", None) is not None:
            mask = tensordict.get("_reset").reshape(N).to(torch.bool)

        def injected(key):
            if tensordict is not None and tensordict.get(key, None) is not None:
                return tensordict.get(key)
            return None

        # Random draws always cover the whole batch so that rng use does not depend on the mask.
        noise = (self._rand(N, n) * 2.0 - 1.0) * self._reset_noise
        qpos = torch.from_numpy(self._iface.home_qpos).expand(N, n) + noise
        qpos = np.clip(qpos.numpy(), self._iface.joint_range[:, 0], self._iface.joint_range[:, 1])
        qpos_in, qvel_in = injected("qpos"), injected("qvel")
        if qpos_in is not None:
            qpos = qpos_in.to(torch.float64).numpy()
        qvel = None if qvel_in is None else qvel_in.to(torch.float64).numpy()

        self._sim.reset(mask=mask.numpy(), qpos=qpos, qvel=qvel)
        rows = mask.numpy()
        for b in self._blocks:
            if b.mode == "joint_pos_delta":
                self._q_target[np.ix_(rows, b.cols)] = self._sim.qpos[np.ix_(rows, b.cols)]
        self._task.reset(self._sim, mask, self._task_rand, injected)
        self._episode_step[mask] = 0

        out, _ = self._observe()
        for key in ("done", "terminated", "truncated"):
            prev = injected(key)
            flags = torch.zeros(N, 1, dtype=torch.bool)
            if prev is not None:
                flags = prev.to(torch.bool).clone()
                flags[mask] = False
            out.set(key, flags)
        return out

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        action = tensordict.get("action").to(torch.float64).clamp(-1.0, 1.0).numpy()
        ctrl = np.tile(self._held, (action.shape[0], 1))  # actuators no block drives keep their (keyframe) ctrl
        for b in self._blocks:
            joint_action = action[:, b.action_cols]
            if b.mode == "joint_pos_delta":
                self._q_target[:, b.cols] = np.clip(
                    self._q_target[:, b.cols] + joint_action * b.scale, b.range[:, 0], b.range[:, 1]
                )
                ctrl[:, b.actuator_ids] = self._q_target[:, b.cols]
            else:
                ctrl[:, b.actuator_ids] = joint_action * b.scale + b.offset
            if b.gripper_col is not None:
                # The opening, [-1, 1] -> [0, max_opening], in every control mode.
                ctrl[:, b.gripper_actuator_id] = (action[:, b.gripper_col] + 1.0) / 2.0 * b.max_opening
        self._sim.set_ctrl(ctrl)
        self._sim.step()
        self._episode_step += 1

        out, task_obs = self._observe()
        success = out["success"]
        truncated = self._episode_step >= self._max_episode_steps
        terminated = success.clone() if self._terminate_on_success else torch.zeros_like(success)
        out.set("reward", self._task.reward(self._sim, task_obs))
        out.set("terminated", terminated)
        out.set("truncated", truncated)
        out.set("done", terminated | truncated)
        return out

    def _set_seed(self, seed: int | None):
        if seed is not None:
            self._gen.manual_seed(int(seed))
            self._task_gen.manual_seed(task_seed(int(seed)))
        return seed

    # --- rendering (needs an OpenGL context: MUJOCO_GL=egl on headless machines) ----------------------------

    def render(
        self,
        env_index: int = 0,
        *,
        camera=None,
        size: tuple[int, int] = (240, 320),
        overlays: bool = True,
    ) -> np.ndarray:
        """Render the live state of one env to ``uint8 (H, W, 3)`` (Gymnasium's ``rgb_array``).

        Shows the whole scene plus the overlays the task draws (``TaskImpl.overlays``). ``camera`` is ``None`` (the
        ``"iso"`` view framed on the workspace), a view name (``iso``, ``front``, ``side``, ``top``), a
        ``robotenv.viz.CameraSpec``, a ``mujoco.MjvCamera``, or the name / id of a camera in the model.
        Rendering never changes the simulation.
        """
        from .render import get_renderer

        return get_renderer(self).render(env_index, camera=camera, size=size, overlays=overlays)

    def render_grid(
        self,
        env_indices=None,
        *,
        camera=None,
        size: tuple[int, int] = (480, 640),
        overlays: bool = True,
        spacing: float | None = None,
        ncols: int | None = None,
    ) -> np.ndarray:
        """Render several envs (default all) in ONE shared scene on a grid, as Isaac Lab does; ``uint8 (H, W, 3)``.

        Each env keeps its own state and is drawn shifted by its grid offset (env 0 at the origin, ``spacing`` metres
        apart, default from the workspace size). ``camera`` is a view name, a ``CameraSpec`` or an ``MjvCamera``.
        """
        from .render import get_renderer

        return get_renderer(self).render_grid(
            env_indices, camera=camera, size=size, overlays=overlays, spacing=spacing, ncols=ncols
        )

    def close(self, *, raise_if_closed: bool = True):
        renderer, self._renderer = getattr(self, "_renderer", None), None
        if renderer is not None:
            renderer.close()
        super().close(raise_if_closed=raise_if_closed)


@dataclass(frozen=True)
class _Block:
    """One robot's part of the action: joint columns ``action_cols`` drive ``actuator_ids`` (joints ``cols`` of the
    concatenated joint vector) in ``mode``; ``gripper_col``, if any, drives ``gripper_actuator_id``."""

    mode: str
    cols: np.ndarray
    action_cols: np.ndarray
    actuator_ids: np.ndarray
    scale: np.ndarray
    offset: np.ndarray
    range: np.ndarray
    gripper_col: int | None
    gripper_actuator_id: int | None
    max_opening: float


def _scale_offset(iface, control) -> tuple[np.ndarray, np.ndarray]:
    """``ctrl = action * scale + offset`` of one robot. Delta mode integrates the action into a target first (see
    ``_step``); velocity mode scales it."""
    n, mode = iface.n, control.mode
    if mode in ("joint_pos_delta", "joint_vel"):
        return np.full(n, control.action_scale), np.zeros(n)
    if mode == "joint_pos_abs":
        # [-1, 1] spans the actuator's ctrlrange (an external robot's own servo, which need not equal the joint range)
        rng = iface.joint_range if iface.ctrl_range is None else iface.ctrl_range
        lo, hi = rng[:, 0], rng[:, 1]
        finite = np.isfinite(lo) & np.isfinite(hi)
        lo, hi = np.where(finite, lo, 0.0), np.where(finite, hi, 0.0)  # no inf - inf below
        return np.where(finite, (hi - lo) / 2.0, np.pi), np.where(finite, (hi + lo) / 2.0, 0.0)
    scale = iface.effort_limit.copy()  # joint_torque
    if iface.ctrl_range is not None:  # an external robot: the ends of the actuator's ctrlrange
        top = np.abs(iface.ctrl_range).max(axis=1)
        scale = np.where(np.isfinite(top), top, scale)
    return scale, np.zeros(n)


def _blocks(cfg: EnvConfig, iface) -> list[_Block]:
    """The action blocks: one for one robot; one per member of a ``MultiRobot``, in member order, each with its own
    control (``MultiControl``) or the shared ``ControlConfig``."""
    from ...config import MultiControl

    parts = [(None, iface)] if iface.members is None else list(iface.members)
    blocks, joint, col = [], 0, 0
    for name, part in parts:
        control = cfg.control[name] if isinstance(cfg.control, MultiControl) else cfg.control
        scale, offset = _scale_offset(part, control)
        gripper_col = col + part.n if part.has_gripper else None
        blocks.append(_Block(
            mode=control.mode,
            cols=np.arange(joint, joint + part.n),
            action_cols=np.arange(col, col + part.n),
            actuator_ids=np.asarray(part.actuator_ids, dtype=int),
            scale=scale,
            offset=offset,
            range=part.joint_range,
            gripper_col=gripper_col,
            gripper_actuator_id=part.gripper_actuator_id,
            max_opening=part.gripper_max_opening,
        ))
        joint, col = joint + part.n, col + part.action_dim
    return blocks

