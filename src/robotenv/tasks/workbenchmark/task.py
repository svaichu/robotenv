"""Engine side of ``workbenchmark/<product>``: the benchmark's scene in our MuJoCo simulation, its scoring rule as success.

Observations (the ``task`` group, all in the robot's base frame like every other task), for the K bricks of the product in
the order of its YAML: ``ee_pos`` (3), ``block_pos`` (K, 3), ``block_quat`` (K, 4; w x y z), ``target_pos`` (K, 3),
``target_quat`` (K, 4) and ``placed`` (K,), 1.0 where the brick is within the tolerances of its target. The targets are the
same in every episode; the bricks start at random places on the table (the benchmark's own seeded spawning).

Success is the benchmark's ``score_episode``: every brick within ``xy_tol`` / ``z_tol`` of its target, its yaw within
``yaw_tol_deg`` up to the brick's symmetry (90 degrees for a 2x2, 180 for a 4x2), and upright within 8 degrees. Reward is
the negative mean distance of the bricks to their targets (metres): basic, and the part you will most likely replace.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torchrl.data import Composite, Unbounded

from ..base import BaseTask
from . import scene
from .scene import PREFIX

TILT_DEG = 8.0  # score_episode: a loose brick must be upright within this angle


class WorkbenchmarkTask(BaseTask):
    def __init__(self, cfg):
        self.cfg = cfg
        self._params = cfg.task.params
        self._product = scene.load_product(self._params.name)
        self._manifest = scene.episode(self._product, cfg.sim.seed)  # the model starts from this layout; resets redraw it
        self._targets = self._manifest["target_blocks"]
        registry = self._product.registry
        self.block_ids: tuple[str, ...] = tuple(t["id"] for t in self._targets)
        self._period = [math.radians(float(registry[t["type"]]["yaw_symmetry_deg"])) for t in self._targets]
        self._bodies: list[int] = []
        self._adr: list[int] = []

    @property
    def num_blocks(self) -> int:
        return len(self._targets)

    # --- model -----------------------------------------------------------------------

    def attach(self, spec) -> None:
        import mujoco

        child = mujoco.MjSpec.from_string(scene.scene_xml(self._manifest))
        spec.attach(child, frame=spec.worldbody.add_frame(), prefix=PREFIX)

    def bind(self, sim) -> None:
        import mujoco

        model = sim.model
        self._bodies, self._adr = [], []
        for block in self._manifest["spawned_blocks"]:
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + block["body_name"])
            joint = int(model.body_jntadr[body])
            if body < 0 or joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise RuntimeError(f"brick {block['id']!r} has no free joint in the compiled model")
            self._bodies.append(body)
            self._adr.append(int(model.jnt_qposadr[joint]))
        pos_w = np.array([t["position"] for t in self._targets], dtype=float)
        yaw = np.array([t["yaw_rad"] for t in self._targets], dtype=float)
        base_pos, R = sim.base_frame()
        f32 = dict(dtype=torch.float32, device=sim.device)
        self._t_world = torch.tensor(pos_w, **f32)
        self._t_yaw = torch.tensor(yaw, **f32)
        self._t_period = torch.tensor(self._period, **f32)
        self._t_pos = torch.tensor((pos_w - base_pos) @ R, **f32)  # R^T (p - base), row-wise
        quats = []
        for y in yaw:
            c, s = math.cos(y), math.sin(y)
            Rt = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            quats.append(scene.matrix_to_quat(R.T @ Rt))
        self._t_quat = torch.tensor(np.array(quats), **f32)

    def observation_spec(self, num_envs: int):
        f32, k = torch.float32, self.num_blocks
        return Composite(
            ee_pos=Unbounded(shape=(num_envs, 3), dtype=f32),
            block_pos=Unbounded(shape=(num_envs, k, 3), dtype=f32),
            block_quat=Unbounded(shape=(num_envs, k, 4), dtype=f32),
            target_pos=Unbounded(shape=(num_envs, k, 3), dtype=f32),
            target_quat=Unbounded(shape=(num_envs, k, 4), dtype=f32),
            placed=Unbounded(shape=(num_envs, k), dtype=f32),
            shape=(num_envs,),
        )

    # --- reset -----------------------------------------------------------------------

    def reset(self, sim, mask, rand, injected) -> None:
        draws = (rand(sim.num_envs) * 2**31).to(torch.int64).cpu().numpy()  # one seed per env, whatever the mask
        values = torch.zeros(sim.num_envs, self.num_blocks, 7, dtype=torch.float64)
        for i in torch.nonzero(mask.cpu()).flatten().tolist():
            for k, block in enumerate(scene.episode(self._product, int(draws[i]))["spawned_blocks"]):
                values[i, k, :3] = torch.tensor(block["position"], dtype=torch.float64)
                values[i, k, 3:] = torch.tensor(scene.quat_from_yaw(block["yaw_rad"]), dtype=torch.float64)
        for k, adr in enumerate(self._adr):
            sim.write_qpos(adr, values[:, k], mask)

    # --- observations, success, reward -----------------------------------------------

    def _placed(self, sim) -> torch.Tensor:
        """``(N, K)`` bool: the benchmark's per-brick test, on the poses in the world frame."""
        pos, quat = (torch.stack(x, dim=1) for x in zip(*(sim.body_pose(b, "world") for b in self._bodies)))
        w, x, y, z = quat.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        period = self._t_period
        yaw_err = torch.remainder(yaw - self._t_yaw + period / 2.0, period) - period / 2.0
        norm = (quat * quat).sum(-1)
        upright = 1.0 - 2.0 * (x * x + y * y) / norm >= math.cos(math.radians(TILT_DEG))
        d = pos - self._t_world
        p = self._params
        return (
            (torch.linalg.norm(d[..., :2], dim=-1) <= p.xy_tol)
            & (d[..., 2].abs() <= p.z_tol)
            & (yaw_err.abs() <= math.radians(p.yaw_tol_deg))
            & upright
        )

    def observe(self, sim) -> dict[str, torch.Tensor]:
        pos, quat = (torch.stack(x, dim=1) for x in zip(*(sim.body_pose(b, "base") for b in self._bodies)))
        n = pos.shape[0]
        return {
            "ee_pos": sim.site_pos(sim.iface.ee_site_id, "base"),
            "block_pos": pos,
            "block_quat": quat,
            "target_pos": self._t_pos.expand(n, -1, -1).clone(),
            "target_quat": self._t_quat.expand(n, -1, -1).clone(),
            "placed": self._placed(sim).to(torch.float32),
        }

    def success(self, sim, obs) -> torch.Tensor:
        return (obs["placed"] > 0.5).all(dim=-1, keepdim=True)

    def reward(self, sim, obs) -> torch.Tensor:
        return -torch.linalg.norm(obs["block_pos"] - obs["target_pos"], dim=-1).mean(dim=-1, keepdim=True)
