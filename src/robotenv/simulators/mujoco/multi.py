"""Compile a ``MultiRobot``: every member compiled as if alone, then attached into one scene under the prefix ``<name>/``.

Each member is built by the single-robot compile (``compile.compile_robot`` or ``external.compile_external``) with its
base at its own world mount, so a member behaves exactly as it would alone. Its spec is then attached into a scene of the
task under ``<name>/`` (``arm/joint_0``, ``base/ext_wheel_l``): names cannot collide between members, nor with the scene.
The attached elements of a member are contiguous and keep their order, so its interface is remapped by offsets, and the
remap is checked name by name.

Collisions are set with one collision bit per member (``contype`` / ``conaffinity``), on the attached copies only, so a
single robot is built as before:

- bit 0 is the scene's: scene geoms have ``conaffinity`` 1, so a robot geom with bit 0 in its ``contype`` touches the scene;
- member ``i`` has its own bit ``m_i`` in ``contype``; its ``conaffinity`` holds the bits of the other members when
  ``member_collision`` is on, so two members touch exactly when the option says so;
- self-collision of a member is one more bit ``s_i`` in both masks when on; when a member keeps its model's own filter (an
  external robot not named in ``self_collision``), the bits its model uses are moved to private bits, which keeps the
  model's own pairs and nothing else.

Bits 0 to 30 are available; a configuration that needs more raises a ``ConfigError``.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np

from ...config import EnvConfig, ExternalRobot, Pose
from ...config.mount import mount_in
from ...errors import ConfigError
from ..base import member_configs
from .compile import _INTEGRATORS, CompiledRobot, RobotInterface, compile_robot
from .external import _scene_options_win
from .mount import resolve_frame
from .scenes import apply_scene

__all__ = ["compile_multi", "self_collision_of"]

_MAX_BIT = 30  # contype / conaffinity are int32: bits 0..30 keep them positive
_OBJ = mujoco.mjtObj


def self_collision_of(cfg: EnvConfig, name: str, robot) -> bool | None:
    """Whether member ``name`` collides with itself: ``True`` / ``False``, or ``None`` for an external robot that keeps its
    model's own filter. Named members are set; otherwise a bool ``self_collision`` applies to parametric arms only."""
    options = cfg.sim.options
    named = getattr(options, "self_collision_by_member", {})
    if name in named:
        return named[name]
    if isinstance(robot, ExternalRobot):
        return None
    value = getattr(options, "self_collision", False)
    return value if isinstance(value, bool) else False


def _collidable(geom) -> bool:
    return bool(geom.contype or geom.conaffinity)


def _assign_collision_bits(cfg: EnvConfig, children: list[tuple[str, object, mujoco.MjSpec]]) -> None:
    """Set ``contype`` / ``conaffinity`` of every collidable geom of the attached copies (see the module docstring)."""
    next_bit = 1
    member_bit = {}
    for name, _, _ in children:
        member_bit[name], next_bit = 1 << next_bit, next_bit + 1
    member_collision = bool(getattr(cfg.sim.options, "member_collision", True))
    plans = []
    for name, robot, child in children:
        mode = self_collision_of(cfg, name, robot)
        geoms = [g for g in child.geoms if _collidable(g)]
        if mode is None:  # the model's own filter: its bits, moved to private ones
            used = 0
            for g in geoms:
                used |= int(g.contype) | int(g.conaffinity)
            remap = {}
            for b in range(32):
                if used & (1 << b):
                    remap[1 << b], next_bit = 1 << next_bit, next_bit + 1
            plans.append((name, robot, geoms, ("own", remap)))
        elif mode:
            plans.append((name, robot, geoms, ("on", 1 << next_bit)))
            next_bit += 1
        else:
            plans.append((name, robot, geoms, ("off", 0)))
    if next_bit - 1 > _MAX_BIT:
        raise ConfigError(
            "robot",
            f"the collision filter of these {len(children)} members needs {next_bit} bits and MuJoCo has 31: fewer members, "
            "or name external members in sim.options.self_collision so that they drop their model's own filter",
        )
    for name, robot, geoms, (mode, extra) in plans:
        others = 0
        if member_collision:
            for other, bit in member_bit.items():
                if other != name:
                    others |= bit
        for g in geoms:
            ct, ca = int(g.contype), int(g.conaffinity)
            touches_scene = not isinstance(robot, ExternalRobot) or bool(ct & 1)  # an external geom: as its model says
            new_ct = member_bit[name] | (1 if touches_scene else 0)
            new_ca = others
            if mode == "on":
                new_ct, new_ca = new_ct | extra, new_ca | extra
            elif mode == "own":
                for old, new in extra.items():
                    new_ct |= new if ct & old else 0
                    new_ca |= new if ca & old else 0
            g.contype, g.conaffinity = new_ct, new_ca


def _shift(model: mujoco.MjModel, member: mujoco.MjModel, offsets: dict[str, int], prefix: str) -> tuple[int, int]:
    """Check that the member's joints sit at ``offsets["jnt"]`` in ``model`` under ``prefix`` and return the shift of its
    ``qpos`` and ``qvel`` addresses (both contiguous, so one number each)."""
    j0 = offsets["jnt"]
    qshift = int(model.jnt_qposadr[j0] - member.jnt_qposadr[0])
    vshift = int(model.jnt_dofadr[j0] - member.jnt_dofadr[0])
    for j in range(member.njnt):
        if model.joint(j0 + j).name != prefix + member.joint(j).name:
            raise ConfigError("robot", f"joint {member.joint(j).name!r} of member {prefix[:-1]!r} did not keep its place when attached")
        if model.jnt_qposadr[j0 + j] - member.jnt_qposadr[j] != qshift or model.jnt_dofadr[j0 + j] - member.jnt_dofadr[j] != vshift:
            raise ConfigError("robot", f"the state of member {prefix[:-1]!r} is not contiguous in the scene")
    for kind, count, name_of in (("act", member.nu, member.actuator), ("site", member.nsite, member.site)):
        for k in range(count):
            own = name_of(k).name
            if own:
                found = (model.actuator if kind == "act" else model.site)(offsets[kind] + k).name
                if found != prefix + own:
                    raise ConfigError("robot", f"{kind} {own!r} of member {prefix[:-1]!r} did not keep its place when attached")
    return qshift, vshift


def _remap(iface: RobotInterface, prefix: str, offsets: dict[str, int], qshift: int, vshift: int) -> RobotInterface:
    """The member's interface with ids and addresses in the combined model. ``reset_qpos`` / ``held_ctrl`` move to the
    combined interface (they span the whole model)."""
    def plus(x, k):
        return None if x is None else x + k

    return replace(
        iface,
        joint_names=tuple(prefix + n for n in iface.joint_names),
        qpos_adr=iface.qpos_adr + qshift,
        qvel_adr=iface.qvel_adr + vshift,
        actuator_ids=np.asarray(iface.actuator_ids, dtype=int) + offsets["act"],
        ee_site_id=plus(iface.ee_site_id, offsets["site"]),
        gripper_actuator_id=plus(iface.gripper_actuator_id, offsets["act"]),
        gripper_qpos_adr=plus(iface.gripper_qpos_adr, qshift),
        tcp_site_id=plus(iface.tcp_site_id, offsets["site"]),
        root_qpos_adr=plus(iface.root_qpos_adr, qshift),
        reset_qpos=None,
        held_ctrl=None,
    )


def _concat_gains(values) -> np.ndarray | None:
    """kp or kd of every member, NaN where a member has none (torque control); ``None`` when no member has any."""
    if all(v is None for _, v in values):
        return None
    return np.concatenate([np.full(n, np.nan) if v is None else np.asarray(v, dtype=float) for n, v in values])


def compile_multi(cfg: EnvConfig, scene_hook=None, mount_site: str | None = None) -> CompiledRobot:
    with _scene_options_win():
        return _compile_multi(cfg, scene_hook, mount_site)


def _compile_multi(cfg: EnvConfig, scene_hook=None, mount_site: str | None = None) -> CompiledRobot:
    frame = resolve_frame(cfg, scene_hook, mount_site)
    members = []
    for name, member_cfg in member_configs(cfg):
        mount = mount_in(frame, cfg.task.mount[name])
        members.append((name, member_cfg, compile_robot(member_cfg, mount=mount)))

    spec = mujoco.MjSpec()
    spec.compiler.degree = False  # all angles here are radians
    spec.option.timestep = cfg.sim.dt
    spec.option.integrator = _INTEGRATORS[cfg.sim.integrator]
    apply_scene(spec, cfg.sim.scene)
    if scene_hook is not None:  # scene elements the task adds (arena, objects), before the robots
        scene_hook(spec)
    children = [(name, member_cfg.robot, compiled.spec.copy()) for name, member_cfg, compiled in members]
    _assign_collision_bits(cfg, children)
    for name, _, child in children:
        spec.attach(child, prefix=f"{name}/", frame=spec.worldbody.add_frame())
    model = spec.compile()

    # The members come after the scene, in order: offsets of each kind of element.
    kinds = {"jnt": "njnt", "act": "nu", "site": "nsite", "q": "nq", "v": "nv"}
    offsets = {k: getattr(model, a) - sum(getattr(c.model, a) for _, _, c in members) for k, a in kinds.items()}
    ifaces, reset_qpos, held_ctrl = [], None, None
    for name, _, compiled in members:
        m, prefix = compiled.model, f"{name}/"
        qshift, vshift = _shift(model, m, offsets, prefix)
        member_iface = compiled.interface
        if member_iface.reset_qpos is not None:  # the member's keyframe state, on its part of the scene's qpos
            reset_qpos = model.qpos0.copy() if reset_qpos is None else reset_qpos
            reset_qpos[qshift : qshift + m.nq] = member_iface.reset_qpos
        if member_iface.held_ctrl is not None:  # the ctrl of the member's actuators that are not driven
            held_ctrl = np.zeros(model.nu) if held_ctrl is None else held_ctrl
            held_ctrl[offsets["act"] : offsets["act"] + m.nu] = member_iface.held_ctrl
        ifaces.append((name, _remap(member_iface, prefix, offsets, qshift, vshift)))
        for k, a in kinds.items():
            offsets[k] += getattr(m, a)

    parts = [i for _, i in ifaces]
    interface = RobotInterface(
        n=sum(i.n for i in parts),
        joint_names=tuple(n for i in parts for n in i.joint_names),
        qpos_adr=np.concatenate([i.qpos_adr for i in parts]).astype(int),
        qvel_adr=np.concatenate([i.qvel_adr for i in parts]).astype(int),
        actuator_ids=np.concatenate([i.actuator_ids for i in parts]).astype(int),
        ee_site_id=None,  # one per member: members[k].ee_site_id
        joint_range=np.concatenate([i.joint_range for i in parts]),
        effort_limit=np.concatenate([i.effort_limit for i in parts]),
        home_qpos=np.concatenate([i.home_qpos for i in parts]),
        mount=Pose.identity(),  # no single base: each member's is members[k].mount
        kp=_concat_gains([(i.n, i.kp) for i in parts]),
        kd=_concat_gains([(i.n, i.kd) for i in parts]),
        reset_qpos=reset_qpos,
        held_ctrl=held_ctrl,
        members=tuple(ifaces),
    )
    return CompiledRobot(model=model, spec=spec, interface=interface)
