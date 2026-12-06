"""A ``MultiRobot`` on the CPU MuJoCo simulator: members under ``<name>/``, per-member control blocks and mounts, collision
bits, floating roots, per-member views, and the rule that a task runs several robots only when its provider says so."""

import numpy as np
import pytest
import torch

from robotenv.config import (
    BaseEnvConfig,
    ConfigError,
    ControlConfig,
    FixedGains,
    MobileMount,
    Mount,
    MujocoOptions,
    MultiControl,
    MultiMount,
    MultiRobot,
    NativeGains,
    Pose,
    TwoFingerGripper,
    chain,
    get_robot_provider,
)
from robotenv.envs import make_env
from tests.test_multi_robot import ARM_KW, arm

UP = (1.0, 0.0, 0.0, 0.0)


def at(x, y=0.0, z=0.5):
    """A fixed-base mount lifted off the floor, so the arms move freely."""
    return Mount(Pose((x, y, z), UP))


def two_arms(**sim):
    m = MultiRobot({"a": arm(3), "b": arm(2)})
    return (
        BaseEnvConfig().robot(m).task(mount=MultiMount({"a": at(0.0), "b": at(2.0)}))
        .control(mode="joint_pos_abs", gains=FixedGains(60.0, 6.0)).sim(num_envs=2, **sim)
    )


def run(env, actions):
    td = env.reset()
    for a in actions:
        td = env.step(td.set("action", a))["next"]
    return td


# --- the compiled scene ------------------------------------------------------------------------------------------------


def test_members_are_attached_under_their_names_at_their_mounts():
    env = make_env(two_arms().resolve())
    model, iface = env._sim.model, env.interface
    assert iface.joint_names == ("a/joint_0", "a/joint_1", "a/joint_2", "b/joint_0", "b/joint_1")
    assert [model.actuator(i).name for i in iface.actuator_ids] == ["a/act_0", "a/act_1", "a/act_2", "b/act_0", "b/act_1"]
    a, b = iface.member("a"), iface.member("b")
    assert model.site(a.ee_site_id).name == "a/ee" and model.site(b.ee_site_id).name == "b/ee"
    assert np.allclose(model.body("b/base").pos, (2.0, 0.0, 0.5)) and b.mount.pos == (2.0, 0.0, 0.5)
    assert env.world_mount is None and env.world_mounts == {"a": a.mount, "b": b.mount}
    assert env.action_spec.shape == (2, 5) and env.observation_spec["proprio", "qpos"].shape == (2, 5)


def test_a_member_moves_exactly_as_it_does_alone():
    """Far apart, the members do not touch: member a's trajectory is the one robot a has alone."""
    torch.manual_seed(0)
    actions = [torch.rand(2, 5) * 2 - 1 for _ in range(25)]
    multi = run(make_env(two_arms().resolve()), actions)["proprio", "qpos"][:, :3]
    alone_cfg = (BaseEnvConfig().robot(arm(3)).task(mount=at(0.0))
                 .control(mode="joint_pos_abs", gains=FixedGains(60.0, 6.0)).sim(num_envs=2).resolve())
    alone = run(make_env(alone_cfg), [a[:, :3] for a in actions])["proprio", "qpos"]
    assert torch.allclose(multi, alone, atol=1e-6)


def test_each_member_gets_its_own_mode_and_scale():
    cfg = two_arms().control(MultiControl({
        "a": ControlConfig("joint_pos_delta", FixedGains(60.0, 6.0), 0.1),
        "b": ControlConfig("joint_pos_abs", FixedGains(60.0, 6.0), None),
    })).resolve()
    env = make_env(cfg)
    td = env.reset()
    q0 = env.q_target.copy()
    action = torch.tensor([[1.0, 0.0, -1.0, 0.5, -0.5]] * 2)
    env.step(td.set("action", action))
    ctrl = env._sim.data[0].ctrl
    assert np.allclose(ctrl[:3], q0[0, :3] + [0.1, 0.0, -0.1])  # a: delta targets, scale 0.1
    assert np.allclose(ctrl[3:], [0.5 * 2.5, -0.5 * 2.5])  # b: [-1, 1] spans the joint range (-2.5, 2.5)
    assert np.allclose(env.q_target[0, 3:], 0.0)  # b is not in delta mode: its targets are not tracked


def test_gripper_commands_sit_at_the_end_of_their_members_block():
    gripper_arm = chain(n=2, axes="zy", gripper=TwoFingerGripper.default(), **ARM_KW)
    m = MultiRobot({"g": gripper_arm, "b": arm(2)})
    cfg = (BaseEnvConfig().robot(m).task(mount=MultiMount({"g": at(0.0), "b": at(2.0)}))
           .control(mode="joint_pos_abs", gains=FixedGains(60.0, 6.0)).sim(num_envs=1).resolve())
    env = make_env(cfg)
    assert env.action_spec.shape == (1, 2 + 1 + 2)  # [g joints, g gripper | b joints]
    g = env.interface.member("g")
    td = env.reset()
    env.step(td.set("action", torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])))
    assert env._sim.data[0].ctrl[g.gripper_actuator_id] == pytest.approx(g.gripper_max_opening)  # +1: fully open
    assert env.observation_spec["proprio", "gripper"].shape == (1, 1)


# --- collisions ----------------------------------------------------------------------------------------------------------


def overlapping(**options):
    """Two arms whose bases sit 0.1 m apart: their first links overlap."""
    m = MultiRobot({"a": arm(3), "b": arm(3)})
    return (
        BaseEnvConfig().robot(m).task(mount=MultiMount({"a": at(0.0), "b": at(0.1)}))
        .control(mode="joint_pos_abs", gains=FixedGains(60.0, 6.0))
        .sim(num_envs=1, options=MujocoOptions(**{"self_collision": False, **options})).resolve()
    )


def member_contacts(env):
    model, d = env._sim.model, env._sim.data[0]
    pairs = {tuple(sorted((model.geom(c.geom1).name.split("/")[0], model.geom(c.geom2).name.split("/")[0]))) for c in d.contact[: d.ncon]}
    return {p for p in pairs if p[0] != p[1]}, {p for p in pairs if p[0] == p[1]}


def test_members_collide_with_each_other_unless_switched_off():
    on = make_env(overlapping())
    on.reset()
    assert ("a", "b") in member_contacts(on)[0]
    off = make_env(overlapping(member_collision=False))
    off.reset()
    assert member_contacts(off)[0] == set()


def test_collision_bits_follow_the_options():
    """Masks: bit 0 the scene, one bit per member, one self bit for a member that collides with itself."""
    env = make_env(overlapping(self_collision={"b": True}))
    model = env._sim.model
    def bits(prefix):
        ids = [g for g in range(model.ngeom) if (model.geom(g).name or "").startswith(prefix)]
        return {(int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in ids}
    (ct_a, ca_a), = bits("a/")
    (ct_b, ca_b), = bits("b/")
    assert ct_a & 1 and ct_b & 1  # both touch the scene
    assert ct_a & ca_b and ct_b & ca_a  # a and b touch
    assert not ct_a & ca_a and ct_b & ca_b  # only b collides with itself
    off = make_env(overlapping(member_collision=False))
    (ct_a, ca_a), = {(int(off._sim.model.geom_contype[g]), int(off._sim.model.geom_conaffinity[g]))
                     for g in range(off._sim.model.ngeom) if off._sim.model.geom(g).name.startswith("a/")}
    assert ca_a == 0


def _collides(g1, g2) -> bool:
    return bool(g1[0] & g2[1] or g2[0] & g1[1])


@pytest.mark.parametrize("member_collision", [True, False])
def test_collision_bits_keep_a_models_own_pairs_and_follow_the_options(member_collision):
    """Every pair of geoms, checked against what it should be: a model's own filter (distinct, non-trivial masks here)
    is kept pair for pair; members touch each other only with member_collision; every geom keeps touching the scene
    exactly when it did; a member named in self_collision drops its model's filter."""
    import mujoco

    from robotenv.simulators.mujoco.multi import _assign_collision_bits

    own = [(1, 2), (2, 1), (4, 4), (2, 6), (0, 0)]  # pairs 0-1, 0-3, 1-3 (via 2), 2-2 kind, 2-3: as MuJoCo decides

    def child(masks):
        spec = mujoco.MjSpec()
        for i, (ct, ca) in enumerate(masks):
            body = spec.worldbody.add_body(name=f"b{i}")
            body.add_geom(name=f"g{i}", size=[0.1, 0, 0], contype=ct, conaffinity=ca)
        return spec

    toy = get_robot_provider("toyrobot")
    ext = toy.describe("arm3")
    for named in ({}, {"x": False}):
        options = MujocoOptions(self_collision=named or False, member_collision=member_collision)
        cfg = BaseEnvConfig().robot(MultiRobot({"x": ext, "p": arm(2)})).task(
            mount=MultiMount({"x": at(0.0), "p": at(2.0)})).control(gains=FixedGains(60.0, 6.0)).sim(options=options).resolve()
        x, p = child(own), child([(1, 0), (1, 0)])
        _assign_collision_bits(cfg, [("x", ext, x), ("p", arm(2), p)])
        new_x = [(g.contype, g.conaffinity) for g in x.geoms]
        new_p = [(g.contype, g.conaffinity) for g in p.geoms]
        for i, gi in enumerate(own):
            for j, gj in enumerate(own):
                if i < j:
                    want = False if named else _collides(gi, gj)
                    assert _collides(new_x[i], new_x[j]) == want, (named, i, j)
            scene = (0, 1)
            assert _collides(new_x[i], scene) == _collides(gi, scene)  # the scene, as before
            for q in new_p:
                assert _collides(new_x[i], q) == (member_collision and gi != (0, 0))
        assert new_x[4] == (0, 0)  # a visual geom stays out of every collision
        assert not _collides(new_p[0], new_p[1])  # the arm, self-collision off


# --- a mobile robot next to a stationary arm ---------------------------------------------------------------------------


def mobile_and_arm(num_envs=2):
    floater = get_robot_provider("toyrobot").describe("floater")
    m = MultiRobot({"base": floater, "arm": arm(3)})
    return (
        BaseEnvConfig().robot(m)
        .task(mount=MultiMount({"base": MobileMount((-1.0, 0.0), 0.5), "arm": at(1.0)}))
        .control(MultiControl({
            "base": ControlConfig("joint_torque", NativeGains(), None),
            "arm": ControlConfig("joint_pos_delta", FixedGains(60.0, 6.0), 0.05),
        }))
        .sim(num_envs=num_envs, scene="plain_floor", integrator="implicitfast")
    )


def test_a_mobile_robot_and_a_stationary_arm_run_together():
    cfg = mobile_and_arm().resolve()
    env = make_env(cfg)
    iface = env.interface
    base, arm_ = iface.member("base"), iface.member("arm")
    assert base.root_qpos_adr is not None and arm_.root_qpos_adr is None
    td = env.reset()
    d = env._sim.data[0]
    root = d.qpos[base.root_qpos_adr : base.root_qpos_adr + 7]
    assert np.allclose(root[:3], base.home_root.pos) and np.allclose(root[:2], (-1.0, 0.0))  # spawned at its mount
    assert env.action_spec.shape == (2, base.n + 3)
    td = run(env, [torch.rand(2, base.n + 3) * 2 - 1 for _ in range(10)])
    assert torch.isfinite(td["proprio", "qpos"]).all()
    moved = d.qpos[base.root_qpos_adr : base.root_qpos_adr + 3].copy()
    env.reset()
    assert np.allclose(env._sim.data[0].qpos[base.root_qpos_adr : base.root_qpos_adr + 3], base.home_root.pos)  # reset puts it back
    assert not np.allclose(moved, base.home_root.pos)  # it fell and moved meanwhile


def test_the_native_actuators_of_an_external_member_are_driven_in_its_block():
    env = make_env(mobile_and_arm(num_envs=1).resolve())
    base = env.interface.member("base")
    td = env.reset()
    action = torch.zeros(1, base.n + 3)
    action[0, : base.n] = 0.5
    env.step(td.set("action", action))
    ctrl = env._sim.data[0].ctrl
    assert np.allclose(ctrl[base.actuator_ids], 0.5 * env._blocks[0].scale)  # torque: action * the actuator's range


# --- per-member views ----------------------------------------------------------------------------------------------------


def test_each_member_has_its_own_view_and_base_frame():
    env = make_env(two_arms().resolve())
    sim = env._sim
    assert sim.is_multi and sim.member_names == ("a", "b")
    b = sim.member("b")
    pos, R = b.base_frame()
    assert np.allclose(pos, (2.0, 0.0, 0.5)) and np.allclose(R, np.eye(3))
    world = b.site_pos(b.iface.ee_site_id).numpy()
    assert np.allclose(b.site_pos(b.iface.ee_site_id, "base").numpy(), world - pos, atol=1e-6)
    assert np.allclose(b.ee_pos_base(), world - pos, atol=1e-6)
    for call in (sim.base_frame, sim.ee_pos_base, lambda: sim.site_pos(0, "base"), lambda: sim.body_pose(1, "base")):
        with pytest.raises(ValueError, match="sim.member"):
            call()
    with pytest.raises(KeyError, match="no member"):
        sim.member("c")


# --- tasks and validation ------------------------------------------------------------------------------------------------


def test_a_task_runs_several_robots_only_when_its_provider_says_so():
    from types import SimpleNamespace

    from robotenv.config import get_task_provider
    from robotenv.envs import multi_robot_problems

    cfg = two_arms().resolve()
    single_robot_provider = SimpleNamespace()  # no supports_multi_robot: a task written for one robot
    (problem,) = multi_robot_problems(cfg, single_robot_provider)
    assert problem.path == "task" and "supports_multi_robot" in problem.message
    assert multi_robot_problems(cfg, SimpleNamespace(supports_multi_robot=True)) == []
    assert multi_robot_problems(BaseEnvConfig().resolve(), single_robot_provider) == []  # one robot: nothing to say
    for name in ("robosuite", "workbenchmark"):  # the shipped tasks written for one arm say no
        assert not getattr(get_task_provider(name), "supports_multi_robot", False)


def test_the_empty_task_runs_several_robots():
    assert make_env(two_arms().resolve()).task is not None


def test_an_external_members_problems_name_the_member():
    from robotenv.robot import ExternalJoint

    toy = get_robot_provider("toyrobot")
    good = toy.describe("arm3")
    bad = type(good)(**{**{f: getattr(good, f) for f in good.__dataclass_fields__},
                        "joints": (*good.joints[:-1], ExternalJoint("nope", None, 10.0)), "home_qpos": good.home_qpos})
    m = MultiRobot({"p": arm(2), "x": bad})
    cfg = BaseEnvConfig().robot(m).task(mount=MultiMount({"p": at(0.0), "x": at(2.0)})).control(gains=FixedGains(60.0, 6.0)).resolve()
    with pytest.raises(ConfigError) as e:
        make_env(cfg)
    assert "robot.x" in str(e.value) and "nope" in str(e.value)


def test_the_camera_frames_every_member():
    from robotenv.viz import workspace_points

    pts = workspace_points(two_arms().resolve(), n_samples=64)
    assert pts[:, 0].min() < 0.0 + 0.1 and pts[:, 0].max() > 2.0  # both bases, 2 m apart, and their reach
    alone = workspace_points(BaseEnvConfig().robot(arm(3)).task(mount=at(0.0)).resolve(), n_samples=64)
    assert len(pts) > len(alone)
