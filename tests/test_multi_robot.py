"""``MultiRobot``: a mobile robot and a stationary arm (or any named set of robots) in one config, one mount each."""

from dataclasses import replace

import pytest

from robotenv.config import (
    BaseEnvConfig,
    ConfigError,
    EndEffectorRef,
    EnvConfig,
    ExternalJoint,
    ExternalRobot,
    FixedGains,
    MobileMount,
    Mount,
    MultiControl,
    MultiMount,
    MultiRobot,
    NativeGains,
    Pose,
    chain,
    robot_from_dict,
    snapped,
    world_mount,
    world_mounts,
)
from robotenv.config.mount import check_mount_fits_robot, mount_from_dict
from robotenv.simulators.base import Capabilities, check_capabilities

ARM_KW = {"total_length": 0.9, "total_mass": 3.0, "radius": 0.03, "damping": 0.5, "armature": 0.01, "frictionloss": 0.0,
          "effort_limit": 50.0, "range": (-2.5, 2.5)}


def arm(n=3):
    """A parametric arm (a stationary one: no floating base)."""
    return chain(n=n, axes=("zyy"[:n] if n <= 3 else "z" * n), **ARM_KW)


def rover(kind="position"):
    """A mobile robot: a model with a free root joint (``home_root`` set), two driven wheel joints."""
    return ExternalRobot(
        provider="toyrobot", name="rover", entry="rover.xml", source="abc",
        joints=(ExternalJoint("wheel_l", None, 5.0), ExternalJoint("wheel_r", None, 5.0)), home_qpos=(0.0, 0.0),
        home_root=Pose((0, 0, 0.1), (1, 0, 0, 0)), keyframe=None, end_effector=None, actuator_kind=kind,
    )


def fixed_ext(kind="position"):
    return ExternalRobot(
        provider="toyrobot", name="arm3", entry="arm3.xml", source="abc",
        joints=(ExternalJoint("j1", (-2.0, 2.0), 40.0), ExternalJoint("j2", (-1.5, 1.5), 30.0)), home_qpos=(0.1, -0.2),
        home_root=None, keyframe=None, end_effector=EndEffectorRef(site="ee", body=None, offset=Pose.identity()),
        actuator_kind=kind,
    )


def multi():
    return MultiRobot({"base": rover(), "arm": arm()})


def err(fn, *a, **k):
    with pytest.raises(ConfigError) as e:
        fn(*a, **k)
    return e.value


# --- the type ------------------------------------------------------------------------------------------------------


def test_members_keep_their_order_and_give_the_joint_layout():
    m = multi()
    assert m.names == ("base", "arm") and len(m) == 2 and "arm" in m and "x" not in m
    assert m["arm"] == arm()
    assert m.n == 2 + 3
    assert m.joint_slices == {"base": slice(0, 2), "arm": slice(2, 5)}
    with pytest.raises(KeyError, match="no member"):
        m["nope"]


def test_mapping_and_pairs_are_the_same_robot():
    assert MultiRobot({"base": rover(), "arm": arm()}) == MultiRobot((("base", rover()), ("arm", arm())))


@pytest.mark.parametrize(
    "members, path",
    [
        ({"only": arm()}, "members"),  # one robot is not a multi-robot
        ({}, "members"),
        ({"a b": arm(), "c": arm()}, r"members\[0\]"),  # not an identifier
        ({"1a": arm(), "c": arm()}, r"members\[0\]"),
        ({"a": arm(), "b": "not a robot"}, r"members\.b"),
        ({"a": arm(), "b": MultiRobot({"x": arm(), "y": arm()})}, r"members\.b"),  # no nesting
        (7, "members"),
        ((("a", arm()), ("a", arm())), r"members\[1\]"),  # duplicate name
        ((("a", arm()), ("b",)), r"members\[1\]"),
    ],
)
def test_invalid_members_name_the_path(members, path):
    with pytest.raises(ConfigError, match=f"^{path}"):
        MultiRobot(members)


def test_label_must_be_a_string():
    assert err(MultiRobot, {"a": arm(), "b": arm()}, label=3).path == "label"


def test_round_trip_through_robot_from_dict():
    m = MultiRobot({"base": rover(), "arm": arm()}, label="pick station")
    again = robot_from_dict(m.to_dict())
    assert again == m and again.label == "pick station"
    assert m.to_dict()["kind"] == "multi_robot"


@pytest.mark.parametrize(
    "mutate, path",
    [
        (lambda d: d.update(members="x"), "members"),
        (lambda d: d.update(members={"a": 1}), "members"),  # a list of {name, robot}, not a mapping
        (lambda d: d["members"][0].update(robot={"kind": "multi_robot", "members": []}), "members[0].robot.kind"),
        (lambda d: d["members"][1].update(robot={"kind": "nope"}), "members[1].robot.kind"),
        (lambda d: d["members"].__setitem__(0, 1), "members[0]"),
        (lambda d: d["members"][0].pop("name"), "members[0]"),  # check_keys names the dict that lacks the key
        (lambda d: d.update(extra=1), ""),
        (lambda d: d["members"].pop(), "members"),  # one member left
    ],
)
def test_malformed_dicts_are_rejected_with_a_path(mutate, path):
    d = multi().to_dict()
    mutate(d)
    assert err(robot_from_dict, d).path == path


def test_hash_depends_on_order_names_and_members_but_not_the_label():
    a, b = rover(), arm()
    base = MultiRobot({"base": a, "arm": b})
    assert base.config_hash == MultiRobot({"base": a, "arm": b}, label="x").config_hash
    assert base.config_hash != MultiRobot({"arm": b, "base": a}).config_hash  # order = joint order
    assert base.config_hash != MultiRobot({"mobile": a, "arm": b}).config_hash
    assert base.config_hash != MultiRobot({"base": a, "arm": arm(2)}).config_hash
    assert base.config_hash != a.config_hash and base.full_hash.startswith(base.config_hash)


def test_repr_lists_every_member():
    text = repr(multi())
    assert text.startswith("MultiRobot  n=5") and "base:" in text and "arm:" in text and "ExternalRobot" in text


def test_it_reads_like_a_mapping_of_names():
    m = multi()
    assert list(m) == ["base", "arm"] and dict(zip(m, m.robots)) == dict(m.members)
    mm = snapped(m)
    assert list(mm) == ["base", "arm"] and len(mm) == 2 and "arm" in mm


def test_explain_prints_the_multi_robot_on_one_row():
    text = cfg_for().explain()
    row = next(line for line in text.splitlines() if line.lstrip().startswith("robot "))
    assert "MultiRobot(base=ExternalRobot(toyrobot/rover" in row and "arm=ParametricArm(n=3" in row
    assert all("ParametricArm  n=" not in line for line in text.splitlines())  # no multi-line repr in the table


def test_explain_shows_the_licence_of_each_external_member():
    from types import SimpleNamespace

    from robotenv.config import register_robot_provider, unregister_robot_provider

    unused = lambda *a, **k: None  # engine side: not called here
    stand_in = SimpleNamespace(names=lambda: ("rover",), license=lambda name: "MIT", describe=unused, spec=unused,
                               validate=lambda robot, simulator: [], kinematics=unused)
    register_robot_provider("licensed", stand_in, replace=True)
    try:
        r = replace(rover(), provider="licensed")
        text = cfg_for(MultiRobot({"base": r, "arm": arm()})).explain()
        line = next(x for x in text.splitlines() if x.lstrip().startswith("robot.license"))
        assert "base: MIT" in line and "arm" not in line  # the parametric arm has no licence to show
        assert "robot.license" not in cfg_for().explain()  # no member reports one
    finally:
        unregister_robot_provider("licensed")


def test_kinematics_ask_for_one_member():
    import numpy as np

    from robotenv.config import kinematics as kin

    m = multi()
    with pytest.raises(TypeError, match=r"pass robot\[name\]"):
        kin.forward_ee_batch(m, np.zeros((1, m.n)))
    with pytest.raises(TypeError, match=r"pass robot\[name\]"):
        kin.sample_joint_positions(m, 2, np.random.default_rng(0))
    assert kin.forward_ee_batch(m["arm"], np.zeros((1, 3))).shape == (1, 3)


# --- mounts --------------------------------------------------------------------------------------------------------


def test_multi_mount_round_trips_and_validates():
    mm = MultiMount({"base": MobileMount((1, 2), 0.3), "arm": Mount(Pose((0.5, 0, 0), (1, 0, 0, 0)))})
    assert mount_from_dict(mm.to_dict()) == mm
    assert mount_from_dict({"mounts": mm.to_dict()["mounts"]}) == mm  # the kind is inferred, as for {"offset": ...}
    assert repr(mm).startswith("MultiMount({'base': MobileMount(")
    assert mm.names == ("base", "arm") and mm["base"] == MobileMount((1, 2), 0.3)
    with pytest.raises(ConfigError, match="at least two"):
        MultiMount({"a": Mount()})
    with pytest.raises(ConfigError, match=r"^mounts\.a"):
        MultiMount({"a": Pose.identity(), "b": Mount()})
    with pytest.raises(ConfigError, match=r"^mounts\.a"):
        MultiMount({"a": MultiMount({"x": Mount(), "y": Mount()}), "b": Mount()})
    with pytest.raises(ConfigError, match="duplicate"):
        MultiMount((("a", Mount()), ("a", Mount())))


def test_snapped_gives_each_member_its_own_kind_of_mount():
    mm = snapped(multi())
    assert isinstance(mm, MultiMount)
    assert mm["base"] == MobileMount() and mm["arm"] == Mount()


def test_mounts_must_fit_the_members():
    m = multi()
    check_mount_fits_robot(snapped(m), m)
    assert err(check_mount_fits_robot, Mount(), m).path == "task.mount"
    assert err(check_mount_fits_robot, MultiMount({"base": MobileMount(), "oops": Mount()}), m).path == "task.mount"
    wrong = MultiMount({"base": Mount(), "arm": Mount()})  # the rover floats: it needs a MobileMount
    assert err(check_mount_fits_robot, wrong, m).path == "task.mount.base"
    assert err(check_mount_fits_robot, MultiMount({"base": MobileMount(), "arm": MobileMount()}), m).path == "task.mount.arm"
    e = err(check_mount_fits_robot, snapped(m), arm())  # a MultiMount does not fit one robot
    assert "MultiRobot" in e.reason


def test_mounts_follow_the_order_of_the_members():
    """The order is hashed, so there is one way to write it."""
    m = multi()
    e = err(check_mount_fits_robot, MultiMount({"arm": Mount(), "base": MobileMount()}), m)
    assert e.path == "task.mount" and "order" in e.reason


def test_a_multi_mount_has_no_single_pose():
    from robotenv.config.mount import mount_in, mount_pose

    mm = MultiMount({"base": MobileMount((1.0, 0.0)), "arm": Mount()})
    with pytest.raises(TypeError, match="one pose per member"):
        mount_pose(mm)
    with pytest.raises(TypeError, match="one pose per member"):
        mount_in(Pose.identity(), mm)
    assert mount_pose(mm["arm"]) == Pose.identity()


# --- the environment config ----------------------------------------------------------------------------------------


def cfg_for(m=None, **kw):
    # gains other than the defaults: from_dict tells written fields from defaults by value
    return BaseEnvConfig().robot(m or multi()).control(gains=FixedGains(50.0, 5.0), **kw)


def test_builder_resolves_a_multi_robot_with_snapped_mounts():
    cfg = cfg_for().resolve()
    assert isinstance(cfg.robot, MultiRobot) and isinstance(cfg.task.mount, MultiMount)
    assert cfg.task.mount.names == cfg.robot.names


def test_env_config_round_trips_and_hashes_the_members_and_their_mounts():
    cfg = cfg_for().resolve()
    assert EnvConfig.from_dict(cfg.to_dict()) == cfg
    moved = replace(cfg, task=replace(cfg.task, mount=MultiMount({"base": MobileMount((1, 0)), "arm": Mount()})))
    assert moved.env_hash != cfg.env_hash and moved.robot.config_hash == cfg.robot.config_hash
    other = cfg_for(MultiRobot({"base": rover(), "arm": arm(2)})).resolve()
    assert other.env_hash != cfg.env_hash


def test_builder_serializes_and_loads_a_multi_robot():
    b = cfg_for()
    assert BaseEnvConfig.from_dict(b.to_dict()).resolve() == b.resolve()


def test_every_member_has_its_own_base_and_none_is_primary():
    cfg = cfg_for().resolve()
    cfg = replace(cfg, task=replace(cfg.task, mount=MultiMount({"base": MobileMount((1.0, 2.0), 0.0), "arm": Mount(Pose((0.5, 0, 0), (1, 0, 0, 0)))})))
    poses = world_mounts(cfg)
    assert list(poses) == ["base", "arm"]
    assert poses["base"].pos[:2] == pytest.approx((1.0, 2.0)) and poses["arm"].pos[0] == pytest.approx(0.5)
    with pytest.raises(TypeError, match=r"world_mounts\(cfg\)\[name\]"):
        world_mount(cfg)
    with pytest.raises(TypeError, match="world_mounts"):
        world_mount(cfg.task)  # a TaskConfig alone has the MultiMount too
    with pytest.raises(TypeError, match="MultiRobot"):
        world_mounts(BaseEnvConfig().resolve())


def test_gain_lengths_count_the_joints_of_all_members():
    n = multi().n
    ok = cfg_for().control(gains=FixedGains(tuple([60.0] * n), tuple([6.0] * n)))
    ok.resolve()
    bad = cfg_for().control(gains=FixedGains(tuple([60.0] * 3), 6.0))  # 3 values for 5 joints
    assert "control.gains.kp" in str(err(bad.resolve))


def test_native_gains_need_every_member_to_be_an_external_robot():
    e = err(BaseEnvConfig().robot(multi()).control(gains=NativeGains()).resolve)
    assert "NativeGains" in str(e) and "arm" in str(e)  # the parametric arm has no actuators of its own


def test_unwritten_gains_are_native_when_every_member_is_external_and_the_mode_fits_all():
    m = MultiRobot({"base": rover("velocity"), "arm": fixed_ext("position")})
    e = err(BaseEnvConfig().robot(m).control(gains=NativeGains(), mode="joint_vel", action_scale=0.5).resolve)
    assert "does not fit" in str(e)  # the arm's position actuators do not take velocity commands
    same = MultiRobot({"base": rover("position"), "arm": fixed_ext("position")})
    cfg = BaseEnvConfig().robot(same).resolve()
    assert isinstance(cfg.control.gains, NativeGains)
    mixed = BaseEnvConfig().robot(multi()).resolve()  # each member as if alone: native for the rover, fixed for the arm
    assert isinstance(mixed.control, MultiControl)
    assert isinstance(mixed.control["base"].gains, NativeGains) and isinstance(mixed.control["arm"].gains, FixedGains)


def test_a_single_robot_config_is_unchanged():
    one = BaseEnvConfig().resolve()
    assert not isinstance(one.task.mount, MultiMount)
    assert robot_from_dict(one.robot.to_dict()) == one.robot


# --- the simulators say no, in one line, until the engine side exists ---------------------------------------------------


def test_capability_check_names_the_robot_kind():
    caps = Capabilities(
        control_modes=frozenset({"joint_pos_delta"}), devices=frozenset({"cpu"}),
        robot_kinds=frozenset({"parametric", "external"}), integrators=frozenset({"implicitfast"}),
    )
    problems = check_capabilities(cfg_for().resolve(), caps, "mujoco")
    assert any(p.path == "robot" and "'multi'" in p.message for p in problems)


def test_a_goal_task_rejects_several_robots():
    """A target region is in one robot's base frame; with several robots there is no such frame (no primary member)."""
    from robotenv.config import OwnReachable, TaskConfig
    from tests.toy_provider.framed import FramedParams

    mm = MultiMount({"base": MobileMount(), "arm": Mount()})
    e = err(TaskConfig, FramedParams("reach", 0.0, False), 10, 0.02, OwnReachable(), mm)
    assert e.path == "target_region" and "several robots" in e.reason
    TaskConfig(FramedParams("reach", 0.0, False), 10, 0.02, OwnReachable(), Mount())  # one robot: unchanged



# --- per-member control ------------------------------------------------------------------------------------------------


def two_controls(base=None, arm=None):
    from robotenv.config import ControlConfig

    return MultiControl({
        "base": base or ControlConfig("joint_vel", NativeGains(), 0.5),
        "arm": arm or ControlConfig("joint_pos_delta", FixedGains(60.0, 6.0), 0.05),
    })


def test_multi_control_round_trips_and_validates():
    from robotenv.config import ControlConfig, control_from_dict

    mc = two_controls()
    assert control_from_dict(mc.to_dict()) == mc and mc.names == ("base", "arm") and list(mc) == ["base", "arm"]
    assert mc.modes == ("joint_vel", "joint_pos_delta") and mc["arm"].action_scale == 0.05
    assert control_from_dict({"controls": mc.to_dict()["controls"]}) == mc  # the kind is inferred
    one = ControlConfig("joint_pos_abs", FixedGains(1.0, 0.1), None)
    assert control_from_dict(one.to_dict()) == one
    assert err(MultiControl, {"a": one}).path == "controls"
    assert err(MultiControl, {"a": one, "b": "x"}).path == "controls.b"
    assert err(MultiControl, (("a", one), ("a", one))).path == "controls[1]"
    assert err(control_from_dict, {"kind": "nope"}).path == "kind"
    assert "MultiControl(base=ControlConfig('joint_vel'" in mc._oneline()


def test_each_member_is_driven_by_its_own_control():
    rover_v = MultiRobot({"base": rover("velocity"), "arm": arm()})
    cfg = BaseEnvConfig().robot(rover_v).control(two_controls()).resolve()
    assert isinstance(cfg.control, MultiControl) and cfg.control["base"].mode == "joint_vel"
    assert EnvConfig.from_dict(cfg.to_dict()) == cfg
    b = BaseEnvConfig().robot(rover_v).control(two_controls())
    assert BaseEnvConfig.from_dict(b.to_dict()).resolve() == cfg  # a MultiControl survives the builder's files


def test_multi_control_must_fit_each_member():
    from robotenv.config import ControlConfig

    rover_v = MultiRobot({"base": rover("velocity"), "arm": arm()})
    b = BaseEnvConfig().robot(rover_v)
    e = err(b.control(two_controls(base=ControlConfig("joint_pos_abs", NativeGains(), None))).resolve)
    assert "control.base.mode" in str(e)  # the rover's velocity actuators take joint_vel only
    e = err(b.control(two_controls(arm=ControlConfig("joint_pos_abs", NativeGains(), None))).resolve)
    assert "control.arm.gains" in str(e)  # a parametric arm has no actuators of its own
    e = err(b.control(two_controls(arm=ControlConfig("joint_pos_abs", FixedGains((1.0, 1.0), 0.1), None))).resolve)
    assert "control.arm.gains.kp" in str(e) and "expected 3" in str(e)  # per joint of that member
    swapped = MultiControl({"arm": two_controls()["arm"], "base": two_controls()["base"]})
    assert "order" in str(err(b.control(swapped).resolve))
    assert "MultiControl is for a MultiRobot" in str(err(BaseEnvConfig().robot(arm()).control(two_controls()).resolve))


def test_keywords_after_a_multi_control_start_from_the_default_control():
    b = BaseEnvConfig().robot(multi()).control(two_controls()).control(mode="joint_pos_abs", gains=FixedGains(9.0, 1.0))
    c = b.resolve().control
    assert c.mode == "joint_pos_abs" and c.gains == FixedGains(9.0, 1.0)
    with pytest.raises(ConfigError, match="cannot be combined"):
        BaseEnvConfig().control(two_controls(), mode="joint_pos_abs")


def test_repr_shows_explicit_and_inferred_member_controls():
    for cfg, source in [(BaseEnvConfig().control(two_controls()), "set"),
                        (BaseEnvConfig().robot(multi()), "default (robot)")]:
        text = repr(cfg)
        assert f"  control  [{source}]\n    MultiControl" in text
        assert "base:" in text and "arm:" in text
        assert "MultiControl" in cfg._repr_html_()


def test_explain_shows_a_multi_control_on_one_row():
    text = BaseEnvConfig().robot(MultiRobot({"base": rover("velocity"), "arm": arm()})).control(two_controls()).explain()
    row = next(line for line in text.splitlines() if line.lstrip().startswith("control "))
    assert "MultiControl(base=ControlConfig('joint_vel'" in row and "[set]" in row


def test_capability_check_names_each_members_mode():
    caps = Capabilities(
        control_modes=frozenset({"joint_pos_delta"}), devices=frozenset({"cpu"}),
        robot_kinds=frozenset({"parametric", "external", "multi"}), integrators=frozenset({"euler"}),
    )
    cfg = BaseEnvConfig().robot(MultiRobot({"base": rover("velocity"), "arm": arm()})).control(two_controls()).resolve()
    paths = [p.path for p in check_capabilities(cfg, caps, "x")]
    assert "control.base.mode" in paths and "control.arm.mode" not in paths


# --- collision options -------------------------------------------------------------------------------------------------


def test_collision_options_round_trip_and_keep_single_robot_hashes():
    from robotenv.config import MujocoOptions

    assert MujocoOptions(self_collision=False).to_dict() == {"self_collision": False}  # unchanged: hashes too
    o = MujocoOptions(self_collision={"arm": True}, member_collision=False)
    assert o.to_dict() == {"self_collision": {"arm": True}, "member_collision": False}
    assert MujocoOptions.from_dict(o.to_dict()) == o and o.self_collision_by_member == {"arm": True}
    assert MujocoOptions(self_collision=True).self_collision_by_member == {}
    for bad, path in (({"arm": 1}, "self_collision.arm"), ({}, "self_collision"), ({"a b": True}, r"self_collision[0]"), ("x", "self_collision")):
        assert err(MujocoOptions, self_collision=bad).path == path
    assert err(MujocoOptions, self_collision=False, member_collision=None).path == "member_collision"


def test_collision_options_name_members_of_the_robot():
    from robotenv.config import MujocoOptions

    ok = cfg_for().sim(options=MujocoOptions(self_collision={"arm": True}, member_collision=False)).resolve()
    assert ok.sim.options.member_collision is False
    e = err(cfg_for().sim(options=MujocoOptions(self_collision={"nope": True})).resolve)
    assert "sim.options.self_collision" in str(e) and "nope" in str(e)
    single = BaseEnvConfig()
    assert "MultiRobot" in str(err(single.sim(options=MujocoOptions(self_collision={"x": True})).resolve))
    assert "member_collision" in str(err(single.sim(options=MujocoOptions(self_collision=False, member_collision=False)).resolve))
