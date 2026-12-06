# Robot: `ParametricArm` and `ExternalRobot`

A robot is a **frozen, validated, hashable value**. It has no pose and knows nothing about a simulator: where the base stands is
`TaskConfig.mount`, and everything that changes how it is driven is in [`ControlConfig`](control.md) and [`SimConfig`](sim.md).
Two consequences: the same arm object can be dropped into any scene, and `robot_hash` identifies the embodiment alone.

Everything on this page is numpy only (`robotenv.robot`, re-exported by `robotenv.config`).

```python
import numpy as np

from robotenv.config import (
    CameraMount, Capsule, ConfigError, EndEffectorRef, ExternalJoint, ExternalRobot, JointSpec, LinkSpec, ParametricArm, Pose, Segment,
    TwoFingerGripper, chain, kinematics as kin, register_robot_provider, robot_from_dict, unregister_robot_provider,
)
```

## `chain()`: the usual way to get an arm

`chain` builds a serial arm of `n` hinge joints with capsule links. At `q = 0` the arm lies straight along +x of the base frame.

```python
arm = chain(
    n=3, axes="zyy",                       # one letter (x, y, z) or one vector per joint; no cycling
    total_length=0.9, total_mass=3.0,      # split evenly over the links ...
    radius=0.03, damping=0.5, armature=0.01, frictionloss=0.0, effort_limit=50.0,
    range=(-2.5, 2.5),                     # rad; None = unlimited, or one (lo, hi) / None per joint
)
assert arm.n == 3
assert [s.link.tip_offset[0] for s in arm.segments] == [0.3, 0.3, 0.3]
assert abs(sum(s.link.mass for s in arm.segments) - 3.0) < 1e-12
```

| argument | meaning |
|---|---|
| `n`, `axes` | number of joints; the axis of each (`"zyy"` or a sequence of 3-vectors; the length must be `n`) |
| `link_length` **or** `total_length` | exactly one: metres per link (scalar or per link) or the total, divided by `n` |
| `mass` **or** `total_mass` | exactly one, the same way (kg) |
| `radius`, `damping`, `armature`, `frictionloss`, `effort_limit` | scalar (every joint) or one value per joint; all required |
| `range` | `None`, one `(lo, hi)` for every joint, or `n` entries (each `None` or `(lo, hi)`) |
| `home_qpos` | start posture, default zeros; must lie inside the ranges |
| `end_effector` | a `Pose` relative to the last link's end frame, default identity |
| `gripper`, `tool` | optional, at most one; see below |
| `label` | free text, **not** hashed |

There are no defaults for the physical parameters: you state every number. (The builder layer, [`BaseEnvConfig`](base-env.md), is where defaults live.)

Holding `total_length` and `total_mass` fixed while `n` changes keeps reach and mass the same across a family of embodiments, so what differs is the
distribution of joints, not the size of the arm.

## The data model

`ParametricArm` is a tuple of `Segment(joint, link)` plus `home_qpos`, `end_effector`, `tool`, `gripper`, `label` and `schema_version` (only `1` exists).

| class | fields | rules |
|---|---|---|
| `JointSpec` | `axis`, `range`, `damping`, `armature`, `frictionloss`, `effort_limit` | axis is normalised and non-zero; `range` is `None` or `lo < hi`; damping, armature, friction loss `>= 0`; effort limit `> 0` |
| `LinkSpec` | `joint_frame`, `tip_offset`, `mass`, `geometry`, `inertia` | `joint_frame` is a `Pose` relative to the previous link's end frame; `tip_offset` is where this link's end frame sits in the link frame; mass `> 0`; `inertia` is `None` (derived from the capsule and the mass) or three principal moments `> 0` |
| `Capsule` | `radius` | `> 0`; the capsule runs from the link origin to `tip_offset` |
| `Pose` | `pos`, `quat` | quaternion `(w, x, y, z)`, normalised; `q` and `-q` are stored the same way |

Joints are hinges only, links are capsules only. Build an arm by hand when `chain` is too regular (a different `joint_frame` per link, explicit inertia):

```python
seg = Segment(
    joint=JointSpec(axis=(0, 0, 1), range=(-1.0, 1.0), damping=0.5, armature=0.01, frictionloss=0.0, effort_limit=40.0),
    link=LinkSpec(joint_frame=Pose.identity(), tip_offset=(0.4, 0.0, 0.0), mass=1.2, geometry=Capsule(0.03), inertia=None),
)
one = ParametricArm(schema_version=1, segments=(seg,), home_qpos=(0.0,), end_effector=Pose.identity(), tool=None)
assert one.n == 1
```

## Gripper and tool

`TwoFingerGripper` is a parametric parallel gripper with one degree of freedom, the opening `w` in `[0, 2 * stroke]`. It is part of the arm's identity
(hashed) and is **built by the CPU MuJoCo simulator**, which adds one action dimension (the opening, `[-1, 1]` mapped to `[0, max_opening]` in every control mode) and a `proprio/gripper`
observation. The Warp simulator does not build grippers yet and reports `robot.gripper` as a problem.

```python
g = TwoFingerGripper.default(stroke=0.05)           # keyword arguments replace fields; see the class for the defaults
gripped = chain(3, "zyy", total_length=0.9, total_mass=3.0, radius=0.03, damping=0.5, armature=0.01,
                frictionloss=0.0, effort_limit=50.0, gripper=g)
assert g.max_opening == 0.1 and g.tcp_offset == (0.09, 0.0, 0.0)
assert gripped.config_hash != arm.config_hash
```

`ToolSpec(gripper, mount_pos, mount_quat)` names a gripper by string. It is stored and hashed but the simulators ignore it. Giving both a `gripper` and a `tool` is an error.

## Identity: serialization and hashing

```python
d = arm.to_dict()
assert ParametricArm.from_dict(d) == arm                      # exact round trip (JSON-able: lists, numbers, None)

relabeled = chain(3, "zyy", total_length=0.9, total_mass=3.0, radius=0.03, damping=0.5, armature=0.01,
                  frictionloss=0.0, effort_limit=50.0, range=(-2.5, 2.5), label="my arm")
assert relabeled.config_hash == arm.config_hash                # the label is metadata
assert len(arm.config_hash) == 12 and arm.full_hash.startswith(arm.config_hash)
```

`config_hash` is the first 12 hex characters of the SHA-256 of the canonical JSON (sorted keys, floats rounded to 12 significant digits, `-0.0` as `0.0`, label
left out). The same embodiment therefore hashes the same across machines and float noise below 1e-12. Changing any physical number, the home posture, the gripper or the tool changes it.
`env.robot_hash` of a built environment is this value.

## Errors

Every constructor validates and raises `ConfigError`, a `ValueError` whose `.path` names the offending field and `.reason` says why.

```python
def error_of(build):
    try:
        build()
    except ConfigError as e:
        return e
    raise AssertionError("no error")

base = dict(radius=0.03, damping=0.5, armature=0.01, frictionloss=0.0, effort_limit=50.0)
assert error_of(lambda: chain(0, "", total_length=1.0, total_mass=1.0, **base)).path == "n"
assert error_of(lambda: chain(2, "zy", total_length=1.0, link_length=0.5, total_mass=1.0, **base)).path == "link_length/total_length"
assert error_of(lambda: chain(2, "zq", total_length=1.0, total_mass=1.0, **base)).path == "axes[1]"
assert error_of(lambda: chain(2, "zy", total_length=1.0, total_mass=1.0, home_qpos=(0.0, 9.0), range=(-1.0, 1.0), **base)).path == "home_qpos[1]"
assert error_of(lambda: JointSpec((0, 0, 0), None, 0.0, 0.0, 0.0, 1.0)).path == "axis"
```

Errors raised while a larger config is being parsed carry the full dotted path (`robot.segments[1].joint.range`).

## Cameras

A robot can carry cameras. `CameraMount(name, parent, pose, fovy=45.0)` fixes a camera to a frame of the robot: `pose` is the camera frame in the
`parent` frame, with MuJoCo's convention (the camera looks along its `-z` axis, `+y` is up in the image); `fovy` is the vertical field of view in degrees.
`parent` is `"base"` (the mount frame; any robot), `"ee"` or `"link_{i}"` (a `ParametricArm`), or the name of a body of the model (an `ExternalRobot`).
Cameras are part of the robot's identity (hashed), but a robot without cameras hashes as it did before. Names must be distinct and not one of the scene views
(`iso`, `front`, `side`, `top`). `chain(..., cameras=[...])` and `Chain(cameras=[...])` take them.

```python
wrist = CameraMount("wrist", "ee", Pose((0.0, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0)), fovy=60.0)
seeing = chain(3, "zyy", total_length=0.9, total_mass=3.0, radius=0.03, damping=0.5, armature=0.01,
               frictionloss=0.0, effort_limit=50.0, cameras=[wrist])
assert seeing.cameras == (wrist,) and seeing.config_hash != arm.config_hash
assert error_of(lambda: chain(3, "zyy", total_length=0.9, total_mass=3.0, radius=0.03, damping=0.5, armature=0.01,
                              frictionloss=0.0, effort_limit=50.0,
                              cameras=[CameraMount("c", "link_7", Pose.identity())])).path == "cameras[0].parent"
```

The CPU MuJoCo simulator adds each one as a model camera under its own name, so `env.render(i, camera="wrist")` shows its view (any `size`). The Warp
simulator compiles the same model, and its `render` takes the same names. Cameras are not observations: nothing is added to the observation or action spaces.

## Forward kinematics

`robotenv.config.kinematics` is a pure-numpy oracle, independent of any simulator: the tests compare every simulator against it.

```python
fk = kin.forward(arm, np.zeros(3))
assert np.allclose(fk.ee[:3, 3], [0.9, 0.0, 0.0])               # straight along +x
base = Pose((0.5, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0))
assert np.allclose(kin.forward(arm, np.zeros(3), base).ee[:3, 3], [1.4, 0.0, 1.0])   # base = the task's mount
q = kin.sample_joint_positions(arm, 5, np.random.default_rng(0))                     # uniform in the ranges
assert kin.forward_ee_batch(arm, q).shape == (5, 3)
```

Convention: `T_0 = base`; for each segment `F_i = T_i · joint_frame_i`, `L_i = F_i · Rot(axis_i, q_i)`, `tip_i = L_i · Pose(tip_offset_i)`, `T_{i+1} = tip_i`;
`ee = T_n · end_effector`. Without `base` the poses are in the robot's base frame.

## `ExternalRobot`: a model that lives elsewhere

A `ParametricArm` is generated from numbers. An `ExternalRobot` **refers** to a model that already exists, for baselines such as a stock Panda
from MuJoCo Menagerie. It holds no model, only what the config layer must know without opening one, so it stays numpy only, frozen, validated and hashable
like the arm. Its dict has `"kind": "external_robot"`; `robot_from_dict` reads either kind.

| field | meaning |
|---|---|
| `provider`, `name`, `entry` | the [robot provider](#robot-providers) (a namespace such as `menagerie`), the robot within it, the model file within the robot |
| `source` | a content id the provider vouches for (Menagerie: the git tree id of the model directory). **Hashed**: a changed model is a different robot |
| `joints` | the joints a `ControlConfig` drives, in order, each an `ExternalJoint(name, range, effort_limit)`; `n = len(joints)`. A joint the model has but `joints` omits (a finger) is not controlled |
| `home_qpos` | one value per joint, inside its range |
| `home_root` | for a model with a free root: the root body at home in the model's world frame; else `None` |
| `keyframe` | the model keyframe that sets the state of the joints that are not driven, or `None` |
| `end_effector` | an `EndEffectorRef`: an existing `site`, or a `body` plus an `offset`; exactly one of the two. `None` for a robot without one |
| `actuator_kind` | the model's own actuators on `joints`: `position`, `torque`, `velocity` or `mixed` |
| `label` | free text, **not** hashed |

A provider's `describe` reads the model and returns these numbers; a config can also be written by hand, as here (the provider below is a stand-in, which
is all the config side needs).

```python
from types import SimpleNamespace

# a provider that only names a robot: enough for the config side (the engine-side methods are not called)
stand_in = SimpleNamespace(names=lambda: ("arm",), describe=None, spec=None, validate=lambda robot, simulator: [], kinematics=None)
register_robot_provider("demo", stand_in, replace=True)

panda_like = ExternalRobot(
    provider="demo", name="arm", entry="arm.xml", source="3f9a2c",
    joints=(ExternalJoint("j1", (-2.9, 2.9), 87.0), ExternalJoint("j2", (-1.7, 1.7), 87.0)),
    home_qpos=(0.0, -0.5), home_root=None, keyframe="home",
    end_effector=EndEffectorRef(site="ee", body=None, offset=Pose.identity()), actuator_kind="position",
)
assert panda_like.n == 2
assert robot_from_dict(panda_like.to_dict()) == panda_like                  # the kind picks the class
assert ExternalRobot.from_dict(panda_like.to_dict()).full_hash == panda_like.full_hash
changed = ExternalRobot.from_dict({**panda_like.to_dict(), "source": "7be104"})
assert changed.config_hash != panda_like.config_hash                         # a changed model is another robot
assert ExternalRobot.from_dict({**panda_like.to_dict(), "label": "baseline"}).config_hash == panda_like.config_hash
```

Validation raises `ConfigError` with a path, as for the arm: `provider` must be registered, `joints` non-empty with unique names, `home_qpos` inside the ranges,
`actuator_kind` one of the four, `EndEffectorRef` with exactly one of `site` and `body` (and an identity `offset` for a site).

```python
def error_of(build):
    try:
        build()
    except ConfigError as e:
        return e
    raise AssertionError("no error")

assert error_of(lambda: ExternalRobot.from_dict({**panda_like.to_dict(), "provider": "nowhere"})).path == "provider"
assert error_of(lambda: ExternalRobot.from_dict({**panda_like.to_dict(), "home_qpos": [0.0, 9.0]})).path == "home_qpos[1]"
assert error_of(lambda: ExternalRobot.from_dict({**panda_like.to_dict(), "actuator_kind": "magic"})).path == "actuator_kind"
assert error_of(lambda: EndEffectorRef(site="ee", body="hand", offset=Pose.identity())).reason == "give exactly one of site and body"
assert error_of(lambda: robot_from_dict({"kind": "mystery"})).path == "kind"
```

What an `ExternalRobot` can do depends on its parts. By default it is driven with its own actuators and gains (`NativeGains`); `FixedGains` or `InertiaScaledGains` replace the actuators of the driven joints with ours (see [control](control.md#gains)). A simulator must list the kind `external` among its capabilities: the CPU MuJoCo simulator does ([how it runs one](../simulators.md#external-robots-on-the-cpu-simulator)); Warp does not yet, so `make_env` rejects it there.

### Robot providers

A robot provider owns a namespace, as a [task provider](../tasks/writing-a-provider.md) does. It is an object with five methods: `names()`; `describe(name, **options)`,
which reads the model and returns an `ExternalRobot`; `spec(robot)`, which returns an editable `mujoco.MjSpec` after checking the model against `robot.source`;
`validate(robot, simulator)`; and `kinematics(robot)`, which returns an oracle with `forward_ee_batch(q, base)` and `sample_joint_positions(num, rng)`. The last
three and `describe` are engine side: importing the provider imports no engine. Providers are found lazily, in this order of precedence:
`register_robot_provider(namespace, target)`, the entry-point group `robotenv.robot.providers`, then the subpackages of `robotenv.robot.providers`.
`list_robot_providers()` loads nothing; `get_robot_provider(namespace)` loads one. The core names no provider. The shipped providers are [`menagerie`](../robots/menagerie.md), [`maniskill`](../robots/maniskill.md) and [`grx`](../robots/grx.md).

`config.kinematics.forward_ee_batch` and `sample_joint_positions` accept an `ExternalRobot` and ask its provider for the oracle; without the engine they raise a
`ConfigError` that says what to install. `forward` (link frames) is for the `ParametricArm` only.

```python
unregister_robot_provider("demo")                                           # the stand-in was for this page
assert error_of(lambda: ExternalRobot.from_dict(panda_like.to_dict())).path == "provider"
```

## `MultiRobot`: several robots in one environment

`MultiRobot` holds two or more robots under names: a mobile robot and a stationary arm, two arms, and so on. Each member is a `ParametricArm` or an
`ExternalRobot`; a `MultiRobot` does not nest. Like its members it is frozen, validated, hashable and has no pose.

```python
from robotenv.config import BaseEnvConfig, MobileMount, Mount, MultiMount, MultiRobot, Pose, world_mount, world_mounts

register_robot_provider("demo", stand_in, replace=True)   # the stand-in provider again (the config side only needs the name)
rover = ExternalRobot(
    provider="demo", name="rover", entry="rover.xml", source="abc",
    joints=(ExternalJoint("wheel_l", None, 5.0), ExternalJoint("wheel_r", None, 5.0)), home_qpos=(0.0, 0.0),
    home_root=Pose((0.0, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0)),    # a floating base: the rover is mobile
    keyframe=None, end_effector=None, actuator_kind="position",
)
station = MultiRobot({"base": rover, "arm": chain(n=3, axes="zyy", total_length=0.9, total_mass=3.0, radius=0.03, damping=0.5,
                                                  armature=0.01, frictionloss=0.0, effort_limit=50.0, range=(-2.5, 2.5))})
assert station.names == ("base", "arm") and station.n == 2 + 3
assert station.joint_slices == {"base": slice(0, 2), "arm": slice(2, 5)}   # where each member sits in the joint vector
assert robot_from_dict(station.to_dict()) == station
```

- **Names** are identifiers and unique; the engine uses them as the prefix of a member's bodies, joints and actuators.
- **Order is identity.** It is the order of the concatenated joints (`n` is their sum, so per-joint `control.gains` read member by member) and of the hash. The hash covers the
  names and the member hashes; `label` is left out.
- **Where each member stands** is `TaskConfig.mount`, which is a `MultiMount` with one mount per name, in the order of the members: `Mount` for a fixed-base member,
  `MobileMount` for a floating-base one. The builder fills in `snapped(robot)` (every member on the scene's mount frame, so they overlap) until you write the mounts.
- **No member is special.** Each has its own base: `world_mounts(cfg)` gives every member's base in the world, and `world_mount(cfg)` (one base) raises for a
  `MultiRobot`. A target region is in one robot's base frame, so a goal task (one that takes `target_region`) rejects a `MultiRobot` for now.
- **Kinematics are per member**: `kinematics.forward_ee_batch` and `sample_joint_positions` take `station["arm"]`, not the `MultiRobot`.
- **Control** is one `ControlConfig` for all members or a [`MultiControl`](control.md#several-robots-multicontrol), one per member. `NativeGains` needs an
  `ExternalRobot` (a `ParametricArm` has no actuators of its own) and a mode that fits its actuators. With nothing in `control` written, the builder resolves each
  member as if it were alone.
- **Collisions** between members and within each are [simulator options](sim.md#mujocooptionsself_collision-member_collisiontrue) keyed by member name.

```python
cfg = BaseEnvConfig().robot(station).task(mount=MultiMount({"base": MobileMount((-1.0, 0.0)), "arm": Mount(Pose((0.5, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)))})).resolve()
poses = world_mounts(cfg)
assert list(poses) == ["base", "arm"] and poses["arm"].pos == (0.5, 0.0, 0.0)
assert cfg.robot.config_hash == station.config_hash
assert list(station) == ["base", "arm"] and station["arm"].n == 3                # it reads like a mapping of names
try:
    world_mount(cfg)                                                          # several robots have several bases
except TypeError as e:
    assert "world_mounts" in str(e)
else:
    raise AssertionError("world_mount accepted a MultiRobot")
unregister_robot_provider("demo")
```

The CPU simulator runs a `MultiRobot`: each member is compiled as it would be alone and attached under its name (`arm/joint_0`), with its own action block
([the contract](../simulators.md#several-robots-on-the-cpu-simulator)). Warp rejects it for now ("does not support robot kind 'multi'"), and so does every task that
is written for one robot.

## What the CPU MuJoCo simulator builds from it

The names are stable, so tasks and your own code can look things up: bodies `base` (at the mount), `link_{i}`; hinges `joint_{i}`; capsule geoms `geom_{i}`; actuators
`act_{i}`; the end effector is the site `ee`. With a gripper: joints `finger_joint_{0,1}`, actuator `act_gripper`, site `tcp`. Cameras are model cameras named as in the config. Robot geoms collide with the scene; they collide with
each other only if `MujocoOptions.self_collision` is true ([SimConfig](sim.md)). Mass and inertia come from the capsule unless the link gives explicit `inertia`.
