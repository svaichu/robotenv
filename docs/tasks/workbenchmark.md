# Workbenchmark LEGO assembly: `workbenchmark/<product>`

[Workbenchmark](https://workbenchmark.github.io/) ([source](https://github.com/WorkBenchMark/robot), Apache-2.0) is a LEGO assembly benchmark on MuJoCo: a *product* is a set of Duplo bricks and the pose each must
end up in on a 12 x 12 stud plate. `workbenchmark/<product>` takes the benchmark's scene (floor, table, plate, loose bricks), its product files, its seeded brick spawning and its scoring rule, and runs them in
the simulation named by `sim.simulator` with **your** robot, **your** control law and `SimConfig`'s time step. The benchmark's Panda, its ROS interfaces, its reference controller, its `snap` connection mode and
its `plastic` contact profile are not used.

Needs the `workbenchmark` extra (`pip install -e ".[env,workbenchmark]"`: pyyaml, plus `git` and the network on first use). The config side on this page needs only numpy.

```python
from robotenv.config import ConfigError, Mount, TaskConfig
from robotenv.tasks.workbenchmark import WorkbenchmarkParams, XY_TOL, YAW_TOL_DEG, Z_TOL
```

## Where the benchmark comes from

Nothing of it is copied into this repository. On first use the provider fetches the pinned commit (`_source.PIN`) with `git`, only the pure-Python benchmark core, its part registry and the example products
(the Panda meshes are not fetched), into `~/.cache/robotenv/workbenchmark` (`WORKBENCHMARK_CACHE_DIR` moves it). `WORKBENCHMARK_ROOT` names an existing checkout instead.
The benchmark's own modules build the scene, draw the spawn layouts and define the scoring, so the task follows the benchmark and not a copy of it.

A product is a YAML file; its **stem** is the task name: `workbenchmark/traffic_light`, `workbenchmark/final_product_hammer` (45 examples ship with the source). `WORKBENCHMARK_PRODUCTS` (directories separated by
`os.pathsep`) adds directories that are searched first, which is how products of the task collection ([`benchmark_lego`](https://github.com/ma-haha-hehe/benchmark_lego)) enter without being copied.

## `WorkbenchmarkParams(name, xy_tol, z_tol, yaw_tol_deg, reset_noise, terminate_on_success)`

`name` is the product, so `TaskConfig.id` is `"workbenchmark/<name>"`.

| field | rule |
|---|---|
| `name` | the file stem of a product: letters, digits, `_`, `.`, `-`. Whether it exists is checked by `make_env` |
| `xy_tol`, `z_tol` | `> 0`, metres: the position error of a brick that counts as placed (horizontal distance, height). Benchmark defaults `XY_TOL = 0.006`, `Z_TOL = 0.004` |
| `yaw_tol_deg` | `> 0`, `<= 45`: the yaw error that counts as placed, up to the brick's symmetry (90 degrees for a 2x2, 180 for a 4x2). Benchmark default `YAW_TOL_DEG = 8.0` |
| `reset_noise` | `>= 0`; uniform noise (rad) on the initial joint positions |
| `terminate_on_success` | set `terminated` when every brick is placed |

`WorkbenchmarkParams.default(name, reset_noise=0.0, terminate_on_success=False)` fills in the benchmark's tolerances. `TaskConfig` takes `success_tolerance=None` and `target_region=None`: the product defines success.

```python
task = TaskConfig(WorkbenchmarkParams.default("traffic_light", terminate_on_success=True), max_episode_steps=300,
                  success_tolerance=None, target_region=None, mount=Mount())
assert task.id == "workbenchmark/traffic_light"
assert (task.params.xy_tol, task.params.z_tol, task.params.yaw_tol_deg) == (XY_TOL, Z_TOL, YAW_TOL_DEG)
assert TaskConfig.from_dict(task.to_dict()) == task

for wrong, path in (
    (lambda: WorkbenchmarkParams.default("a/b"), "name"),
    (lambda: WorkbenchmarkParams("traffic_light", 0.006, 0.004, 90.0, 0.0, False), "yaw_tol_deg"),
    (lambda: TaskConfig(WorkbenchmarkParams.default("traffic_light"), 300, 0.02, None, mount=Mount()), "success_tolerance"),
):
    try:
        wrong()
    except ConfigError as e:
        assert e.path == path, e.path
    else:
        raise AssertionError("no error")
```

## Building an environment

```python no-run
from robotenv import make_env
from robotenv.config import BaseEnvConfig, Chain, Mount, Pose
from robotenv.tasks.workbenchmark import WorkbenchmarkParams

cfg = (
    BaseEnvConfig()
    .robot(Chain(n=3, axes="zyy", total_length=0.9, total_mass=3.0))
    .task(WorkbenchmarkParams.default("traffic_light"), mount=Mount(Pose((0.0, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0))))
    .sim(num_envs=4)
)
env = cfg.build()
```

- **The scene.** The benchmark's floor, a 0.6 x 1.0 m table (top at z = 0.04, centred at x = 0.4), the fixed 12 x 12 stud assembly plate at (0.35, 0.35), and one free body per brick of the product: hollow
  primitives (box walls, underside tubes, stud cylinders; the benchmark's `physics` connection mode with loose contact), built by the benchmark's own scene builder. No mesh file is read and nothing snaps: bricks only
  stay together by contact. `sim.scene` must be `"empty"`.
- **The mount frame** is the world origin, where the benchmark roots its Panda. That is the **floor**, 4 cm below the table top, and a `Chain` lies along +x at its mount, so `Mount()` puts such an arm through the table and the
  bricks. Raise it with `Mount(Pose(...))` (0.3 m above, as above, clears the table), or use a robot that stands up. Scene and targets do not move with the robot: `task.mount` moves the base.
- **Validation.** `make_env` reports every problem at once: another scene, an unknown product (the message lists the products found), a product the benchmark rejects, a robot without an end effector,
  a simulator other than `mujoco`.

## Observations, success, reward

Observations (the `task` group, all in the robot's **base frame**), for the K bricks of the product in the order of its YAML (`env.task.block_ids`):

| key | shape | |
|---|---|---|
| `ee_pos` | `[N, 3]` | end effector |
| `block_pos`, `block_quat` | `[N, K, 3]`, `[N, K, 4]` | brick poses (quaternion w x y z) |
| `target_pos`, `target_quat` | `[N, K, 3]`, `[N, K, 4]` | where each brick must end up; the same in every episode and env |
| `placed` | `[N, K]` | 1.0 where the brick is within the tolerances of its target |

**Success** is the benchmark's `score_episode` for loose bricks: every brick within `xy_tol` (horizontal distance) and `z_tol` (height) of its target, its yaw within `yaw_tol_deg` modulo the brick's symmetry, and
upright to within 8 degrees. A test compares the batched torch rule with `score_episode` itself. **Reward** is the negative mean distance of the bricks to their targets, in metres. It is deliberately basic (it pays
for pushing a brick toward the plate, not for seating it) and the part you will most likely replace.

**Resets.** Every reset draws a new layout with the benchmark's `generate_episode`: random places and yaws on the table, no overlaps, from a seed that comes from the task's own random stream, so the same seed gives
every robot the same layouts ([simulators](../simulators.md)). A product with an `initial_layout` starts from that recorded layout every time. `sim.seed` also seeds the layout the model is first built with.

## What is not covered

- **Simulators.** `mujoco` only. The engine side uses nothing but `SimView`, but the task has not been run on `warp`, so it does not list it.
- **Seated bricks are not necessarily stable.** The benchmark seats bricks with a controlled insertion; this task has no such controller. Bricks written onto their target poses at rest score as solved at once, and
  stay in place to within about a millimetre, but in some products (`traffic_light`, `final_product_hammer`) a seated brick twisted by about 12 degrees about z within one to two seconds, outside `yaw_tol_deg`, at every time step and
  integrator tried; `final_product_white_cross_tower_6x_2x4` held. The solver settings are MuJoCo's defaults, the same as the benchmark's scene.
- **Reproducibility.** The task config records the product *name* and the tolerances, not the contents of the product file or the pinned commit of the benchmark, so they are not part of `env_hash`. A product from
  `WORKBENCHMARK_PRODUCTS` changes the task without changing the hash. Keep the file with the results.
- **Not taken from the benchmark:** the Panda and its ROS interfaces, `snap` mode, the `plastic` contact profile (it needs the clutch meshes), the reference controller and its planner, the RGB-D observations and the
  scene's own camera. No overlay marks the targets in renders.
