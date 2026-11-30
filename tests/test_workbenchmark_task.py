"""``workbenchmark/<product>`` on the MuJoCo simulator. Needs git and the network (or WORKBENCHMARK_ROOT): pytest -m workbenchmark."""

import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("yaml")
torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torchrl")

from torchrl.envs.utils import check_env_specs, step_mdp  # noqa: E402

from robotenv import make_env  # noqa: E402
from robotenv.config import ConfigError, ControlConfig, EnvConfig, FixedGains, MujocoOptions, Mount, Pose, SimConfig, TaskConfig, chain  # noqa: E402
from robotenv.tasks.workbenchmark import PROVIDER, WorkbenchmarkParams, _core, _source, scene  # noqa: E402

pytestmark = pytest.mark.workbenchmark

COMMON = dict(radius=0.03, damping=0.5, armature=0.01, frictionloss=0.0, effort_limit=50.0)
# A chain lies along +x at its mount, and the scene's mount frame is the floor: raise it above the 4 cm table, or it ploughs through the bricks.
HIGH = Mount(Pose((0.0, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0)))
HIGHER = Mount(Pose((0.0, 0.0, 0.5), (1.0, 0.0, 0.0, 0.0)))


@pytest.fixture(scope="module", autouse=True)
def source():
    try:
        _source.root()
    except ConfigError as e:
        pytest.skip(str(e))


def make_cfg(name="traffic_light", num_envs=2, seed=0, n=3, axes="zyy", mount=None, terminate=False, noise=0.0, **params):
    arm = chain(n, axes, total_length=0.9, total_mass=3.0, range=(-2.5, 2.5), **COMMON)
    p = dataclasses.replace(WorkbenchmarkParams.default(name, reset_noise=noise, terminate_on_success=terminate), **params)
    return EnvConfig(
        robot=arm,
        control=ControlConfig("joint_pos_abs", FixedGains(60.0, 6.0), None),
        task=TaskConfig(p, 50, None, None, mount=mount or HIGH),
        sim=SimConfig("mujoco", num_envs, "cpu", 0.002, "euler", 50, seed, "empty", options=MujocoOptions(False)),
    )


def seat(env, env_index=0):
    """Put every brick of env ``env_index`` exactly on its target pose."""
    task, sim = env.task, env._sim
    mask = torch.zeros(sim.num_envs, dtype=torch.bool)
    mask[env_index] = True
    for k, t in enumerate(task._targets):
        pose = torch.tensor([[*t["position"], *scene.quat_from_yaw(t["yaw_rad"])]] * sim.num_envs, dtype=torch.float64)
        sim.write_qpos(task._adr[k], pose, mask)


def world_pos(env):
    return torch.stack([env._sim.body_pose(b, "world")[0] for b in env.task._bodies], dim=1)


def test_env_specs_and_observation_layout():
    env = make_env(make_cfg(num_envs=3))
    check_env_specs(env)
    td = env.reset()
    k = env.task.num_blocks
    assert k == 3 and env.task.block_ids == ("green_base", "yellow_middle", "red_top")
    shapes = {key: tuple(v.shape) for key, v in td["task"].items()}
    assert shapes == {
        "ee_pos": (3, 3), "block_pos": (3, k, 3), "block_quat": (3, k, 4),
        "target_pos": (3, k, 3), "target_quat": (3, k, 4), "placed": (3, k),
    }  # fmt: skip
    assert torch.equal(td["task", "target_pos"][0], td["task", "target_pos"][2])  # the same assembly in every env
    assert td["task", "placed"].sum() == 0  # bricks start loose on the table
    env.close()


def test_bricks_start_on_the_table_and_rest_there():
    env = make_env(make_cfg(num_envs=2, seed=3))
    td = env.reset()
    zero = torch.zeros(2, 3)
    for _ in range(25):
        td["action"] = zero
        td = step_mdp(env.step(td))
    z = world_pos(env)[..., 2]
    assert torch.allclose(z, torch.full_like(z, 0.0586), atol=2e-3)  # table top 0.04 + half brick 0.0095 + collision offset 0.009
    assert td["task", "placed"].sum() == 0
    env.close()


def test_every_example_product_validates():
    names = _source.product_names()
    assert len(names) >= 40 and "traffic_light" in names
    for name in names:
        assert PROVIDER.validate(make_cfg(name), "mujoco") == [], name


def test_a_larger_product_compiles_and_steps():
    env = make_env(make_cfg("final_product_white_cross_tower_6x_2x4", num_envs=1))
    check_env_specs(env)
    seat(env)
    td = env.reset()  # a reset redraws the layout
    assert env.task.num_blocks == len(env.task.block_ids) >= 5 and td["task", "placed"].sum() == 0
    env.close()


def test_seated_bricks_solve_the_task_and_terminate():
    env = make_env(make_cfg("final_product_white_cross_tower_6x_2x4", num_envs=2, terminate=True))
    td = env.reset()
    seat(env, 0)
    td["action"] = torch.zeros(2, 3)
    out = env.step(td)
    assert out["next", "task", "placed"][0].all() and not out["next", "task", "placed"][1].any()
    assert out["next", "terminated"][0].item() and not out["next", "terminated"][1].item()
    env.close()


def test_the_reward_is_the_negative_mean_distance_to_the_targets():
    env = make_env(make_cfg(num_envs=2))
    td = env.reset()
    seat(env, 0)
    td["action"] = torch.zeros(2, 3)
    out = env.step(td)["next"]
    d = torch.linalg.norm(out["task", "block_pos"] - out["task", "target_pos"], dim=-1).mean(dim=-1)
    assert torch.allclose(out["reward"].squeeze(-1), -d, atol=1e-6)
    assert out["reward"][0].item() > -0.01 > out["reward"][1].item()  # seated vs loose on the table
    env.close()


def test_scoring_matches_the_benchmarks_score_episode():
    """The batched torch rule against ``score_episode``, over offsets on both sides of every tolerance."""
    core = _core.module("benchmark_core")
    env = make_env(make_cfg("final_product_white_cross_tower_6x_2x4", num_envs=1))
    task, sim = env.task, env._sim
    env.reset()
    registry, manifest = task._product.registry, task._manifest
    rng = np.random.default_rng(0)
    checked = {True: 0, False: 0}
    for trial in range(60):
        rows = []
        for k, t in enumerate(task._targets):
            x, y, z = t["position"]
            ang = rng.uniform(0, 2 * math.pi)
            dxy = rng.choice([0.0, 0.003, 0.0045, 0.0075, 0.012])
            dz = rng.choice([0.0, 0.002, -0.003, 0.0055, -0.007])
            period = math.radians(float(registry[t["type"]]["yaw_symmetry_deg"]))
            dyaw = math.radians(rng.choice([0.0, 4.0, -6.0, 10.0, -12.0])) + period * rng.integers(-1, 2)
            yaw = t["yaw_rad"] + dyaw
            tilt = math.radians(rng.choice([0.0, 4.0, 11.0]))
            q = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            qt = np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0.0, 0.0])  # tilt about x, applied in the world frame
            w1, x1, y1, z1 = qt
            w2, x2, y2, z2 = q
            q = np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])  # fmt: skip
            pos = (x + dxy * math.cos(ang), y + dxy * math.sin(ang), z + dz)
            rows.append((pos, q, yaw))
            sim.write_qpos(task._adr[k], torch.tensor([[*pos, *q]], dtype=torch.float64), torch.ones(1, dtype=torch.bool))
        # Read the poses back from the simulation, as the benchmark's executor does, and score them.
        actual = {}
        for k, t in enumerate(task._targets):
            p, qq = (v[0].double().numpy() for v in sim.body_pose(task._bodies[k], "world"))
            w, x_, y_, z_ = qq
            actual[t["id"]] = {"position": p.tolist(), "quaternion_wxyz": qq.tolist(),
                               "yaw_rad": math.atan2(2 * (w * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))}  # fmt: skip
        p = task._params
        ref = core.score_episode(manifest, actual, registry, xy_tol=p.xy_tol, z_tol=p.z_tol, yaw_tol_deg=p.yaw_tol_deg)
        got = task._placed(sim)[0]
        for k, item in enumerate(ref["blocks"]):
            if item["success"] != bool(got[k]):
                near = lambda a, b: abs(a - b) < 1e-4  # a value on a tolerance boundary may round either way in float32  # noqa: E731
                assert near(item["xy_error_m"], p.xy_tol) or near(item["z_error_m"], p.z_tol), (trial, k, item, got[k].item())
            else:
                checked[item["success"]] += 1
    assert checked[True] > 20 and checked[False] > 20  # both outcomes were exercised
    env.close()


def test_masked_reset_moves_only_the_selected_envs():
    env = make_env(make_cfg(num_envs=3))
    td = env.reset()
    for i in range(3):
        seat(env, i)
    td["action"] = torch.zeros(3, 3)
    td = env.step(td)["next"]
    assert td["task", "placed"].all()
    before = td.clone()
    td["_reset"] = torch.tensor([[True], [False], [False]])
    out = env.reset(td)
    assert out["task", "placed"][0].sum() == 0  # redrawn onto the table
    assert torch.equal(out["task", "block_pos"][1:], before["task", "block_pos"][1:])
    assert torch.equal(out["task", "placed"][1:], before["task", "placed"][1:])
    env.close()


def initial_layout(cfg, env_seed=None):
    env = make_env(cfg)
    if env_seed is not None:
        env.set_seed(env_seed)
    out = env.reset()["task", "block_pos"].clone()
    env.close()
    return out


def test_seeding_is_reproducible_and_independent_of_the_robot():
    a = initial_layout(make_cfg(num_envs=2, seed=1), 7)
    assert torch.equal(a, initial_layout(make_cfg(num_envs=2, seed=1), 7))  # same seed, same draws
    assert not torch.equal(a, initial_layout(make_cfg(num_envs=2, seed=1), 8))  # another seed, other draws
    assert not torch.equal(a[0], a[1])  # envs of one batch differ
    other = initial_layout(make_cfg(num_envs=2, seed=1, n=5, axes="zyyyy"), 7)  # a robot with other joint counts
    assert torch.equal(a, other)  # same task draws; mounting is the same, so base-frame positions agree


def test_observations_are_in_the_base_frame():
    plain = make_env(make_cfg(num_envs=1))
    high = make_env(make_cfg(num_envs=1, mount=HIGHER))
    p, h = plain.reset()["task"], high.reset()["task"]
    assert torch.allclose(p["block_pos"][..., :2], h["block_pos"][..., :2], atol=1e-6)
    assert torch.allclose(p["block_pos"][..., 2] - h["block_pos"][..., 2], torch.full((1, 3), 0.2), atol=1e-6)
    assert torch.allclose(p["target_pos"][..., 2] - h["target_pos"][..., 2], torch.full((1, 3), 0.2), atol=1e-6)
    # a target in the base frame is the benchmark's: the plate is at (0.35, 0.35), the first brick of traffic_light on it
    assert torch.allclose(p["target_pos"][0, 0, :2], torch.tensor([0.35, 0.35]), atol=1e-6)
    plain.close(), high.close()


def test_validate_reports_every_problem_at_once():
    cfg = make_cfg("no_such_product")
    cfg = dataclasses.replace(cfg, sim=dataclasses.replace(cfg.sim, scene="plain_floor"))
    problems = {p.path: p.message for p in PROVIDER.validate(cfg, "mujoco")}
    assert set(problems) == {"sim.scene", "task.params.name"} and "traffic_light" in problems["task.params.name"]
    assert [p.path for p in PROVIDER.validate(make_cfg(), "warp")] == ["sim.simulator"]
    with pytest.raises(ConfigError) as e:
        make_env(cfg)
    assert "no_such_product" in str(e.value) and "sim.scene" in str(e.value)  # both problems in one error


def test_a_custom_products_directory_is_searched_first(tmp_path, monkeypatch):
    (tmp_path / "mine.yaml").write_text(
        "schema_version: 1\nproduct: {name: mine}\nblocks:\n"
        "  - {id: a, type: brick_2x2, color: red, target: {position: [0.0, 0.0, 0.0], yaw_deg: 0}}\n"
    )
    monkeypatch.setenv("WORKBENCHMARK_PRODUCTS", str(tmp_path))
    assert "mine" in _source.product_names()
    env = make_env(make_cfg("mine", num_envs=1))
    assert env.task.num_blocks == 1
    env.close()
