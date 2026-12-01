# robotenv: agent memory

Start with `AGENTS.md` (what the package is), `docs/README.md` (reference index) and `docs/design.md` (principles, boundaries, vocabulary; the older dated decision log is in git history); `docs/tasks/writing-a-provider.md` shows how to add a task source. This file keeps what those do not: working rules, environment facts, pitfalls, open decisions.
Last updated: 2026-11-16. Work happens on `devel` (merged locally; the user pushes). The older history of this file is in git.

## Goal
A framework to load different robot configs into an RL env, reused in other projects to study relationships between embodiments in
control (downstream project: "Quotient"). The user's own note is `.agent/quotient_space.md`: an n-DoF arm in an RL env with `n` as a
parameter, the robot config kept separate from the env. Do not overwrite the user's notes (`quotient_space.md`, `future_ideas.md`).

## Working rules
- Commit and merge only when the user asks. Never push. Cut work on a branch in its own worktree (`<repo>-wt/<name>`) and leave the user's
  checkout alone. Fast-forward `devel` only when it has not moved and the user's checkout has no uncommitted changes; if it has, ask what
  to do with them (stash is reversible, discarding needs an explicit yes, and a yes covers that one case only).
- The repo is public: no cluster paths, user names, job ids, host names or tool / model names in tracked files, issues, notebook outputs
  or commit messages (stored notebook output has the venv path replaced by `<site-packages>`).
- Do not delete repo files without asking. No trainer (RLlib or other) shapes the design.
- Do not hardcode a task or env in the core unless the user says so (the one exception is the `empty` placeholder, decided 2026-10-30): `tests/test_no_hardcoded_tasks.py` enforces it.
- Docs are tested (`tests/test_docs.py`): every ```python block in `docs/configs`, `docs/tasks` and `docs/README.md` is executed (numpy only,
  no simulator; fence a block as ```python no-run to skip it) and every relative link and anchor must resolve. Change a config's fields,
  rules or hashing and you change its page.
- The user works in the repo concurrently: check `git status` before editing shared files. Tell the user what a long step is doing before
  it starts; they ask "is it done?" when a run is silent.
- After a rename or removal, grep for leftovers in code, docs, images (`docs/` diagrams), notebook outputs and this file.

## Terminology (the user's, 2026-10-30)
- **simulator**: a physics engine realized as code, `robotenv.simulators.<name>`, named by `sim.simulator` (`mujoco`, `warp`).
  Git history, closed issues and old text say "backend": read it as "simulator". `build-backend` in `pyproject.toml` is packaging vocabulary.
- **task provider**: owner of a task-id namespace (`robosuite`); **task**: `<namespace>/<name>`; **options**: the settings of one simulator,
  in `sim.options`. **config side / engine side**: numpy-only classes vs the code that needs torch and MuJoCo ("engine" = those libraries).
- **embodiment**: a robot config (`ParametricArm`, or an `ExternalRobot`). **robot provider**: owner of a robot namespace (`config/robot_providers.py`, mirrors task providers);
  **external robot**: a reference to a model of a robot provider (numbers only on the config side); `NativeGains` drives it with its own actuators. **scene**: `sim.scene` is a preset of the simulator (`empty`, `plain_floor`); a
  robosuite scene is an arena plus objects brought by a task.

## Why the project looks like this
- Same control task, varying embodiment: the task is a first-class object that does not mention `n` or link lengths. A fixed target is
  unreachable for small `n` and trivial for large `n`, so targets are drawn per arm (`OwnReachable`) or from a box in the base frame.
- `n` confounds reach, mass and inertia: hold total length and mass fixed and split them over `n` (`chain(total_length=, total_mass=)`).
- Equal gains on every joint make control differences partly gain mismatch: gains are an explicit recorded choice, `InertiaScaledGains`.
- Every rollout must trace to an embodiment: configs are frozen, validated, hashable (`robot_hash`, `env_hash`); a task draws from its own
  seeded stream, so the same seed gives every embodiment the same scene.
- Observation and action dimensions vary with `n`; a cross-embodiment view (padding, masks, per-embodiment heads) is not built.

## Decisions (dated; reasons in the spec decision log)
- 2026-10-27 user: JAX shelved, GPU = MuJoCo Warp driven from torch; env contract = TorchRL `EnvBase`. Agent, under "do what is right": python
  >= 3.10, extras `env`, `warp`, `robosuite`, `viz`, `dev`, nested observations.
- 2026-10-28 agent, accepted: robosuite's MuJoCo incompatibility is patched at run time (`apply_compat`), not by capping MuJoCo.
- 2026-10-29 user: `env = make_env(cfg)`; robosuite is a source of assets, never a simulator (success and reward are ours); no hardcoded tasks.
- 2026-10-30 user: the `native` provider and its reach task are purged (the tests keep a test-only provider, `tests/toy_provider`, namespace
  `toy`); "backend" becomes "simulator" everywhere and the options move into `SimConfig`. Agent: the task gets its own random stream.
- 2026-10-30 user (roadmap #32, issue #33 done): the params object is the task (`TaskConfig(params, horizon, success_tolerance, target_region)`; params classes have `provider` and `name`; `task.id` is derived); every `env_hash` changed once. `provider_for` is removed (`get_task_provider(cfg.task.params.provider)`). Issue #34 done: `base_pose` left the robot, `TaskConfig.mount` (required `Pose`) and a name-only default-mount hint on the provider replace it (since #43 that is `TaskProvider.mount_frame(params)` and `TaskConfig.mount` is `Mount | MobileMount`, relative to the scene's frame); `kin.forward(arm, q, base=None)`; hashes changed again. Issue #35 done: `robotenv.tasks.empty` (`empty/idle`, `EmptyParams`), the one task the core may name; the no-hardcoded test exempts namespace `empty`. Issue #36 done: `BaseEnvConfig` (`config/base_env.py`), `Chain`/`NOT_SET` (`specs.py`), `DEFAULTS` (`defaults.py`, version 1); numbers chosen there (one z joint 0.5 m 1 kg, kp 60 kd 6, dt 0.002, 50 Hz, 1 env, scene `empty`, horizon 200), for the user's review; defaults change hashes, store `resolve().to_dict()`. Issue #37 done: `with_overrides`, `to_dict`/`from_dict`/`dump`/`load` (JSON; YAML via extra `yaml`, also in `dev`). Issue #38 done: `sweep`/`Family` (`config/sweep.py`), `examples/embodiment_sweep.ipynb`. Roadmap #32 is complete (#33 to #38), merged as PR #39. Issue #40: `horizon` -> `max_episode_steps` (loaders read `horizon` with a DeprecationWarning; hashes changed again). Issue #41: `env.action_space` / `env.observation_space` as shapes (`envs/spaces.py`) in order, one issue at a time, wait for the user between issues.
- 2026-11-30 user: `MultiRobot` in the `robot` field (mobile robot + stationary arm). Agent: config side first. Members are named, ordered (order = joint order and hash order), never nested; the robot stays pose-free, so mounts stay in `task.mount` as a `MultiMount` (one `Mount`/`MobileMount` per name, in member order). 2026-12-01 user: no primary member (it was a convenience the agent added); `world_mount` raises for a `MultiMount` (`world_mounts`), and a goal task (`target_region`) rejects a `MultiMount` until a region can name a member. Actions and proprio are one concatenated vector in member order (user, 2026-12-01). Single-robot hashes are unchanged (`golden_hashes.json`). Engine side (CPU and Warp compile of several robots under name prefixes, per-member action/obs specs, `SimView` per-robot access, viz) is NOT written: `check_capabilities` rejects robot kind `multi`.
- 2026-12-01 user: MultiRobot engine on the CPU simulator. Names prefixed `<name>/`; control per member (`MultiControl`, one ControlConfig per member; one ControlConfig still applies to all); action = per-member blocks (joints, then that member's gripper); collision options keyed by member name in `MujocoOptions` (`self_collision` bool or {name: bool}, `member_collision`; written only when off, so single-robot hashes are unchanged); tasks reject a MultiRobot unless the provider sets `supports_multi_robot` (`empty` does; gate in `make_env`), per-member `SimView` via `sim.member(name)`. Implementation: `simulators/mujoco/multi.py` compiles each member alone (`compile_robot(member_cfg, mount=...)`, `simulators/base.member_configs`) and attaches COPIES (`MjSpec.attach` moves the child) under the prefix; collision bits: bit 0 scene, one bit per member, self bit or the model's own bits moved to private bits. Warp still rejects `multi` (no GPU here to test). Known, pre-existing: `BaseEnvConfig.from_dict` tells written fields from defaults by value, so writing gains equal to the defaults on an external robot is lost on a builder round trip (NativeGains comes back). `with_overrides('control.mode=...')` does not reach into a MultiControl.
- GitHub issues: roadmap #10; M1 #11 to #14 and #16; M2 #15 and #17 to #20 (all closed, implemented).

## Environment and workflow
- HPC: CPU jobs on partition `c23ms` (8 CPUs), GPU on `c23g`; not the `devel` partition. The user's venv is the one to use (do not build another):
  Python 3.13, mujoco 3.17.0, robosuite 1.5.1, torch 2.14.1, torchrl 0.14.1, tensordict 0.14.3, numpy 2.5.4, pytest 9.1.1, imageio and ffmpeg, Pillow,
  ipykernel and jupyter_client (no nbclient / nbformat). It is an editable install of the main checkout; to run a worktree: `unset PYTHONPATH`,
  then `PYTHONPATH=<worktree>/src`.
- Tests: `pytest -m "not render"` (163 tests, about 1 min on c23ms); `-m render` (12 tests) needs EGL: `MUJOCO_GL=egl`, and on a multi-GPU login
  node pin an idle device with `MUJOCO_EGL_DEVICE_ID` (osmesa and glfw did not work). Run heavy work as jobs, not on the login node.
- Slurm submission can fail with "Socket timed out" (nothing is queued): retry. SSH access once failed for hours: ask the user to restore it.
- A pytest run from the repo root writes `MUJOCO_LOG.TXT` (git-ignored now). Read repo files with `git show` or `cat`.
- Moving files to the cluster: one tar bundle of the changed files is far faster than file by file.
- Notebooks (`examples/*.ipynb`) are stored with outputs, executed in a fresh kernel with `jupyter_client` on a login node; rerun them when an
  API they use changes. Examples are notebooks ONLY (user rule, 2026-11-02): no `.py` scripts in `examples/` (`tests/test_notebooks.py` checks it).
  `tests/nbrun.py` executes a notebook's code cells in-process for the smoke tests (`-m robosuite`, `-m gpu` for the Warp one, `-m render` for
  `scene_viz`). The runner that stores outputs needs no nbclient: `jupyter_client` start_new_kernel, execute each code cell, collect iopub
  stream / display_data / execute_result / error messages. The Warp notebook sets `wp.config.log_level = wp.LOG_WARNING` (Warp >= 1.18; `wp.config.quiet` no longer exists there and assigning it is silently ignored) to keep the banner and compile lines out of the outputs. Quiet robosuite's per-scene INFO line with `logging.getLogger("robosuite_logs").setLevel(logging.WARNING)`.
- Only the tip of a branch is tested; intermediate commits are topic splits and may not pass alone.

## robosuite facts and pitfalls (1.5.1 unless stated)
- 1.5.x as released fails on MuJoCo >= 3.10 (joint-address enum comparison; mass-matrix call). `apply_compat()` probes and patches only what fails;
  tested on MuJoCo 3.3.1 to 3.17. Absolute dynamics differ across MuJoCo versions (a 60-step trajectory differs by up to 4e-3 rad between 3.9 and
  3.17): fix the version per study.
- The provider builds the environment once with a stock Panda, keeps `ManipulationTask(arena, [], objects).get_xml()`, strips `<option>`, `<size>`,
  `<visual>` and the IK mocap bodies `*_eef_target`, and attaches it with `MjSpec.attach` under the prefix `rs_` (must be non-empty). `sim.scene`
  must be `empty`: the arena brings its floor.
- Object sizes (the `Lift` cube) and the placement samplers draw from the GLOBAL numpy stream: seed and restore it. 1.5.2 uses sampler generators
  (path written, unrun). 1.5.1 `Lift` has no `seed` argument. Do not hand robosuite the env's own generator; derive an integer seed.
- Objects without a free joint (the `Door` door, the `PickPlace` bins) are fixtures: baked once, since the envs of a batch share one model.
  `obj_type == "visual"` objects are not observed. 12 of 15 single-arm environments build; `*Single` refused (observation keys change per
  episode); `Wipe` has no object; two-arm refused. Introspecting a constructor must follow `**kwargs` forwarding.
- `Lift`: table top z = 0.8; stock Panda mount `(-0.56, 0, 0.912)`; cube half-size about 0.021, placed within +-3 cm of the table centre.
- Pitfalls: `MjSpec` reads angles as degrees unless `compiler.degree = False` (the compile sets it; a test guards it); `xpos` is stale until the
  next forward; robosuite's own delta input settles at about 17 % of the commanded rate, so delta mode accumulates the target in our env.

## MuJoCo Warp (built; verified only on Warp's CPU device)
mujoco-warp 3.17.0 and warp-lang 1.18.0. Built: `WarpOptions` (config/sim.py, capacities per world), `simulators/warp` (`WarpSimulator`, `WarpBatchedSim`
in sim.py, `WarpEnv` in env.py, `check_model_supported`, `CapacityError`), `SimView` in `tasks/base.py` (tasks are written against it; `BatchedSim`
implements it too), `task_seed` in `simulators/base.py`. Warp runs on its CPU device, so everything except CUDA specifics is testable here: tests build
`WarpEnv` directly with `device="cpu"` (`make_env` refuses it: capabilities say `cuda`); the `gpu` marker covers the same tests on `cuda:0`.
- Facts found: `naconmax = nconmax * nworld`; `overflow` is a per-world bitmask (`OverflowType`), counters are clipped, so `check_overflow` reads
  `overflow`; after a step the derived state (`xpos`, `site_xpos`) is the pre-integration one, as on the CPU, so `mj_forward` on a host copy matches only
  after a reset; `reset_data(m, d, reset=mask)` is a masked partial reset; the CPU-versus-Warp errors (float32) are in the docstring of
  `tests/test_warp_parity.py` (all four control modes and integrators match); `NutAssembly*` need `WarpOptions(njmax=512, nconmax=128)`.
- Not verified (no GPU in the dev container): CUDA graph capture, stream sharing with torch, solver determinism, the parity tolerances on CUDA, the
  Warp render test (needs OpenGL too), the throughput (`benchmarks/bench_warp.py` is written and was smoke-run on Warp's CPU device; its timings there mean nothing). `WarpOptions.default()` = 128 / 32 / graph off, from the device-independent per-world counts (Lift 32/8, Stack 52/13, NutAssemblySquare 374/63); turn the graph on after validating on a GPU.
- Pitfall: a second `mujoco.Renderer` probe after a failed one aborts the process (glfw); import `needs_gl` from `tests/test_render.py` instead.
- Open: per-world model fields (family batching, exploratory), a shared env base class for `MujocoEnv` and `WarpEnv`.

## TorchRL conventions
Subclass `_reset`, `_step`, `_set_seed` and the specs; never override `reset` / `step`. `td["_reset"]` is bool `[B, 1]` (absent = reset all); the env
never autoresets; done, terminated, truncated and reward carry a trailing dim of 1; `check_env_specs` is the conformance check. torchrl 0.14.1 pins
tensordict < 0.15, tensordict 0.15.3 needs torch >= 2.11: widen the pins only after CI passes on the newer line.

## Open decisions
1. Family batching on the GPU: one simulation per topology group, lazy stacking, or padding.
2. The smallest `n` that can physically solve `Lift`; infeasibility must be separable from failures of learning. The MuJoCo simulator builds no
   gripper (`robot.tool` is ignored), so grasping tasks are out of reach.
3. Reward shaping of the robosuite objectives is basic (negative distance); `Wipe` needs an objective of its own.
4. An `ExternalRobot` baseline (the stock Panda) through the same contract: config side (#49) and the CPU MuJoCo compile (#50) exist; the menagerie provider (#51, `robot/providers/menagerie`, cards in `cards.json`, status in `tests/menagerie_expected.json`) exists; re-actuation (#52: `FixedGains` / `InertiaScaledGains` replace the model's actuators on the driven joints) exists; Warp runs external robots too (#53), verified on Warp's CPU device only: **CUDA is not verified for external robots** (the `gpu` tests skip here; mismatches are in #57). Existing tasks run on Menagerie robots unchanged (#54); the model's solver options are not carried over (the scene's win); the `render` test for external robots is written but cannot run without an OpenGL context.
5. robosuite 1.5.2 placement path, robosuite throughput with many envs, and the `robosuite` CI job are unchecked.
6. The user's idea list item "molvospaces": with the terms above that is a task provider (assets) or a simulator (physics): decide which.

## Lessons
- A number or claim in the docs goes stale silently (the spec said 13 of 15 environments after the design changed to 12): recheck claims
  against code and tests whenever a design changes.
- After the reach task was purged a diagram still listed it: images and notebook outputs need the same grep as code.
- A user's uncommitted change in their checkout is theirs: ask, and prefer a reversible step.
- External robots (the Menagerie work, #48 to #57), pitfalls found:
  - `MjSpec.attach` into a frame of the *world* body keeps a free root joint legal (MuJoCo allows a free joint only on a direct child of the world); a welded body such as `base` would not. The compile therefore keeps an empty `base` for `SimView` and attaches into a separate frame at the same pose.
  - Names are not reliable: free joints, many actuators and some keyframes are unnamed, so the compile maps the attached model's joints and actuators by position (they come last), not by name. `mj_id2name` returns `None`.
  - Compare MuJoCo enums with `int(...)`: a numpy integer does not equal or hash like the pybind enum (a membership test and a dict lookup both failed silently).
  - A model's joint actuators can include a finger or gripper (seven arms), and a gripper can be a tendon actuator: `controlled` in the card says which joints are driven, the others are held at the keyframe's `ctrl`. Some models have no force limits (`describe` needs `effort_limit`); some have unnamed or no `home` keyframe.
  - Deleting an actuator from a spec breaks the keyframes' `ctrl` size: delete the keyframes first (re-actuation reads the keyframe from a standalone compile instead).
  - `check_env_specs` draws from the task's random stream: build a fresh env after it before comparing placements.
  - Parity with the Warp simulator needs a model that is not marginally stable (no armature or damping amplifies float32 rounding); contacts and stiff native servos are where it differs (#57).
  - Rendering found two bugs the other tests did not (a camera framing that needs an end effector, a test task that read capsule radii): run the `render` tests with software GL (`apt-get install libosmesa6 libegl1 libgl1-mesa-dri`, then `MUJOCO_GL=egl`).
  - The notebooks' stored outputs carried a user name and a cluster path: `tests/test_notebooks.py` now fails on an absolute path in a stored output.
  - `docs/spec_robotconfig_env.md` and `docs/architecture.png`, which the roadmap issues name, are not in the repository; the decision log is the end of `docs/design.md`.


## Mount (roadmap #42; #43 config done on branch issue-43-mount-config)
- The scene owns the mount frame (`TaskProvider.mount_frame(params)`, a world pose); `TaskConfig.mount` is `Mount(offset)` (fixed-base arm) or `MobileMount(spawn, heading)` (floating base; `spawn` (x, y[, z]), `z` added to the home height, `heading` a yaw in rad), in `config/mount.py`. `world_mount(cfg)` is the only composition: `T_frame @ T_mount`. the old name-only hint is gone (no alias); a `Pose` at `task.mount` raises with the replacement.
- A floating base is an `ExternalRobot` with `home_root`; `Mount` on it, or `MobileMount` on a fixed-base robot, raises at `task.mount` (in `EnvConfig`). A planar base made of slide joints (TidyBot) is not detected and takes a `Mount`.
- `Lift`: the frame is `(-0.56, 0, 0.912)`, identity orientation, as the stock Panda's root; the pedestal is not recreated.
- #44 (branch issue-44-mount-simulator, on top of #43): `TaskImpl.mount_site()`; `simulators/mujoco/mount.py` reads the marker (scene-only compile + `mj_forward`), checks it against `mount_frame` (1e-6), `base = marker @ mount`; both compile paths (ParametricArm and ExternalRobot) use it; `env.world_mount`. Test providers `framed` / `framed_bad` in `tests/toy_provider/framed*.py` (conftest registers them).
- #45 (branch issue-45-mount-robosuite, on top of #44): `SceneAssets.mount` is the stock Panda's root `Pose`; marker site `rs_mount`; `RobosuiteTasks.mount_frame(params)` memoised in `_FRAMES` by (name, canonical env_kwargs), seed-free. `Lift` frame `(-0.56, 0, 0.912)`, identity. The pedestal (RethinkMount) is not recreated: the base floats in renders.

## ManiSkill as a robot provider (roadmap #65, issues #66 to #71; done 2026-11-16)
- User decision: ManiSkill is a **robot provider only for now** (`robot/providers/maniskill`); simulators stay MuJoCo and MuJoCo Warp. Merging into `devel` is allowed, never into `main` without the user's word.
- Versions used: mani_skill 3.0.1, sapien 3.0.3, mujoco 3.17.0. The extra has the marker `python_full_version < '3.13'`: ManiSkill pins `mplib==0.1.1` (wheels for cp310 to cp312 only, no sdist). **The user's own venv is Python 3.13, so the extra cannot be installed there**; a 3.12 venv is needed for the `maniskill` tests.
- Facts found:
  - Importing `mani_skill` / `sapien` works headless. SAPIEN's URDF loader creates a `RenderMaterial` while parsing visuals and needs a Vulkan device; a URDF stripped of `<visual>` and `<collision>` loads in a bare `PhysxCpuSystem` scene, which is how the joint order is read. SAPIEN orders active joints breadth first, MuJoCo depth first: keyframes are mapped by joint name.
  - Agent facts are class attributes; some agents set joint names in `__init__` or read `self.robot.active_joints` in `_controller_configs`. `_bare_agent` runs the constructor with `BaseAgent.__init__` replaced by a no-op and gives a stand-in `robot`.
  - There is no agent `xarm7` (only `xarm7_ability`); the second test arm is `panda_stick`.
  - ManiSkill switches gravity off on a fixed robot's links (`balance_passive_force`, default true): MuJoCo `gravcomp = 1` on every body. Without it kp 1000 / limit 100 cannot hold a Panda.
  - ManiSkill's damping needs an implicit integrator (`implicitfast`); under `euler` or `rk4` the servos chatter. The spec states it in its option and the compile warns (general, in `external.problems_of`).
  - A force limit on the actuator (`forcerange`) makes MuJoCo's implicit integrators drop the actuator's damping term when it clamps: so100, koch and the Allegro hand diverged. The limit is on the joint (`actfrcrange`) instead; Warp takes it and parity improved.
  - MuJoCo collides a body with its child when the parent is welded to the world (a fixed base link); SAPIEN never collides jointed links: every jointed pair is a contact exclude.
  - MuJoCo's URDF import: `fusestatic` must be off (the end-effector link is a fixed link); an `MjSpec` edited after `compile()` must be compiled again before `attach` (a keyframe is sized against the last compile).
  - Building a ManiSkill *task* scene fails without a Vulkan driver even with `render_backend="none"` (`build_cube` creates a `RenderMaterial`): the main obstacle for a later task provider.
- Not verified: the 19 agents whose assets must be downloaded (the download is refused by the network of the dev container), CUDA, Warp for robots other than `panda` and `panda_stick`, Python 3.10 beyond install and import.
- Open decisions: a ManiSkill task provider (scene conversion from live SAPIEN actors, placement by ManiSkill's own reset code, our objectives); the Inspire hands (unstable: mimic constraints on links with inertia 2e-9); visual meshes; an example notebook (offered, not asked for).

## GRx robot provider (user request 2026-11-21)
- `robot/providers/grx` (standalone, shares nothing with `maniskill`): Wiki-GRx-Models, 4 robots x entries `basic` / `dummy_hand`; models fetched by `git` at `_source.PIN` into `GRX_CACHE_DIR` (or `GRX_ROOT`). The files have no actuators: `_model.open_spec` adds position servos (kp = effort, kd = 0.05 effort, armature 0.01; constants in `grx/__init__.py` enter `source`), a free root when `home_root` is set (`describe(base="fixed")` gives none), URDF via text-injected `<mujoco><compiler fusestatic=false discardvisual=false>` + `spec.modelfiledir`.
- Not covered: the Fourier 6-dof hand models (no effort limits on fingers, mimic joints), legacy dirs, Warp (not run: no GPU / mujoco-warp here). Tested with mujoco 4.0.1 and `GRX_ROOT`; CI job `grx` (marker `grx`).

## Workbenchmark task provider (user request 2026-11-30)
- `tasks/workbenchmark` (`workbenchmark/<product>`, params `WorkbenchmarkParams(name, xy_tol, z_tol, yaw_tol_deg, reset_noise, terminate_on_success)`): the Workbenchmark LEGO benchmark (`WorkBenchMark/robot`, Apache-2.0) as a source of scene, products and scoring, like robosuite; never a simulator. The source is fetched by `git` at `_source.PIN` (or `WORKBENCHMARK_ROOT`), only `src/mj_bridge/mj_bridge/*.py|yaml` and `examples/products`; `_core.py` loads its pure-Python core under the private package name `_workbenchmark_core` (the real `mj_bridge` is a ROS package and need not be installed). `WORKBENCHMARK_PRODUCTS` adds product directories.
- The scene comes from the benchmark's own `scene_builder` (hollow primitive bricks of `connection_mode="physics"`, `contact_profile="loose"`, the 12 x 12 stud plate), without the Panda, the template's STL meshes (not in the repo) or its `<option>`. Resets call `generate_episode(seed=draw)` per env, targets are constant. Success is `score_episode` re-written in torch (parity test against the benchmark's function); reward is minus the mean brick-to-target distance.
- Facts that bit: a `Chain` lies along +x at its mount and the scene's mount frame is the floor (the table top is 4 cm), so `Mount()` ploughs the arm through the bricks: tests mount 0.3 m up. Bricks written onto their targets can twist about 12 degrees in 1 to 2 s (`traffic_light`, `final_product_hammer`; independent of dt and integrator, solver options equal the benchmark's); `final_product_white_cross_tower_6x_2x4` holds. Not investigated further: the benchmark seats bricks by controlled insertion and enables sleeping in physics mode.
- Not done: Warp (not run), the `plastic` profile (needs clutch meshes), target overlays in renders, `uv.lock` (already stale: it lacks the `grx` extra too). CI job `workbenchmark` caches `~/.cache/robotenv/workbenchmark` (key holds the first 12 characters of the pin: keep it in step). Tested with mujoco 4.0.1, torch 2.15, torchrl 0.14.1.
