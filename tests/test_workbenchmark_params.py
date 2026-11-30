"""``workbenchmark/<product>``: the config side. numpy only: no benchmark source, no engine."""

import pytest

from robotenv.config import ConfigError, Mount, Pose, TaskConfig, get_task_provider, list_task_providers
from robotenv.tasks.workbenchmark import PROVIDER, WorkbenchmarkParams, XY_TOL, YAW_TOL_DEG, Z_TOL


def test_the_provider_is_discovered_and_owns_the_namespace():
    assert "workbenchmark" in list_task_providers() and get_task_provider("workbenchmark") is PROVIDER
    assert PROVIDER.params_class("traffic_light") is WorkbenchmarkParams and PROVIDER.params_class("") is None
    assert PROVIDER.mount_frame(WorkbenchmarkParams.default("traffic_light")) == Pose.identity()


def test_task_config_round_trip_and_id():
    params = WorkbenchmarkParams.default("final_product_hammer", reset_noise=0.1, terminate_on_success=True)
    task = TaskConfig(params, 300, None, None, mount=Mount())
    assert task.id == "workbenchmark/final_product_hammer"
    assert (params.xy_tol, params.z_tol, params.yaw_tol_deg) == (XY_TOL, Z_TOL, YAW_TOL_DEG)
    assert TaskConfig.from_dict(task.to_dict()) == task
    assert hash(task) == hash(TaskConfig.from_dict(task.to_dict()))
    assert task.to_dict()["provider"] == "workbenchmark"


def test_a_product_task_has_no_goal_region():
    params = WorkbenchmarkParams.default("traffic_light")
    with pytest.raises(ConfigError) as e:
        TaskConfig(params, 100, 0.02, None, mount=Mount())
    assert e.value.path == "success_tolerance"


@pytest.mark.parametrize(
    "kwargs, path",
    [
        (dict(name=""), "name"),
        (dict(name="a/b"), "name"),
        (dict(name="../x"), "name"),
        (dict(xy_tol=0.0), "xy_tol"),
        (dict(z_tol=-1.0), "z_tol"),
        (dict(yaw_tol_deg=0.0), "yaw_tol_deg"),
        (dict(yaw_tol_deg=60.0), "yaw_tol_deg"),
        (dict(reset_noise=-0.1), "reset_noise"),
        (dict(xy_tol="1"), "xy_tol"),
        (dict(terminate_on_success=1), "terminate_on_success"),
    ],
)
def test_params_validate_themselves(kwargs, path):
    base = dict(name="traffic_light", xy_tol=0.006, z_tol=0.004, yaw_tol_deg=8.0, reset_noise=0.0, terminate_on_success=False)
    with pytest.raises(ConfigError) as e:
        WorkbenchmarkParams(**{**base, **kwargs})
    assert e.value.path == path


def test_from_dict_rejects_unknown_and_missing_keys():
    d = WorkbenchmarkParams.default("traffic_light").to_dict()
    with pytest.raises(ConfigError):
        WorkbenchmarkParams.from_dict({**d, "extra": 1})
    with pytest.raises(ConfigError):
        WorkbenchmarkParams.from_dict({k: v for k, v in d.items() if k != "z_tol"})


def test_tolerances_are_part_of_the_task_hash():
    a = TaskConfig(WorkbenchmarkParams.default("traffic_light"), 100, None, None, mount=Mount())
    b = TaskConfig(WorkbenchmarkParams("traffic_light", 0.003, Z_TOL, YAW_TOL_DEG, 0.0, False), 100, None, None, mount=Mount())
    assert a != b and a.to_dict() != b.to_dict()
