"""Parameters of ``workbenchmark/<product>`` tasks. numpy only; nothing of the benchmark is imported here.

A task is one *product* of the Workbenchmark LEGO benchmark: a set of bricks and where each must end up on the assembly plate.
The product is named, not stored: the provider reads it from the benchmark's own source (``_source.py``). Success is the
benchmark's own scoring rule (position, height and yaw tolerances per brick, every brick must be placed); the tolerances are
fields here so that a config records them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Mapping

from ..._canon import as_bool, as_float, as_str, check_keys
from ...errors import ConfigError

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

# The tolerances of the benchmark's ``score_episode`` for loose bricks (src/mj_bridge/mj_bridge/benchmark_core.py).
XY_TOL, Z_TOL, YAW_TOL_DEG = 0.006, 0.004, 8.0


@dataclass(frozen=True, slots=True)
class WorkbenchmarkParams:
    """Parameters of the task ``workbenchmark/<product>``; ``name`` is the product (the file stem of its YAML).

    ``xy_tol`` and ``z_tol`` (metres) and ``yaw_tol_deg`` bound the pose error of a brick that counts as placed; the task is
    solved when every brick is placed. The defaults of the benchmark are :data:`XY_TOL`, :data:`Z_TOL` and :data:`YAW_TOL_DEG`.
    """

    provider: ClassVar[str] = "workbenchmark"
    uses_goal: ClassVar[bool] = False  # the product defines success; TaskConfig takes no target region

    name: str
    xy_tol: float
    z_tol: float
    yaw_tol_deg: float
    reset_noise: float
    terminate_on_success: bool

    def __post_init__(self):
        if not NAME.fullmatch(as_str(self.name, "name")):
            raise ConfigError("name", "must name a product: the file stem of its YAML, for example 'traffic_light'")
        for key in ("xy_tol", "z_tol", "yaw_tol_deg"):
            v = as_float(getattr(self, key), key)
            if v <= 0.0:
                raise ConfigError(key, "must be > 0")
            object.__setattr__(self, key, v)
        if self.yaw_tol_deg > 45.0:
            raise ConfigError("yaw_tol_deg", "must be <= 45: a larger tolerance accepts every yaw of a 90 degree symmetric brick")
        noise = as_float(self.reset_noise, "reset_noise")
        if noise < 0.0:
            raise ConfigError("reset_noise", "must be >= 0")
        object.__setattr__(self, "reset_noise", noise)
        as_bool(self.terminate_on_success, "terminate_on_success")

    @classmethod
    def default(cls, name: str, *, reset_noise: float = 0.0, terminate_on_success: bool = False) -> "WorkbenchmarkParams":
        """The product ``name`` with the benchmark's own tolerances."""
        return cls(name, XY_TOL, Z_TOL, YAW_TOL_DEG, reset_noise, terminate_on_success)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WorkbenchmarkParams":
        check_keys(d, {f.name for f in fields(cls)}, "")
        return cls(**{f.name: d[f.name] for f in fields(cls)})
