"""The Workbenchmark scene without its robot: floor, table, assembly plate and one loose brick per block of a product.

The geometry is the benchmark's own, built by its ``scene_builder`` (primitive hollow bricks of the ``physics`` connection
mode with loose contact, the plate with its 12 x 12 studs); only the Panda, the ROS side and the benchmark's simulator
settings are left out. No mesh file is read. Needs pyyaml and MuJoCo only to attach the result.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

from ...errors import ConfigError
from . import _core, _source

PREFIX = "wb_"  # names of everything attached from the scene start with this, in the compiled model
SCENE = "empty"  # the scene brings its own floor, so the simulator adds none
CONNECTION_MODE, CONTACT_PROFILE = "physics", "loose"  # bricks are free bodies, nothing snaps; "plastic" needs the clutch meshes

_TABLE = {  # scene_template.xml of the benchmark: a 0.6 x 1.0 m table, 4 cm high, centred at x = 0.4
    "name": "table_geom", "type": "box", "size": "0.30 0.50 0.02", "pos": "0.40 0 0.02", "rgba": "0.44 0.48 0.53 1",
    "contype": "1", "conaffinity": "1", "friction": "3 0.1 0.01", "solref": "0.001 1", "solimp": "0.999 0.9999 0.0001",
}  # fmt: skip
_FLOOR = {"name": "floor", "type": "plane", "size": "0 0 0.05", "rgba": "0.62 0.67 0.73 1"}


@dataclass(frozen=True)
class Product:
    name: str
    data: dict  # the normalized product (schema 1)
    registry: dict  # part types of the benchmark


def load_product(name: str) -> Product:
    """Read and validate product ``name``; ``ConfigError`` at ``name`` when it does not exist or is not valid."""
    path = _source.find_product(name)
    if path is None:
        raise ConfigError("name", f"no product {name!r}; available: {_source.product_names()}")
    core = _core.module("benchmark_core")
    try:
        data = core.normalize_product(core.load_yaml(path), name=name)
    except ValueError as e:  # ProductError
        raise ConfigError("name", f"product {name!r} ({path.name}) is not valid: {e}") from e
    return Product(name, data, core.load_registry())


def episode(product: Product, seed: int) -> dict:
    """The benchmark's episode manifest of ``product``: where each brick starts (drawn from ``seed``) and where it must end up.
    Targets do not depend on the seed."""
    core = _core.module("benchmark_core")
    try:
        return core.generate_episode(
            product.data, seed=int(seed), registry=product.registry,
            connection_mode=CONNECTION_MODE, contact_profile=CONTACT_PROFILE,
        )  # fmt: skip
    except ValueError as e:
        raise ConfigError("name", f"product {product.name!r} cannot be set up with seed {seed}: {e}") from e


def scene_xml(manifest: dict) -> str:
    """One MJCF document: floor, table, assembly plate and the bricks of ``manifest`` (free bodies, names ``body_name``)."""
    builder = _core.module("scene_builder")
    root = ET.Element("mujoco", {"model": "workbenchmark"})
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", _FLOOR)
    table = ET.SubElement(world, "body", {"name": "table"})
    ET.SubElement(table, "geom", _TABLE)
    world.append(builder.create_assembly_base_plate())
    for block in manifest["spawned_blocks"]:
        world.append(builder.create_episode_brick_body(block))
    return ET.tostring(root, encoding="unicode")


def quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def matrix_to_quat(R: Any) -> tuple[float, float, float, float]:
    """A rotation matrix as a unit quaternion ``(w, x, y, z)``, ``w >= 0``."""
    import numpy as np

    R = np.asarray(R, dtype=float).reshape(3, 3)
    t = np.trace(R)
    if t > 0.0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0)
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = q / np.linalg.norm(q)
    return tuple(float(x) for x in (q if q[0] >= 0.0 else -q))
