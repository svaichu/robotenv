"""The benchmark's pure-Python core (products, seeded spawning, scoring, brick geometry), loaded from its source.

``mj_bridge`` is a ROS package whose core modules import neither ROS nor an engine. They are loaded here from the source
checkout under the private package name ``_workbenchmark_core``, so they never clash with an installed ``mj_bridge``.
Needs pyyaml (the ``workbenchmark`` extra).
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from functools import lru_cache
from types import ModuleType

from . import _source

NAME = "_workbenchmark_core"


@lru_cache(maxsize=None)
def _package() -> ModuleType:
    if NAME in sys.modules:
        return sys.modules[NAME]
    path = _source.root() / _source.PACKAGE
    spec = importlib.util.spec_from_file_location(NAME, path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    spec.loader.exec_module(module)
    return module


def module(name: str) -> ModuleType:
    """A module of the benchmark core: ``"benchmark_core"``, ``"scene_builder"``, ..."""
    _package()
    return importlib.import_module(f"{NAME}.{name}")
