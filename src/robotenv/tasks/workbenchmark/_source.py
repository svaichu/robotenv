"""Where the Workbenchmark source is. No engine import, and nothing of it is copied into this repository.

``WORKBENCHMARK_ROOT`` names a checkout of ``WorkBenchMark/robot``; otherwise :func:`root` fills a cache directory
(``WORKBENCHMARK_CACHE_DIR``, default ``~/.cache/robotenv/workbenchmark``) on first use by fetching the pinned commit
:data:`PIN` with ``git``, only the pure-Python benchmark core and the example products (the Panda meshes are not fetched).
The code is Apache-2.0 (file ``LICENSE`` of the repository). It is loaded under a private package name by ``_core.py``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from ...errors import ConfigError

URL = "https://github.com/WorkBenchMark/robot.git"
PIN = "c008edecdee8753ce5b63eecdea647f35759d158"  # main when this provider was written
HINT = "set WORKBENCHMARK_ROOT to a checkout of https://github.com/WorkBenchMark/robot, or make git and the network available"
PACKAGE = Path("src") / "mj_bridge" / "mj_bridge"
PRODUCTS = Path("examples") / "products"
_SPARSE = "/src/mj_bridge/mj_bridge/*.py\n/src/mj_bridge/mj_bridge/*.yaml\n/examples/products/\n/LICENSE\n"


def cache_dir() -> Path:
    base = os.environ.get("WORKBENCHMARK_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache", "robotenv", "workbenchmark"
    )
    return Path(base)


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, timeout=1800)


def _fetch(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=target.name + ".", dir=target.parent))
    try:
        _git("init", "-q", cwd=tmp)
        _git("remote", "add", "origin", URL, cwd=tmp)
        _git("config", "core.sparseCheckout", "true", cwd=tmp)
        (tmp / ".git" / "info" / "sparse-checkout").write_text(_SPARSE)
        _git("fetch", "-q", "--depth", "1", "origin", PIN, cwd=tmp)
        _git("checkout", "-q", "FETCH_HEAD", cwd=tmp)
        try:
            tmp.rename(target)
        except OSError:  # another process filled it first
            if not target.is_dir():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@lru_cache(maxsize=None)
def root() -> Path:
    """The checkout that holds the benchmark; ``ConfigError`` at ``provider`` when there is none and none can be fetched."""
    given = os.environ.get("WORKBENCHMARK_ROOT")
    if given:
        path = Path(given).expanduser()
        if not (path / PACKAGE / "benchmark_core.py").is_file():
            raise ConfigError("provider", f"WORKBENCHMARK_ROOT={given!r} has no {PACKAGE.as_posix()}/benchmark_core.py")
        return path
    target = cache_dir() / PIN[:12]
    if not (target / PACKAGE / "benchmark_core.py").is_file():
        try:
            _fetch(target)
        except (OSError, subprocess.SubprocessError) as e:
            detail = getattr(e, "stderr", None) or str(e)
            raise ConfigError("provider", f"the Workbenchmark source could not be fetched ({str(detail).strip()[:200]}); {HINT}") from e
    return target


def license_text() -> str:
    return "Apache-2.0 (WorkBenchMark/robot, file LICENSE of the repository)"


def product_dirs() -> list[Path]:
    """Directories searched for product YAML files: the source's examples, then each directory of ``WORKBENCHMARK_PRODUCTS``
    (``os.pathsep`` separated), so a project can bring products of the task collection (``benchmark_lego``) without copying them."""
    extra = [Path(p).expanduser() for p in os.environ.get("WORKBENCHMARK_PRODUCTS", "").split(os.pathsep) if p]
    return [*extra, root() / PRODUCTS]


def find_product(name: str) -> Path | None:
    """The YAML file of product ``name`` (its stem), or ``None``."""
    for directory in product_dirs():
        for ext in (".yaml", ".yml"):
            hits = sorted(directory.rglob(name + ext)) if directory.is_dir() else []
            if hits:
                return hits[0]
    return None


def product_names() -> list[str]:
    """Stems of every product file found, sorted."""
    return sorted({p.stem for d in product_dirs() if d.is_dir() for ext in ("*.yaml", "*.yml") for p in d.rglob(ext)})
