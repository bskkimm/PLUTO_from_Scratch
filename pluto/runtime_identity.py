"""Identify external code and packages used for official online augmentation."""

import importlib.metadata
import importlib.util
import subprocess
from pathlib import Path


PINNED_OFFICIAL = "b9964b649c660f1f4a971d614c66f5992e24c18a"


def checkout_identity(module_file, expected_commit=None):
    """Require a clean checkout containing the imported module and identify its commit."""
    path = Path(module_file).resolve(strict=True)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path.parent), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        root = Path(git("rev-parse", "--show-toplevel")).resolve(strict=True)
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=normal")
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ValueError("external source must be a git checkout") from exc
    if not path.is_relative_to(root):
        raise ValueError("module outside its checkout")
    if expected_commit and commit != expected_commit:
        raise ValueError("external source is not pinned to expected commit")
    if dirty:
        raise ValueError("external source checkout must be clean")
    return {"root": str(root), "commit": commit}


def opencv_provider():
    """Identify the one installed distribution that provides cv2."""
    installed = {}
    for name in (
        "opencv-python",
        "opencv-python-headless",
        "opencv-contrib-python",
        "opencv-contrib-python-headless",
    ):
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    if len(installed) != 1:
        raise ValueError("expected exactly one OpenCV distribution")
    return installed


def official_runtime_identity():
    """Record clean imported upstream and nuPlan checkouts and package versions."""
    modules = (
        "src.features.pluto_feature",
        "src.data_augmentation.contrastive_scenario_generator",
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario",
    )
    identities = []
    for name in modules:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"missing required upstream module: {name}")
        identities.append(
            checkout_identity(
                spec.origin, PINNED_OFFICIAL if name.startswith("src.") else None
            )
        )
    if identities[0] != identities[1]:
        raise ValueError(
            "official feature and augmentation imports use different checkouts"
        )
    packages = {}
    for name in (
        "numpy",
        "scipy",
        "numba",
        "casadi",
        "shapely",
        "torch",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError(f"missing required dependency metadata: {name}") from exc
    packages.update(opencv_provider())
    return {"official": identities[0], "nuplan": identities[2], "packages": packages}
