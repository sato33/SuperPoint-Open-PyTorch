"""Checkout-relative paths and guarded filesystem operations."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


class PathSafetyError(ValueError):
    """A requested path would escape or redirect a managed directory."""


DATASET_NAMES = ("coco", "hpatches", "megadepth", "scannet")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_id(value: str, *, label: str = "ID") -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value) or ".." in value:
        raise PathSafetyError(f"invalid {label}: {value!r}")
    return value


def validate_relative_path(value: str | Path) -> PurePosixPath:
    raw = str(value)
    path = PurePosixPath(raw)
    if not raw or "\\" in raw or "\x00" in raw or path.is_absolute():
        raise PathSafetyError(f"expected a non-empty relative path: {raw!r}")
    if any(part in ("", ".", "..") for part in raw.split("/")):
        raise PathSafetyError(f"unsafe relative path: {raw!r}")
    if path.parts and ":" in path.parts[0]:
        raise PathSafetyError(f"unsafe relative path: {raw!r}")
    return path


class DatasetPaths:
    """Paths under a user-selected data directory for external downloads."""

    def __init__(self, data):
        self.data = Path(data).expanduser().absolute()

    @property
    def staging(self):
        return self.data / ".staging"

    def dataset(self, name):
        if name not in DATASET_NAMES:
            raise PathSafetyError(f"unknown dataset ID: {name!r}")
        return self.data / name

    def external_dataset_root(self, name):
        candidate = self.dataset(name)
        if self.data.is_symlink():
            raise PathSafetyError("data directory must not be a symlink")
        if not candidate.exists() and not candidate.is_symlink():
            return None
        resolved = candidate.resolve(strict=True)
        if not resolved.is_dir():
            raise PathSafetyError(f"dataset is not a directory: {candidate}")
        return resolved

    def ensure_internal_dir(self, relative):
        parts = validate_relative_path(relative).parts
        if parts[0] != "data" or len(parts) < 2 or parts[1] in DATASET_NAMES:
            raise PathSafetyError("invalid managed data directory")
        if self.data.is_symlink():
            raise PathSafetyError("data directory must not be a symlink")
        self.data.mkdir(parents=True, exist_ok=True)
        current = self.data
        for part in parts[1:]:
            current = current / part
            if current.is_symlink():
                raise PathSafetyError(f"managed directory contains a symlink: {current}")
            current.mkdir(exist_ok=True)
            if not current.is_dir():
                raise PathSafetyError(f"not a directory: {current}")
        return current


def find_repository_root(start: Path | None = None) -> Path:
    """Find the checkout containing this package, independent of cwd."""
    probe = (start or Path(__file__)).resolve()
    if probe.is_file():
        probe = probe.parent
    for candidate in (probe, *probe.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("could not find repository root containing pyproject.toml")


@dataclass(frozen=True)
class RepositoryPaths:
    root: Path

    def __post_init__(self) -> None:
        resolved = self.root.resolve(strict=True)
        if not resolved.is_dir():
            raise PathSafetyError(f"not a workspace directory: {resolved}")
        object.__setattr__(self, "root", resolved)

    @classmethod
    def current(cls) -> "RepositoryPaths":
        return cls(find_repository_root())

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def downloads(self) -> Path:
        return self.data / ".downloads"

    @property
    def staging(self) -> Path:
        return self.data / ".staging"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def dataset(self, name: str) -> Path:
        if name not in DATASET_NAMES:
            raise PathSafetyError(f"unknown dataset ID: {name!r}")
        return self.data / name

    @property
    def image_root(self) -> Path:
        root = self.external_dataset_root("coco")
        if root is None:
            raise PathSafetyError("COCO dataset is missing")
        return root / "train2014"

    @property
    def synthetic_shapes(self) -> Path:
        return self.data / "synthetic_shapes"

    @property
    def pseudo_labels(self) -> Path:
        return self.data / "pseudo_labels"

    def model_dir(self, model_id: str) -> Path:
        return self.models / validate_id(model_id, label="model ID")

    def run_dir(self, run_id: str) -> Path:
        return self.runs / validate_id(run_id, label="run ID")

    def artifact_path(self, relative_path: str | Path) -> Path:
        safe = validate_relative_path(relative_path)
        candidate = self.root.joinpath(*safe.parts)
        current = self.root
        for part in safe.parts:
            current = current / part
            if current.is_symlink():
                raise PathSafetyError(f"artifact path contains a symlink: {current}")
        try:
            candidate.resolve(strict=False).relative_to(self.root)
        except ValueError as error:
            raise PathSafetyError(f"path escapes repository: {relative_path!r}") from error
        return candidate

    def external_dataset_root(self, name: str) -> Path | None:
        """Return an existing dataset directory, following only its top-level link."""
        candidate = self.dataset(name)
        if self.data.is_symlink():
            raise PathSafetyError(f"data directory must not be a symlink: {self.data}")
        if self.data.exists() and not self.data.is_dir():
            raise PathSafetyError(f"data path is not a directory: {self.data}")
        if not candidate.exists() and not candidate.is_symlink():
            return None
        if candidate.is_symlink():
            try:
                resolved = candidate.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise PathSafetyError(f"cannot resolve dataset symlink: {candidate}") from error
            if not resolved.is_dir():
                raise PathSafetyError(f"dataset symlink does not resolve to a directory: {candidate}")
            return resolved
        if not candidate.is_dir():
            raise PathSafetyError(f"dataset path is not a directory: {candidate}")
        return candidate

    def ensure_internal_dir(self, relative_path: str | Path) -> Path:
        """Create a checkout-internal directory, rejecting every symlink component."""
        safe = validate_relative_path(relative_path)
        if safe.parts[0] == "data" and len(safe.parts) > 1 and safe.parts[1] in DATASET_NAMES:
            raise PathSafetyError("dataset paths are not created by setup or output helpers")
        current = self.root
        for part in safe.parts:
            current = current / part
            if current.is_symlink():
                raise PathSafetyError(f"managed directory contains a symlink: {current}")
            try:
                current.mkdir()
            except FileExistsError:
                if current.is_symlink() or not current.is_dir():
                    raise PathSafetyError(f"managed path is not a directory: {current}")
        return current
