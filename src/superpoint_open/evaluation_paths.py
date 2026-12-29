"""User-selected evaluation inputs and output location."""
from pathlib import Path

from .paths import RepositoryPaths


class EvaluationPaths(RepositoryPaths):
    """Resolve explicit dataset roots without requiring a checkout data symlink."""

    def __init__(self, workspace, *, datasets=None, output=None, shapes=None, cohorts=None, inventory=None):
        super().__init__(Path(workspace))
        object.__setattr__(self, "_datasets", {k: Path(v).expanduser().resolve() for k, v in (datasets or {}).items()})
        object.__setattr__(self, "_output", Path(output).expanduser().resolve() if output else None)
        object.__setattr__(self, "_shapes", Path(shapes).expanduser().resolve() if shapes else None)
        object.__setattr__(self, "_inventory", Path(inventory).expanduser().resolve() if inventory else None)
        object.__setattr__(self, "_cohorts", Path(cohorts).expanduser().resolve() if cohorts else None)

    def external_dataset_root(self, name):
        if name in self._datasets:
            root = self._datasets[name]
            if not root.is_dir():
                raise ValueError(f"dataset directory does not exist: {root}")
            return root
        return super().external_dataset_root(name)

    def artifact_path(self, relative_path):
        path = Path(relative_path)
        if path.is_absolute():
            return path.resolve()
        if self._output and path.parts[:2] == ("runs", "evaluations"):
            relative = Path(*path.parts[2:])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("invalid evaluation output path")
            return self._output / relative
        if self._inventory and path.parts[:3] == ("data", "selection", "phase9c"):
            return self._inventory / path.name
        if self._cohorts and path.parts[:2] == ("configs", "cohorts"):
            return self._cohorts / path.name
        return super().artifact_path(relative_path)

    def ensure_internal_dir(self, relative_path):
        path = Path(relative_path)
        if path.is_absolute():
            path.mkdir(parents=True, exist_ok=True)
            return path
        if self._output and path.parts[:2] == ("runs", "evaluations"):
            target = self.artifact_path(path)
            target.mkdir(parents=True, exist_ok=True)
            return target
        return super().ensure_internal_dir(relative_path)

    def shapes_root(self, default):
        return self._shapes or self.artifact_path(default)

    @property
    def image_root(self):
        root = self.external_dataset_root("coco")
        if root is None:
            raise ValueError("COCO dataset is missing")
        return root / "train2014" if (root / "train2014").is_dir() else root


def evaluation_input_path(paths: RepositoryPaths, value: str | Path) -> Path:
    """Resolve explicit inputs relative to the workspace, including paths outside it."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = paths.root / path
    return path.parent.resolve() / path.name
