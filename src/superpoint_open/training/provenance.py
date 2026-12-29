"""Source fingerprints for evaluation artifacts."""
from __future__ import annotations
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

from ..storage import package_source_hash

class ArtifactError(ValueError):
    pass

def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise ArtifactError(f"artifact must be a regular non-symlink file: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> bytes | None:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        result = subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout


def _is_checkout(root: Path) -> bool:
    top = _git(root, "rev-parse", "--show-toplevel")
    return top is not None and Path(os.fsdecode(top.removesuffix(b"\n"))).resolve() == root.resolve()


def git_state(root: Path) -> dict[str, Any]:
    checkout = _is_checkout(root)
    head = _git(root, "rev-parse", "--verify", "HEAD") if checkout else None
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none") if checkout else None
    return {
        "repository": checkout,
        "commit": head.decode("ascii").strip() if head else None,
        "clean": bool(head and status == b""),
        "status_available": status is not None,
    }


def source_tree_sha256() -> str:
    """Fingerprint the installed package independently of the run workspace."""
    package = Path(__file__).resolve().parents[1]
    return package_source_hash(path.relative_to(package).as_posix() for path in package.rglob("*.py"))
