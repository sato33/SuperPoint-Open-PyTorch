"""Discover registered Stage 2 candidates and resume ancestors from a run directory."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

from ..storage import sha256_file
from .selection import CANDIDATE_STEPS


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _checkpoint_at(run, step):
    name = f"update-{step:08d}.pt"
    found = [p for p in (run / name, run / "checkpoints" / name) if p.is_file() and not p.is_symlink()]
    if len(found) != 1:
        raise ValueError(f"expected one checkpoint for update {step} in {run}")
    return found[0]


@contextmanager
def discover_candidates(run):
    """Resolve candidates without changing the run or requiring a user-created map."""
    run = Path(run).expanduser().resolve(strict=True)
    if not run.is_dir():
        raise ValueError("--run must be a directory")
    specs, legacy, visited = {}, {}, set()
    cursor = 15000
    while True:
        if run in visited:
            raise ValueError("cyclic run ancestry")
        visited.add(run)
        manifest_path = run / "manifest.json"
        if manifest_path.is_file():
            manifest = _read(manifest_path)
            training = manifest.get("training", {})
            if training.get("stage") != "stage2_magicpoint":
                raise ValueError("not a Stage 2 run")
            legacy[manifest["run_id"]] = str(manifest_path)
            if len(visited) == 1 and (manifest.get("status") != "COMPLETED"
                    or training.get("optimizer_updates") != 15000):
                raise ValueError("selection requires a completed Stage 2 run")
            start = training.get("start_update")
            if type(start) is not int or not 0 <= start <= cursor:
                raise ValueError("invalid legacy resume boundary")
            resumed = manifest.get("resumed_from")
            for step in CANDIDATE_STEPS:
                if start < step <= cursor:
                    path = _checkpoint_at(run, step)
                    row = training.get("checkpoints", {}).get(f"update-{step:08d}", {})
                    if sha256_file(path) != row.get("sha256"):
                        raise ValueError(f"registered checkpoint digest differs at {step}")
                    specs[str(step)] = {"path": str(path), "sha256": row["sha256"]}
            if resumed is None:
                if start != 0:
                    raise ValueError("missing legacy resume ancestry")
                break
            parent_manifest = run.parent / resumed["run_id"] / "manifest.json"
            if sha256_file(parent_manifest) != resumed.get("manifest_sha256"):
                raise ValueError("legacy resume manifest digest differs")
            parent = _read(parent_manifest)
            registered = parent.get("training", {}).get("checkpoints", {}).get(f"update-{start:08d}", {})
            if (resumed.get("update") != start or resumed.get("checkpoint_id") != f"update-{start:08d}"
                    or any(resumed.get(key) != registered.get(key) for key in ("path", "sha256"))):
                raise ValueError("legacy resume checkpoint differs")
            cursor, run = start, parent_manifest.parent
        else:
            summary = _read(run / "run.json")
            if len(visited) == 1 and (summary.get("status") != "COMPLETED" or summary.get("updates") != 15000):
                raise ValueError("selection requires a completed Stage 2 run")
            link = run / "resume_link.json"
            parent = _read(link) if link.is_file() else None
            start = parent["update"] if parent else 0
            for step in CANDIDATE_STEPS:
                if start < step <= cursor:
                    path = _checkpoint_at(run, step)
                    specs[str(step)] = {"path": str(path), "sha256": sha256_file(path)}
            if parent is None:
                break
            checkpoint = (run / parent["checkpoint"]).resolve(strict=True)
            if sha256_file(checkpoint) != parent.get("sha256"):
                raise ValueError("resume checkpoint digest differs")
            cursor, run = start, checkpoint.parent
    if set(specs) != {str(s) for s in CANDIDATE_STEPS}:
        raise ValueError("run ancestry does not contain all six fixed candidates")
    with tempfile.TemporaryDirectory(prefix="superpoint-selection-") as tmp:
        tmp = Path(tmp)
        candidates = tmp / "candidates.json"
        candidates.write_text(json.dumps(specs), encoding="utf-8")
        lineage = None
        if len(legacy) > 1:
            lineage = tmp / "lineage.json"
            lineage.write_text(json.dumps(legacy), encoding="utf-8")
        yield candidates, lineage
