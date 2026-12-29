"""Stage 3 Full-image HA100 teacher export, calibration, gates and receipts.

Full-image HA100 is intentionally separate from the center-crop Stage 2
teacher path. Calibration and quality gates consume explicit cohort artifacts;
they never discover a latest checkpoint, receipt, or cache.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import fcntl
import time
import ctypes
import errno
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .._teacher_nms import box_suppression_offsets, ranked_box_nms as _local_tile_nms
from ..geometry import erode_mask, pixel_grid, sample_homography, transform_points, warp_image
from ..model import MagicPoint
from ..cli_progress import progress_iter


def _write_json_atomic(path: Path, value: dict[str, Any], *, replace: bool) -> str:
    """Durably write JSON without replacing an immutable artifact by default."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or (path.exists() and not replace):
        raise FileExistsError(f"refusing to replace JSON artifact: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return sha256_file(path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


TEACHER_PROTOCOL_ID = "full_image_ha100_tile240_stride176_256_v1"
TEACHER_FORMAT_ID = "full_image_xy_v1"
TILE_HW = (240, 320)
TILE_STRIDE_HW = (176, 256)
HA_OBSERVATIONS = 100
HA_VALID_MARGIN = 3
HA_MICROBATCH = 32
TILE_BATCH_SIZE = 8
GENERATION_CANDIDATE_FLOOR = 0.0001
GENERATION_TARGET = 775.3671875
GENERATION_CALIBRATION_TOLERANCE = 0.02
GENERATION_COMPARISON_TOLERANCE = 0.10
RETAIN_CANDIDATES = 513
RETAIN_REFERENCE_TARGET_FREEZE = 105.9047619047619
RETAIN_COMPARISON_REFERENCE_FREEZE = 111.07460732984293
RETAIN_CALIBRATION_TOLERANCE = 0.02
RETAIN_COMPARISON_TOLERANCE = 0.10
EMPTY_VIEW_MAX_RATE = 0.01
GATE_SOURCE_ID = "phase10b1_pilot_completion_gate_v1"


class Stage3TeacherError(ValueError):
    """Raised for malformed Stage 3 teacher inputs or incomplete receipts."""


class FullImageTeacherWriter:
    """Single-writer, journaled and resumable immutable label directory.

    The destination is promoted from ``<name>.partial`` only after every
    expected image has a verified label and a final complete manifest. A
    protocol digest binds the ordered source rows and all parent receipts.
    """

    def __init__(self, destination: str | Path, *, image_rows: Sequence[dict[str, Any]],
                 parent_checkpoint_sha256: str, generation_threshold: float,
                 generation_receipt_sha256: str, retain_receipt_sha256: str,
                 pilot_gate_receipt_sha256: str, source_sha256: str,
                 config_sha256: str, seed: int, resume: bool = False,
                 fixture_only: bool = False, retain_threshold: float | None = None,
                 profile: str = "custom", progress=None) -> None:
        self.progress = progress
        self.destination = Path(destination).absolute()
        self.partial = self.destination.with_name(self.destination.name + ".partial")
        self.lock_path = self.destination.with_name("." + self.destination.name + ".writer.lock")
        for component in (self.destination, *self.destination.parents):
            if component.is_symlink():
                raise Stage3TeacherError(f"teacher destination path cannot contain a symlink: {component}")
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        for component in (self.destination, *self.destination.parents):
            if component.is_symlink():
                raise Stage3TeacherError(f"teacher destination path cannot contain a symlink: {component}")
        if not self.destination.parent.is_dir():
            raise Stage3TeacherError("teacher destination parent must be a directory")
        if type(resume) is not bool or type(fixture_only) is not bool:
            raise Stage3TeacherError("resume and fixture_only must be booleans")
        if not 0 < float(generation_threshold) < 1:
            raise Stage3TeacherError("writer generation threshold must lie in (0,1)")
        identities = (parent_checkpoint_sha256, generation_receipt_sha256,
                      retain_receipt_sha256, pilot_gate_receipt_sha256,
                      source_sha256, config_sha256)
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
               for value in identities):
            raise Stage3TeacherError("writer requires explicit SHA256 identities")
        if type(seed) is not int or seed < 0:
            raise Stage3TeacherError("writer seed must be a nonnegative integer")
        rows = [dict(row) for row in image_rows]
        ids = [str(row.get("image_id", "")) for row in rows]
        if not ids or len(ids) != len(set(ids)):
            raise Stage3TeacherError("writer image rows must have a nonempty unique ordered ID list")
        for row in rows:
            if (not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(row["image_id"])) or
                    not re.fullmatch(r"[0-9a-f]{64}", str(row["image_sha256"])) or
                    type(row.get("source_height")) is not int or
                    type(row.get("source_width")) is not int or
                    min(row["source_height"], row["source_width"]) < 1):
                raise Stage3TeacherError("writer source row has invalid ID/hash/dimensions")
        self.protocol = {
            "schema": "stage3_full_image_teacher_writer_v1",
            "protocol_id": TEACHER_PROTOCOL_ID,
            "format_id": TEACHER_FORMAT_ID,
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "generation_threshold": float(generation_threshold),
            "generation_calibration_receipt_sha256": generation_receipt_sha256,
            "retain_calibration_receipt_sha256": retain_receipt_sha256,
            "pilot_gate_receipt_sha256": pilot_gate_receipt_sha256,
            "source_sha256": source_sha256,
            "config_sha256": config_sha256,
            "seed": seed,
            "fixture_only": fixture_only,
            "images": ids,
            "image_rows_sha256": canonical_sha256(rows),
        }
        if retain_threshold is not None:
            if not 0 < float(retain_threshold) < 1 or profile not in ("custom", "formal"):
                raise Stage3TeacherError("invalid retain threshold or profile")
            self.protocol.update(retain_threshold=float(retain_threshold), profile=profile)
        self.protocol_sha256 = canonical_sha256(self.protocol)
        self.rows = rows
        self.by_id = {row["image_id"]: row for row in rows}
        if self.lock_path.is_symlink():
            raise Stage3TeacherError("teacher writer lock cannot be a symlink")
        lock_fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_APPEND |
                          getattr(os, "O_NOFOLLOW", 0), 0o600)
        self._lock_stream = os.fdopen(lock_fd, "r+b")
        try:
            fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._lock_stream.close()
            raise Stage3TeacherError("another teacher writer holds the destination lock") from error
        self.closed = False
        try:
            if self.destination.exists():
                if not resume or self.destination.is_symlink():
                    raise FileExistsError(self.destination)
                self._verify_final()
                self.already_complete = True
                return
            self.already_complete = False
            if self.partial.exists():
                if not resume or self.partial.is_symlink() or not self.partial.is_dir():
                    raise FileExistsError(self.partial)
                self._open_partial()
            else:
                if resume:
                    raise Stage3TeacherError("resume requested but no partial teacher directory exists")
                self.partial.mkdir(mode=0o700)
                self.journal_path = self.partial / "writer.jsonl"
                self.journal_path.touch(mode=0o600, exist_ok=False)
                self.records = []
                self._journal_count = 0
                self._write_running_manifest()
        except BaseException:
            self.close()
            raise

    def _manifest_path(self, root: Path | None = None) -> Path:
        return (root or self.partial) / "manifest.json"

    def _write_running_manifest(self) -> None:
        value = {**self.protocol, "protocol_sha256": self.protocol_sha256,
                 "status": "RUNNING", "complete": False,
                 "created_unix_ns": time.time_ns()}
        _write_json_atomic(self._manifest_path(), value, replace=True)

    def _read_journal(self) -> list[dict[str, Any]]:
        entries = []
        if self.journal_path.is_symlink() or not self.journal_path.is_file():
            raise Stage3TeacherError("teacher writer journal is missing or unsafe")
        journal = self.journal_path.read_bytes()
        committed_bytes = journal.rfind(b"\n") + 1
        for line_number, raw in enumerate(journal[:committed_bytes].splitlines(), 1):
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError as error:
                raise Stage3TeacherError(f"malformed teacher journal line {line_number}") from error
            if not isinstance(entry, dict) or entry.get("sequence") != line_number - 1:
                raise Stage3TeacherError("teacher journal sequence is invalid")
            entries.append(entry)
        if committed_bytes != len(journal):
            # A record commits at its terminating newline. A torn final append
            # leaves the durable NPZ for recovery at the next sequence index.
            with self.journal_path.open("r+b") as stream:
                stream.truncate(committed_bytes)
                stream.flush()
                os.fsync(stream.fileno())
        return entries

    def _open_partial(self) -> None:
        self.journal_path = self.partial / "writer.jsonl"
        manifest_path = self._manifest_path()
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise Stage3TeacherError("partial teacher manifest is missing or unsafe")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("protocol_sha256") != self.protocol_sha256 or
                {key: manifest.get(key) for key in self.protocol} != self.protocol or
                (manifest.get("status"), manifest.get("complete")) not in {
                    ("RUNNING", False), ("INCOMPLETE", False), ("COMPLETED", True)}):
            raise Stage3TeacherError("partial teacher protocol/input identity differs")
        self.records = []
        journal = self._read_journal()
        self._journal_count = len(journal)
        by_record = {}
        for entry in journal:
            record = entry.get("record")
            if not isinstance(record, dict) or record.get("image_id") in by_record:
                raise Stage3TeacherError("teacher journal contains malformed/duplicate records")
            by_record[record["image_id"]] = record
        journal_ids = [entry["record"]["image_id"] for entry in journal]
        if journal_ids != self.protocol["images"][:len(journal_ids)]:
            raise Stage3TeacherError("teacher journal is not a prefix of the frozen ordered image list")
        # Recover the only safe crash window: durable label link succeeded but
        # its subsequent journal append did not. Embedded identities are bound
        # to this writer's immutable protocol digest by the reserved fields.
        images = self.protocol["images"]
        for index, image_id in enumerate(progress_iter(
                images, self.progress, "Checking Stage 3 teacher journal and labels", len(images))):
            path = self.partial / f"{image_id}.npz"
            record = by_record.get(image_id)
            if record is None and (path.exists() or path.is_symlink()):
                if index != len(journal_ids) or path.is_symlink() or not path.is_file():
                    raise Stage3TeacherError(f"teacher label is not the next durable orphan: {image_id}")
                record = self._record_existing_label(image_id, path)
                self._append_journal(record)
            elif record is not None:
                if path.is_symlink() or not path.is_file() or sha256_file(path) != record.get("label_sha256"):
                    raise Stage3TeacherError(f"journaled teacher label is missing/changed: {image_id}")
                self._validate_embedded_label(image_id, path, record)
            if record is not None:
                self.records.append(record)
        extra = {path.name for path in self.partial.glob("*.npz")} - {
            f"{image_id}.npz" for image_id in self.protocol["images"]}
        if extra:
            raise Stage3TeacherError(f"partial teacher contains unregistered label files: {sorted(extra)[:3]}")
        if set(by_record) - set(self.protocol["images"]):
            raise Stage3TeacherError("teacher journal contains an image outside the frozen protocol")
        if manifest.get("complete") is True and (manifest.get("image_records") != self.records
                or len(self.records) != len(self.protocol["images"])):
            raise Stage3TeacherError("prepared final teacher manifest disagrees with its journal")

    def _record_existing_label(self, image_id: str, path: Path) -> dict[str, Any]:
        self._validate_embedded_label(image_id, path)
        row = self.by_id[image_id]
        with np.load(path, allow_pickle=False) as data:
            count = int(len(data["points"]))
            coverage = data["coverage"]
            export = json.loads(str(data["export_metadata_json"].item()))
        return {"image_id": image_id, "path": f"{image_id}.npz",
                "image_sha256": row["image_sha256"], "source_height": row["source_height"],
                "source_width": row["source_width"], "point_count": count,
                "coverage_pixels": int(coverage.sum()), **export,
                "label_sha256": sha256_file(path),
                "recovered_after_label_write": True}

    def _validate_embedded_label(self, image_id: str, path: Path,
                                 record: dict[str, Any] | None = None) -> None:
        row = self.by_id[image_id]
        with np.load(path, allow_pickle=False) as data:
            if (str(data["image_id"].item()) != image_id or
                    str(data["image_sha256"].item()) != row["image_sha256"] or
                    int(data["source_height"]) != row["source_height"] or
                    int(data["source_width"]) != row["source_width"] or
                    str(data["parent_checkpoint_sha256"].item()) != self.protocol["parent_checkpoint_sha256"] or
                    float(data["generation_threshold"]) != self.protocol["generation_threshold"] or
                    str(data["generation_calibration_receipt_sha256"].item()) !=
                    self.protocol["generation_calibration_receipt_sha256"] or
                    str(data["retain_calibration_receipt_sha256"].item()) !=
                    self.protocol["retain_calibration_receipt_sha256"] or
                    str(data["pilot_gate_receipt_sha256"].item()) !=
                    self.protocol["pilot_gate_receipt_sha256"] or
                    str(data["source_sha256"].item()) != self.protocol["source_sha256"] or
                    str(data["config_sha256"].item()) != self.protocol["config_sha256"] or
                    int(data["generation_seed"]) != self.protocol["seed"] or
                    str(data["source_protocol_id"].item()) != TEACHER_PROTOCOL_ID):
                raise Stage3TeacherError(f"teacher label embedded identity differs: {image_id}")
            if record is not None:
                export = json.loads(str(data["export_metadata_json"].item()))
                for key, value in export.items():
                    if record.get(key) != value:
                        raise Stage3TeacherError(f"teacher journal/label export metadata differs: {image_id}:{key}")

    def _append_journal(self, record: dict[str, Any]) -> None:
        entry = {"sequence": self._journal_count, "record": record}
        data = (json.dumps(entry, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        descriptor = os.open(self.journal_path, os.O_WRONLY | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "ab") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self._journal_count += 1

    def add(self, label: dict[str, Any]) -> dict[str, Any]:
        if self.closed or self.already_complete:
            raise Stage3TeacherError("teacher writer is closed or already complete")
        image_id = str(label.get("image_id", ""))
        next_index = len(self.records)
        if (next_index >= len(self.protocol["images"])
                or image_id != self.protocol["images"][next_index]):
            raise Stage3TeacherError("teacher label ID is unexpected or already written")
        expected = self.by_id[image_id]
        source_hw = tuple(map(int, label["source_hw"]))
        if (label.get("image_sha256") != expected["image_sha256"] or
                source_hw != (expected["source_height"], expected["source_width"])):
            raise Stage3TeacherError("teacher label source hash/dimensions differ from frozen row")
        path = self.partial / f"{image_id}.npz"
        tile_origins = [list(map(int, origin)) for origin in label.get("tile_origins_yx", [])]
        tile_records = json.loads(json.dumps(label.get("tile_records", []), allow_nan=False))
        merge = json.loads(json.dumps(label.get("merge", {}), allow_nan=False))
        candidate_floor = float(label.get("candidate_floor", GENERATION_CANDIDATE_FLOOR))
        tile_batch_size = int(label.get("tile_batch_size", TILE_BATCH_SIZE))
        inference_microbatch = int(label.get("inference_microbatch", HA_MICROBATCH))
        candidate_cache_sha256 = label.get("candidate_cache_sha256")
        digest = write_teacher_label(
            path, image_id=image_id, image_sha256=expected["image_sha256"],
            source_hw=source_hw, points=label["points"], scores=label["scores"],
            coverage=label["coverage"],
            parent_checkpoint_sha256=self.protocol["parent_checkpoint_sha256"],
            generation_threshold=self.protocol["generation_threshold"],
            generation_receipt_sha256=self.protocol["generation_calibration_receipt_sha256"],
            retain_receipt_sha256=self.protocol["retain_calibration_receipt_sha256"],
            pilot_gate_receipt_sha256=self.protocol["pilot_gate_receipt_sha256"],
            source_sha256=self.protocol["source_sha256"],
            config_sha256=self.protocol["config_sha256"], seed=self.protocol["seed"],
            export_metadata={
                "tile_count": len(tile_origins), "tile_origins_yx": tile_origins,
                "tile_records": tile_records, "merge": merge,
                "candidate_floor": candidate_floor,
                "tile_batch_size": tile_batch_size,
                "inference_microbatch": inference_microbatch,
                "candidate_cache_sha256": candidate_cache_sha256,
            })
        record = {"image_id": image_id, "path": f"{image_id}.npz",
                  "image_sha256": expected["image_sha256"], "source_height": source_hw[0],
                  "source_width": source_hw[1], "point_count": int(len(label["points"])),
                  "coverage_pixels": int(np.asarray(label["coverage"]).sum()),
                  "tile_count": len(tile_origins), "tile_origins_yx": tile_origins,
                  "tile_records": tile_records, "merge": merge,
                  "candidate_floor": candidate_floor,
                  "tile_batch_size": tile_batch_size,
                  "inference_microbatch": inference_microbatch,
                  "candidate_cache_sha256": candidate_cache_sha256,
                  "label_sha256": digest}
        self._append_journal(record)
        self.records.append(record)
        return record

    def complete(self) -> dict[str, Any]:
        if self.already_complete:
            return json.loads(self._manifest_path(self.destination).read_text(encoding="utf-8"))
        ordered = [row["image_id"] for row in self.records]
        expected = self.protocol["images"]
        if ordered != expected:
            raise Stage3TeacherError("cannot promote an incomplete or out-of-order teacher directory")
        manifest = {**self.protocol, "protocol_sha256": self.protocol_sha256,
                    "status": "COMPLETED", "complete": True,
                    "images": expected, "image_records": self.records,
                    "output_sha256": canonical_sha256(self.records),
                    "completed_unix_ns": time.time_ns()}
        verify_teacher_manifest(
            self.partial, manifest, expected_ids=expected,
            expected_parent_sha256=self.protocol["parent_checkpoint_sha256"],
            expected_generation_receipt_sha256=self.protocol["generation_calibration_receipt_sha256"],
            expected_retain_receipt_sha256=self.protocol["retain_calibration_receipt_sha256"],
            expected_pilot_gate_receipt_sha256=self.protocol["pilot_gate_receipt_sha256"],
            image_sha256_by_id={row["image_id"]: row["image_sha256"] for row in self.rows},
            progress=self.progress)
        _write_json_atomic(self._manifest_path(), manifest, replace=True)
        if self.destination.exists():
            raise FileExistsError(self.destination)
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise Stage3TeacherError("atomic no-replace directory promotion requires renameat2")
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                              ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        result = renameat2(-100, os.fsencode(self.partial), -100,
                           os.fsencode(self.destination), 1)  # RENAME_NOREPLACE
        if result != 0:
            error_number = ctypes.get_errno()
            if error_number == errno.EEXIST:
                raise FileExistsError(self.destination)
            raise OSError(error_number, os.strerror(error_number), str(self.destination))
        directory_fd = os.open(self.destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        self.close()
        return manifest

    def _verify_final(self) -> None:
        manifest_path = self._manifest_path(self.destination)
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise Stage3TeacherError("existing final teacher has no safe manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if ({key: manifest.get(key) for key in self.protocol} != self.protocol or
                manifest.get("protocol_sha256") != self.protocol_sha256):
            raise Stage3TeacherError("existing final teacher belongs to a different protocol")
        verify_teacher_manifest(
            self.destination, manifest, expected_ids=self.protocol["images"],
            expected_parent_sha256=self.protocol["parent_checkpoint_sha256"],
            expected_generation_receipt_sha256=self.protocol["generation_calibration_receipt_sha256"],
            expected_retain_receipt_sha256=self.protocol["retain_calibration_receipt_sha256"],
            expected_pilot_gate_receipt_sha256=self.protocol["pilot_gate_receipt_sha256"],
            image_sha256_by_id={row["image_id"]: row["image_sha256"] for row in self.rows},
            progress=self.progress)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if hasattr(self, "_lock_stream") and not self._lock_stream.closed:
            try:
                fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is not None and not getattr(self, "already_complete", False):
            try:
                _write_json_atomic(self._manifest_path(), {
                    **self.protocol, "protocol_sha256": self.protocol_sha256,
                    "status": "INCOMPLETE", "complete": False,
                    "image_records": getattr(self, "records", []),
                    "failure": {"type": type(exc).__name__, "message": str(exc)[:1000]},
                }, replace=True)
            except Exception:
                pass
        self.close()
        return False


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= 0 or tile <= 0 or stride <= 0 or stride > tile:
        raise ValueError("length/tile/stride must be positive and stride <= tile")
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_origins(height: int, width: int, tile_hw=TILE_HW,
                 stride_hw=TILE_STRIDE_HW) -> list[tuple[int, int]]:
    return [(y, x) for y in tile_starts(int(height), int(tile_hw[0]), int(stride_hw[0]))
            for x in tile_starts(int(width), int(tile_hw[1]), int(stride_hw[1]))]


def owner_map(height: int, width: int, origins: Sequence[tuple[int, int]], tile_hw=TILE_HW) -> np.ndarray:
    """Assign every pixel to its most central covering tile, ties by first tile."""
    best = np.full((height, width), -1, dtype=np.int32)
    best_margin = np.full((height, width), -1, dtype=np.int16)
    for index, (y0, x0) in enumerate(origins):
        y1, x1 = min(y0 + tile_hw[0], height), min(x0 + tile_hw[1], width)
        ys, xs = np.mgrid[y0:y1, x0:x1]
        margin = np.minimum.reduce((ys - y0, y1 - 1 - ys, xs - x0, x1 - 1 - xs))
        if y0 == 0:
            margin = np.where(ys == 0, tile_hw[0], margin)
        if x0 == 0:
            margin = np.where(xs == 0, tile_hw[1], margin)
        if y1 == height:
            margin = np.where(ys == height - 1, tile_hw[0], margin)
        if x1 == width:
            margin = np.where(xs == width - 1, tile_hw[1], margin)
        current = best_margin[y0:y1, x0:x1]
        take = margin > current
        best[y0:y1, x0:x1][take] = index
        current[take] = margin[take]
    if (best < 0).any():
        raise RuntimeError("tile layout leaves uncovered source pixels")
    return best


_NMS4_OFFSETS = box_suppression_offsets(4)


def merge_tile_keypoints(candidates: Sequence[tuple[np.ndarray, np.ndarray]],
                         origins: Sequence[tuple[int, int]], source_hw: tuple[int, int],
                         *, nms: int = 4, threshold: float = 0.015, top_k: int = 0,
                         tile_hw=TILE_HW) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Apply the frozen owner map, seam priority, and stable global NMS."""
    height, width = map(int, source_hw)
    if nms != 4 or top_k != 0:
        raise ValueError("Stage 3 Full-image HA100 freezes global NMS4 and unlimited top-k")
    if len(candidates) != len(origins):
        raise ValueError("one candidate list is required per tile origin")
    owner = owner_map(height, width, origins, tile_hw)
    rows = []
    for tile_index, (points, scores) in enumerate(candidates):
        y0, x0 = origins[tile_index]
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if len(points) != len(scores):
            raise ValueError("tile points and scores lengths differ")
        # Low-floor candidates still contribute to the count and digest.
        # Only generation-eligible scores need coordinate and owner checks.
        comparison_dtype = np.result_type(np.float32(0), threshold)
        eligible = scores.astype(comparison_dtype, copy=False) >= threshold
        xy = points[eligible] + np.asarray([x0, y0], dtype=np.float32)
        for point, score in zip(xy, scores[eligible]):
            x, y = map(float, point)
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= x <= width - 1 and 0 <= y <= height - 1 and
                    0 <= xi < width and 0 <= yi < height):
                continue
            if owner[yi, xi] != tile_index:
                continue
            margin = min(x - x0, y - y0, x0 + tile_hw[1] - 1 - x,
                         y0 + tile_hw[0] - 1 - y)
            rows.append((float(min(margin, 32)), float(score), x, y, tile_index))
    rows.sort(key=lambda row: (-row[0], -row[1], row[3], row[2], row[4]))
    kept = []
    occupied: set[tuple[int, int]] = set()
    for row in rows:
        x, y = int(round(row[2])), int(round(row[3]))
        if (y, x) in occupied:
            continue
        kept.append(row)
        occupied.add((y, x))
        for dy, dx in _NMS4_OFFSETS:
            yy, xx = y + dy, x + dx
            if 0 <= yy < height and 0 <= xx < width:
                occupied.add((yy, xx))
    xy = np.asarray([[row[2], row[3]] for row in kept], dtype=np.float32).reshape(-1, 2)
    values = np.asarray([row[1] for row in kept], dtype=np.float32)
    return xy, values, {"tile_candidates": int(sum(len(points) for points, _ in candidates)),
                        "owned_candidates": len(rows), "merged_keypoints": len(kept),
                        "covered_pixels": int((owner >= 0).sum())}


def tile_seed(seed: int, image_id: str, y0: int, x0: int) -> int:
    raw = hashlib.sha256(f"{int(seed)}:{image_id}:{int(y0)}:{int(x0)}".encode()).digest()[:8]
    return int.from_bytes(raw, "little") % (2**63 - 1)


def sample_tile_homographies(seed: int, image_id: str, y0: int, x0: int,
                             *, adaptation: dict[str, Any]) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(tile_seed(seed, image_id, y0, x0))
    count = int(adaptation.get("num", HA_OBSERVATIONS)) - 1
    if count != HA_OBSERVATIONS - 1:
        raise ValueError("Full-image HA100 requires 99 ordered homographies per tile")
    matrices = torch.stack([sample_homography(TILE_HW, generator,
                                               **adaptation.get("homographies", {}))
                            for _ in range(count)])
    if matrices.dtype != torch.float32 or not bool(torch.isfinite(matrices).all()):
        raise Stage3TeacherError("sampled HA transforms must be finite FP32")
    return matrices


def _warp_with_inverse(image: torch.Tensor, inverse: torch.Tensor,
                       size=None, mode="bilinear") -> torch.Tensor:
    height, width = size or image.shape[-2:]
    if inverse.ndim == 2:
        inverse = inverse[None]
    grid = pixel_grid(height, width, device=image.device, dtype=image.dtype)
    grid = grid.reshape(1, -1, 2).expand(image.shape[0], -1, -1)
    source = transform_points(grid, inverse)
    source = torch.nan_to_num(source, nan=-1e6, posinf=1e6, neginf=-1e6)
    if mode == "nearest":
        magnitude = source.abs()
        lower = magnitude.floor()
        rounded = source.sign() * (lower + (magnitude - lower >= 0.5).to(source.dtype))
        source_h, source_w = image.shape[-2:]
        inside = ((rounded >= 0) & (rounded < rounded.new_tensor([source_w, source_h]))).all(-1)
        x = rounded[..., 0].clamp(0, source_w - 1).long()
        y = rounded[..., 1].clamp(0, source_h - 1).long()
        index = (y * source_w + x)[:, None].expand(-1, image.shape[1], -1)
        return (image.flatten(2).gather(2, index) * inside[:, None]).reshape(
            image.shape[0], image.shape[1], height, width)
    grid = (source + 0.5) / source.new_tensor([image.shape[-1], image.shape[-2]]) * 2 - 1
    return F.grid_sample(image, grid.reshape(-1, height, width, 2), mode=mode,
                         padding_mode="zeros", align_corners=False)


def _valid_mask_with_inverse(inverse: torch.Tensor, size: tuple[int, int], margin: int) -> torch.Tensor:
    ones = inverse.new_ones((len(inverse), 1, *size))
    return erode_mask(_warp_with_inverse(ones, inverse, mode="nearest"), margin)


@lru_cache(maxsize=16)
def _geometry_constants(size, device, dtype, margin, stream):
    """Reuse the fixed grids and flipped erosion kernel from the GPU exporter."""
    height, width = size
    grid = pixel_grid(height, width, device=device, dtype=dtype).reshape(1, -1, 2)
    dimensions = grid.new_tensor([width, height])
    kernel_size = 2 * margin
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    kernel = torch.as_tensor(ellipse, device=device, dtype=dtype)[None, None].flip((-2, -1))
    return grid, dimensions, kernel, kernel.sum() - 1e-4


def _geometry_coordinates(grid, inverse):
    points = grid.expand(len(inverse), -1, -1)
    return torch.nan_to_num(transform_points(points, inverse),
                            nan=-1e6, posinf=1e6, neginf=-1e6)


def _geometry_mask(coords, valid, dimensions, kernel, erosion_threshold, margin):
    height, width = valid.shape[-2:]
    magnitude = coords.abs()
    lower = magnitude.floor()
    rounded = coords.sign() * (lower + (magnitude - lower >= 0.5).to(coords.dtype))
    inside = ((rounded >= 0) & (rounded < dimensions)).all(-1)
    x = rounded[..., 0].clamp(0, width - 1).long()
    y = rounded[..., 1].clamp(0, height - 1).long()
    index = (y * width + x)[:, None]
    nearest_valid = (valid.flatten(2).gather(2, index) * inside[:, None]).reshape_as(valid)
    left, right = margin - 1, margin
    ones = inside.reshape_as(valid).to(valid.dtype)
    padded = F.pad(ones, (left, right, left, right), value=1)
    mask = (F.conv2d(padded, kernel) >= erosion_threshold).to(valid.dtype)
    return mask * nearest_valid


def _sample_cached_geometry(image, coords, dimensions):
    height, width = image.shape[-2:]
    grid = (coords + 0.5) / dimensions * 2 - 1
    return F.grid_sample(image, grid.reshape(-1, height, width, 2),
                         padding_mode="zeros", align_corners=False)


@lru_cache(maxsize=16)
def _tile_indices(batch, device, stream):
    observations = HA_OBSERVATIONS - 1
    return torch.arange(batch * observations, device=device) // observations


@torch.inference_mode()
def homographic_adaptation_tile(model: MagicPoint, tile: torch.Tensor,
                                valid: torch.Tensor, transforms: torch.Tensor,
                                *, microbatch: int = HA_MICROBATCH,
                                margin: int = HA_VALID_MARGIN,
                                channels_last: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU FP32 parity and formal CUDA FP16 inference with FP32 aggregation."""
    if tile.ndim != 4 or tile.shape != (1, 1, *TILE_HW):
        raise ValueError("HA tile must have shape [1,1,240,320]")
    if valid.shape not in ((1, 1, *TILE_HW), (1, *TILE_HW)):
        raise ValueError("HA valid tile must have shape [1,1,240,320]")
    if transforms.shape != (HA_OBSERVATIONS - 1, 3, 3) or transforms.dtype != torch.float32:
        raise ValueError("HA100 expects ordered [99,3,3] FP32 homographies")
    if tile.device != transforms.device:
        raise ValueError("tile and homographies must share a device")
    if microbatch <= 0 or margin != HA_VALID_MARGIN:
        raise ValueError("invalid HA inference microbatch or frozen valid margin")
    if valid.ndim == 3:
        valid = valid[:, None]
    valid = valid.to(device=tile.device, dtype=torch.float32)
    if channels_last:
        tile = tile.contiguous(memory_format=torch.channels_last)
        model.to(memory_format=torch.channels_last)
    device_type = tile.device.type
    if device_type not in ("cpu", "cuda"):
        raise ValueError("HA100 supports CPU fixtures or the formal CUDA path only")
    prior_training = model.training
    model.eval()
    autocast = (torch.autocast("cuda", dtype=torch.float16) if device_type == "cuda"
                else torch.autocast("cpu", enabled=False))
    try:
        with autocast:
            identity_output = model(tile)
        initial = identity_output["scores"].float()[:, None]
        total = initial * valid
        counts = valid.clone()
        size = tile.shape[-2:]
        for start in range(0, len(transforms), microbatch):
            hs_cpu = transforms[start:start + microbatch]
            hs = hs_cpu.to(device=tile.device, dtype=torch.float32)
            hinvs = torch.stack([torch.linalg.inv_ex(h, check_errors=False)[0] for h in hs])
            hbacks = torch.stack([torch.linalg.inv_ex(h, check_errors=False)[0] for h in hinvs])
            source_tiles = tile.expand(len(hs), -1, -1, -1)
            warped = _warp_with_inverse(source_tiles, hinvs)
            masks = _valid_mask_with_inverse(hinvs, size, margin)
            back_counts = _valid_mask_with_inverse(hbacks, size, margin)
            source_valid = valid.expand(len(hs), -1, -1, -1)
            masks = masks * _warp_with_inverse(source_valid, hinvs, mode="nearest")
            back_counts = back_counts * _warp_with_inverse(source_valid, hbacks, mode="nearest")
            if channels_last:
                warped = warped.contiguous(memory_format=torch.channels_last)
            with autocast:
                transformed = model(warped)["scores"][:, None]
            transformed = transformed.float() * masks.float()
            back = _warp_with_inverse(transformed, hbacks).float()
            for index in range(len(hs)):
                total += back[index:index + 1] * back_counts[index:index + 1].float()
                counts += back_counts[index:index + 1].float()
        probabilities = total / counts.clamp_min(1)
        probabilities[counts < 0] = 0
        return probabilities[:, 0], counts[:, 0]
    finally:
        model.train(prior_training)


@torch.inference_mode()
def homographic_adaptation_tiles(model: torch.nn.Module, tiles: torch.Tensor,
                                 valid: torch.Tensor,
                                 transforms_by_tile: Sequence[torch.Tensor] | torch.Tensor, *,
                                 microbatch: int = HA_MICROBATCH,
                                 margin: int = HA_VALID_MARGIN,
                                 channels_last: bool = True
                                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched HA with CUDA FP16 inference and a CPU FP32 fixture path.

    Transform records are traversed tile-major, then observation-major. Each
    tile's FP32 accumulation therefore follows the serial HA order while the
    model forwards share the frozen inference microbatch of 32.
    """
    if tiles.ndim != 4 or tiles.shape[1:] != (1, *TILE_HW):
        raise ValueError("batched HA tiles must have shape [B,1,240,320]")
    if tiles.device.type not in {"cpu", "cuda"}:
        raise ValueError("batched tile HA supports CPU or CUDA")
    batch = len(tiles)
    if batch < 1 or len(transforms_by_tile) != batch:
        raise ValueError("batched HA requires one transform sequence per tile")
    if valid.shape != (batch, 1, *TILE_HW):
        raise ValueError("batched HA validity must have shape [B,1,240,320]")
    if microbatch != HA_MICROBATCH or margin != HA_VALID_MARGIN:
        raise ValueError("formal batched HA freezes microbatch 32 and valid margin 3")
    for matrices in transforms_by_tile:
        if matrices.shape != (HA_OBSERVATIONS - 1, 3, 3) or matrices.dtype != torch.float32:
            raise ValueError("batched HA expects 99 ordered FP32 transforms per tile")
    if channels_last:
        tiles = tiles.contiguous(memory_format=torch.channels_last)
        model.to(memory_format=torch.channels_last)
    valid = valid.to(device=tiles.device, dtype=torch.float32)
    prior_training = model.training
    model.eval()
    autocast = torch.autocast(tiles.device.type, dtype=torch.float16,
                              enabled=tiles.device.type == "cuda")
    try:
        with autocast:
            initial = model(tiles)["scores"]
        total = initial.float()[:, None] * valid
        counts = valid.clone()
        transforms = (transforms_by_tile if isinstance(transforms_by_tile, torch.Tensor)
                      else torch.stack(tuple(transforms_by_tile)))
        all_h = transforms.reshape(-1, 3, 3).to(
            device=tiles.device, non_blocking=transforms.is_pinned())
        # CUDA constants are initialized asynchronously on their owning stream.
        stream = torch.cuda.current_stream(tiles.device) if tiles.is_cuda else None
        all_indices = _tile_indices(batch, tiles.device, stream)
        grid, dimensions, kernel, erosion_threshold = _geometry_constants(
            TILE_HW, tiles.device, tiles.dtype, margin, stream)
        for first in range(0, len(all_h), microbatch):
            hs = all_h[first:first + microbatch]
            indices = all_indices[first:first + microbatch]
            inverses = torch.stack([torch.linalg.inv_ex(h, check_errors=False)[0] for h in hs])
            back_h = torch.stack([torch.linalg.inv_ex(h, check_errors=False)[0] for h in inverses])
            forward_coords = _geometry_coordinates(grid, inverses)
            back_coords = _geometry_coordinates(grid, back_h)
            source_valid = valid[indices]
            warped = _sample_cached_geometry(tiles[indices], forward_coords, dimensions)
            masks = _geometry_mask(forward_coords, source_valid, dimensions, kernel,
                                   erosion_threshold, margin)
            back_counts = _geometry_mask(back_coords, source_valid, dimensions, kernel,
                                         erosion_threshold, margin)
            if channels_last:
                warped = warped.contiguous(memory_format=torch.channels_last)
            with autocast:
                transformed = model(warped)["scores"][:, None]
            transformed = transformed.float() * masks.float()
            back = _sample_cached_geometry(transformed, back_coords, dimensions).float()
            # Preserve per-tile source accumulation order despite mixed-tile microbatches.
            for offset in range(len(hs)):
                tile_index = (first + offset) // (HA_OBSERVATIONS - 1)
                total[tile_index:tile_index + 1] += back[offset:offset + 1] * back_counts[offset:offset + 1].float()
                counts[tile_index:tile_index + 1] += back_counts[offset:offset + 1].float()
        probabilities = total / counts.clamp_min(1)
        return probabilities[:, 0], counts[:, 0]
    finally:
        model.train(prior_training)


def _tile_tensor(image: torch.Tensor, origin_yx: tuple[int, int], *, tile_hw=TILE_HW):
    if image.ndim == 3:
        image = image[None]
    if image.ndim != 4 or image.shape[:2] != (1, 1):
        raise ValueError("image must have shape [1,1,H,W]")
    y0, x0 = map(int, origin_yx)
    height, width = image.shape[-2:]
    crop = image[:, :, y0:min(y0 + tile_hw[0], height), x0:min(x0 + tile_hw[1], width)]
    valid_h, valid_w = crop.shape[-2:]
    if valid_h <= 0 or valid_w <= 0:
        raise ValueError("tile origin is outside image")
    tile = F.pad(crop, (0, tile_hw[1] - valid_w, 0, tile_hw[0] - valid_h), mode="replicate")
    valid = torch.zeros((1, 1, *tile_hw), dtype=torch.float32, device=image.device)
    valid[:, :, :valid_h, :valid_w] = 1
    return tile, valid, (valid_h, valid_w)


@torch.inference_mode()
def export_full_image_teacher(model: MagicPoint, image: torch.Tensor, image_id: str,
                              *, seed: int, generation_threshold: float,
                              adaptation: dict[str, Any], tile_hw=TILE_HW,
                              stride_hw=TILE_STRIDE_HW, local_nms: int = 4,
                              global_nms: int = 4, candidate_floor: float = GENERATION_CANDIDATE_FLOOR,
                              ha_microbatch: int = HA_MICROBATCH,
                              channels_last: bool = False,
                              tile_batch_size: int = TILE_BATCH_SIZE,
                              precomputed_transforms: torch.Tensor | None = None) -> dict[str, Any]:
    """Export original-coordinate float32 points from the whole image.

    Candidate extraction uses the frozen low-score floor. The selected
    generation threshold is applied only during owner/global postprocessing.
    Retain, Border8 and detector-cell winners are never applied here.
    """
    if not isinstance(image_id, str) or not image_id:
        raise ValueError("image_id must be a nonempty explicit ID")
    if local_nms != 4 or global_nms != 4:
        raise ValueError("Full-image Stage 3 freezes local/global NMS size 4")
    if tile_batch_size != TILE_BATCH_SIZE or ha_microbatch != HA_MICROBATCH:
        raise ValueError("Full-image Stage 3 freezes tile batch 8 and inference microbatch 32")
    if not 0 < generation_threshold < 1 or candidate_floor != GENERATION_CANDIDATE_FLOOR:
        raise ValueError("invalid generation threshold or candidate floor")
    if image.ndim == 2:
        image = image[None, None]
    elif image.ndim == 3:
        image = image[None]
    if image.ndim != 4 or image.shape[0:2] != (1, 1) or not image.is_floating_point():
        raise ValueError("image must be one floating grayscale BCHW image")
    image = image.float()
    height, width = map(int, image.shape[-2:])
    origins = tile_origins(height, width, tile_hw, stride_hw)
    if precomputed_transforms is not None and (
            precomputed_transforms.shape != (len(origins), HA_OBSERVATIONS - 1, 3, 3)
            or precomputed_transforms.dtype != torch.float32):
        raise ValueError("expected 99 ordered FP32 transforms for every image tile")
    candidates, coverage = [], []
    for first in range(0, len(origins), tile_batch_size):
        origin_chunk = origins[first:first + tile_batch_size]
        prepared = [_tile_tensor(image, origin, tile_hw=tile_hw) for origin in origin_chunk]
        transforms = (precomputed_transforms[first:first + tile_batch_size]
                      if precomputed_transforms is not None else
                      [sample_tile_homographies(seed, image_id, y0, x0, adaptation=adaptation)
                       for y0, x0 in origin_chunk])
        tile_batch = torch.cat([row[0] for row in prepared], dim=0)
        valid_batch = torch.cat([row[1] for row in prepared], dim=0)
        probabilities, counts = homographic_adaptation_tiles(
            model, tile_batch, valid_batch, transforms, microbatch=ha_microbatch,
            channels_last=channels_last)
        fractions = (counts > 0).float().mean(dim=(-2, -1)).cpu().tolist()
        maps = probabilities.cpu().numpy()
        for local, ((y0, x0), (_, _, (valid_h, valid_w))) in enumerate(zip(origin_chunk, prepared)):
            candidates.append(_local_tile_nms(maps[local, :valid_h, :valid_w], candidate_floor))
            coverage.append({"origin_yx": [y0, x0], "valid_hw": [valid_h, valid_w],
                             "ha_valid_fraction": fractions[local]})
    points, scores, merge = merge_tile_keypoints(
        candidates, origins, (height, width), nms=global_nms,
        threshold=float(generation_threshold), top_k=0, tile_hw=tile_hw)
    cache_digest = hashlib.sha256()
    cache_digest.update(canonical_sha256({"image_id": image_id, "source_hw": [height, width],
                                          "origins_yx": origins,
                                          "candidate_floor": float(candidate_floor)}).encode())
    for tile_points, tile_scores in candidates:
        tile_points = np.ascontiguousarray(tile_points, dtype="<f4")
        tile_scores = np.ascontiguousarray(tile_scores, dtype="<f4")
        cache_digest.update(str(tile_points.shape).encode())
        cache_digest.update(tile_points.tobytes())
        cache_digest.update(str(tile_scores.shape).encode())
        cache_digest.update(tile_scores.tobytes())
    return {"image_id": image_id, "points": points.astype(np.float32),
            "scores": scores.astype(np.float32),
            "coverage": np.ones((height, width), dtype=np.uint8),
            "source_hw": (height, width), "tile_origins_yx": origins,
            "tile_records": coverage, "candidates": candidates, "merge": merge,
            "coordinate_order": "xy", "protocol_id": TEACHER_PROTOCOL_ID,
            "tile_batch_size": tile_batch_size, "inference_microbatch": ha_microbatch,
            "cache_floor": float(candidate_floor), "candidate_cache_sha256": cache_digest.hexdigest()}


def generation_count_at_threshold(candidate_views: Sequence[dict[str, Any]], threshold: float) -> list[int]:
    """Reapply frozen local score filter, owner merge and global NMS per image."""
    if not math.isfinite(float(threshold)) or threshold <= 0:
        raise ValueError("generation threshold must be finite and positive")
    counts = []
    for view in candidate_views:
        points, scores, _ = merge_tile_keypoints(
            view["candidates"], view["origins"], tuple(view["source_hw"]),
            nms=4, threshold=float(threshold), top_k=0, tile_hw=tuple(view.get("tile_hw", TILE_HW)))
        counts.append(int(len(points)))
    return counts


def calibrate_generation_threshold(candidate_views: Sequence[dict[str, Any]], *,
                                   calibration_ids: Sequence[str],
                                   comparison_ids: Sequence[str],
                                   target_mean: float = GENERATION_TARGET,
                                   comparison_target_mean: float | None = None,
                                   max_steps: int = 24,
                                   expected_calibration_images: int = 128,
                                   expected_comparison_images: int = 384,
                                   reference_profile_id: str = "phase10b1_reference_v1") -> dict[str, Any]:
    """Run the frozen 24-step geometric search on Calibration only."""
    ids = [str(value) for value in calibration_ids]
    comparisons = [str(value) for value in comparison_ids]
    if (len(ids) != expected_calibration_images or len(ids) != len(set(ids))
            or type(expected_calibration_images) is not int or expected_calibration_images <= 0):
        raise Stage3TeacherError("generation Calibration image count differs from its explicit profile")
    if (len(comparisons) != expected_comparison_images or len(comparisons) != len(set(comparisons))
            or type(expected_comparison_images) is not int or expected_comparison_images <= 0):
        raise Stage3TeacherError("generation Comparison image count differs from its explicit profile")
    if set(ids) & set(comparisons):
        raise Stage3TeacherError("Calibration and Comparison IDs overlap")
    if not math.isfinite(float(target_mean)) or target_mean <= 0:
        raise Stage3TeacherError("generation Calibration reference mean must be finite and positive")
    if comparison_target_mean is None or not math.isfinite(float(comparison_target_mean)) or comparison_target_mean <= 0:
        raise Stage3TeacherError("generation Comparison requires its frozen positive reference mean")
    if max_steps != 24:
        raise Stage3TeacherError("generation Calibration freezes exactly 24 geometric-search steps")
    by_id = {str(row["image_id"]): row for row in candidate_views}
    required_ids = set(ids) | set(comparisons)
    if len(by_id) != len(candidate_views) or required_ids - set(by_id):
        raise Stage3TeacherError("candidate cache is missing fixed cohort IDs or contains duplicate IDs")
    if any(str(row.get("cache_floor")) != str(GENERATION_CANDIDATE_FLOOR)
           for row in candidate_views if str(row["image_id"]) in required_ids):
        raise Stage3TeacherError("candidate cache floor must match the frozen 0.0001 local-NMS floor")
    low, high = 1e-4, 0.999999
    history = []
    ranked = []
    for index in range(int(max_steps)):
        threshold = math.sqrt(low * high)
        if threshold < GENERATION_CANDIDATE_FLOOR:
            raise Stage3TeacherError("log search fell below the stored candidate floor")
        counts = generation_count_at_threshold([by_id[key] for key in ids], threshold)
        mean = float(np.asarray(counts, dtype=np.float64).mean())
        residual = mean - float(target_mean)
        history.append({"iteration": index + 1, "threshold": threshold,
                        "mean_points": mean, "relative_residual": residual / target_mean})
        ranked.append((abs(residual), -threshold, threshold, mean))
        if abs(residual) <= GENERATION_CALIBRATION_TOLERANCE * target_mean:
            break
        if residual > 0:
            low = threshold
        else:
            high = threshold
    ranked.sort(key=lambda row: (row[0], row[1]))
    _, _, threshold, mean = ranked[0]
    residual = mean / float(target_mean) - 1.0
    if abs(residual) > GENERATION_CALIBRATION_TOLERANCE:
        raise Stage3TeacherError("frozen generation search did not meet the ±2% Calibration guard")
    comparison_counts = generation_count_at_threshold(
        [by_id[key] for key in comparisons], threshold)
    comparison_mean = float(np.asarray(comparison_counts, dtype=np.float64).mean())
    comparison_residual = comparison_mean / float(comparison_target_mean) - 1.0
    return {"schema": "stage3_generation_calibration_v1", "status": "COMPLETED",
            "reference_profile_id": reference_profile_id,
            "threshold": threshold, "target_mean_points_per_image": float(target_mean),
            "calibration_mean_points_per_image": mean, "relative_residual": residual,
            "calibration_ids_sha256": canonical_sha256(ids),
            "calibration_image_count": len(ids), "comparison_ids_sha256": canonical_sha256(comparisons),
            "comparison_image_count": len(comparisons), "comparison_image_ids": comparisons,
            "comparison_target_mean_points_per_image": float(comparison_target_mean),
            "comparison_mean_points_per_image": comparison_mean,
            "comparison_relative_residual": comparison_residual,
            "comparison_within_10pct": abs(comparison_residual) <= GENERATION_COMPARISON_TOLERANCE,
            "comparison_used_for_threshold_selection": False,
            "candidate_cache_sha256": canonical_sha256({
                "calibration": [by_id[key].get("candidate_cache_sha256") for key in ids],
                "comparison": [by_id[key].get("candidate_cache_sha256") for key in comparisons]}),
            "comparison_candidate_empty_image_rate": float(np.mean(np.asarray(comparison_counts) == 0)),
            "search": {"kind": "24_step_geometric", "initial_low": 1e-4,
                       "initial_high": 0.999999, "candidate_floor": GENERATION_CANDIDATE_FLOOR,
                       "stopping_tolerance": GENERATION_CALIBRATION_TOLERANCE,
                       "selection": "minimum absolute mean-count residual; ties prefer higher threshold",
                       "history": history}}


def final_positive_cells(points: np.ndarray, scores: np.ndarray, valid: np.ndarray,
                         *, threshold: float, border_px: int = 8,
                         image_hw=(240, 320)) -> int:
    """Reference retain order for a rendered view, including retain_partial."""
    from .stage3_geometry import mask_keypoints_by_score as _resolve
    point_tensor = torch.as_tensor(points, dtype=torch.float32)
    score_tensor = torch.as_tensor(scores, dtype=torch.float32)
    valid_tensor = torch.as_tensor(valid, dtype=torch.float32)
    keymap, _, _, _ = _resolve(point_tensor, score_tensor, valid_tensor,
                               size=image_hw, retain_threshold=threshold,
                               border_px=border_px)
    cells = F.pixel_unshuffle(keymap[None, None], 8)
    return int((cells.sum(1) > 0).sum().item())


def calibrate_retain_threshold(calibration_views: Sequence[dict[str, Any]], *,
                               calibration_ids: Sequence[str],
                               comparison_ids: Sequence[str],
                               calibration_view_ids: Sequence[str],
                               comparison_view_ids: Sequence[str],
                               target_mean: float,
                               comparison_target_mean: float,
                               comparison_views: Sequence[dict[str, Any]] | None = None,
                               expected_calibration_images: int = 128,
                               expected_comparison_images: int = 384,
                               expected_calibration_eligible_images: int = 126,
                               expected_comparison_eligible_images: int = 382,
                               reference_profile_id: str = "phase10b1_reference8_v1") -> dict[str, Any]:
    """Search 513 FP64 score quantiles plus .08 on post-geometry views.

    Every view record is the frozen post-geometry candidate sequence plus its
    pixel valid mask. `final_positive_cells` applies retain, Border8 and the
    stable cell winner resolver in that order.
    """
    ids = list(map(str, calibration_ids))
    cmp_ids = list(map(str, comparison_ids))
    if len(ids) != expected_calibration_images or len(set(ids)) != expected_calibration_images:
        raise Stage3TeacherError("retain Calibration image count differs from its explicit profile")
    if len(cmp_ids) != expected_comparison_images or len(set(cmp_ids)) != expected_comparison_images:
        raise Stage3TeacherError("retain Comparison image count differs from its explicit profile")
    if set(ids) & set(cmp_ids):
        raise Stage3TeacherError("retain Calibration and Comparison cohorts overlap")
    if (reference_profile_id == "phase10b1_reference8_v1"
            and float(target_mean) != RETAIN_REFERENCE_TARGET_FREEZE):
        raise Stage3TeacherError("retain Calibration target must be the Phase 10B.1 Reference8 mean")
    if (reference_profile_id == "phase10b1_reference8_v1"
            and float(comparison_target_mean) != RETAIN_COMPARISON_REFERENCE_FREEZE):
        raise Stage3TeacherError("retain Comparison target must be its separate Phase 10B.1 Reference8 mean")
    cal_view_ids = list(map(str, calibration_view_ids))
    cmp_view_ids = list(map(str, comparison_view_ids))
    if (len(cal_view_ids) != expected_calibration_eligible_images
            or len(set(cal_view_ids)) != expected_calibration_eligible_images
            or len(cmp_view_ids) != expected_comparison_eligible_images
            or len(set(cmp_view_ids)) != expected_comparison_eligible_images):
        raise Stage3TeacherError("retain geometry eligibility differs from its explicit profile")
    if set(cal_view_ids) - set(ids) or set(cmp_view_ids) - set(cmp_ids):
        raise Stage3TeacherError("retain view IDs fall outside the fixed image cohorts")
    if len(calibration_views) != expected_calibration_eligible_images * 2:
        raise Stage3TeacherError("retain Calibration view count differs from its explicit profile")
    if (comparison_views is not None
            and len(comparison_views) != expected_comparison_eligible_images * 2):
        raise Stage3TeacherError("retain Comparison view count differs from its explicit profile")

    def verify_views(items, eligible_ids, label):
        grouped: dict[str, int] = {}
        identities = []
        for index, item in enumerate(items):
            image_id = str(item.get("image_id", ""))
            if image_id not in set(eligible_ids):
                raise Stage3TeacherError(f"retain {label} view is outside the frozen eligible subset")
            grouped[image_id] = grouped.get(image_id, 0) + 1
            view_name = str(item.get("view", index % 2))
            identities.append((image_id, view_name))
        if set(grouped) != set(eligible_ids) or any(count != 2 for count in grouped.values()):
            raise Stage3TeacherError(f"retain {label} must include two views per eligible image")
        if len(set(identities)) != len(identities):
            raise Stage3TeacherError(f"retain {label} contains duplicate image/view identities")
        return identities

    cal_identities = verify_views(calibration_views, cal_view_ids, "Calibration")
    scores = []
    for item in calibration_views:
        raw_scores = np.asarray(item["scores"], dtype=np.float32).astype(np.float64)
        geo = np.asarray(item["geometry_valid"], dtype=bool)
        if raw_scores.ndim != 1 or raw_scores.shape != geo.shape or not np.isfinite(raw_scores[geo]).all():
            raise Stage3TeacherError("retain Calibration score cache is malformed or nonfinite")
        scores.extend(raw_scores[geo].tolist())
    if not scores:
        raise Stage3TeacherError("retain Calibration has no geometry-valid teacher scores")
    grid = np.unique(np.concatenate((np.quantile(np.asarray(scores, dtype=np.float64),
                                                  np.linspace(0.0, 1.0, RETAIN_CANDIDATES)),
                                     np.asarray([0.08], dtype=np.float64))))
    results = []
    for threshold in grid:
        counts = [final_positive_cells(item["points"], item["scores"], item["valid"],
                                       threshold=float(threshold), border_px=8)
                  for item in calibration_views]
        mean = float(np.asarray(counts, dtype=np.float64).mean())
        residual = mean / float(target_mean) - 1.0
        results.append({"threshold": float(threshold), "mean_final_positive_cells": mean,
                        "target_reference8_mean": float(target_mean),
                        "absolute_residual": abs(mean - target_mean),
                        "relative_residual": residual,
                        "empty_view_rate": float(np.mean(np.asarray(counts) == 0))})
    best = min(results, key=lambda row: (row["absolute_residual"], -row["threshold"]))
    if abs(best["relative_residual"]) > RETAIN_CALIBRATION_TOLERANCE:
        raise Stage3TeacherError("frozen retain search did not meet its ±2% Calibration guard")
    comparison_result = None
    if comparison_views is not None:
        cmp_identities = verify_views(comparison_views, cmp_view_ids, "Comparison")
        counts = [final_positive_cells(item["points"], item["scores"], item["valid"],
                                       threshold=best["threshold"], border_px=8)
                  for item in comparison_views]
        mean = float(np.mean(counts))
        residual = mean / float(comparison_target_mean) - 1.0
        empty_rate = float(np.mean(np.asarray(counts) == 0))
        comparison_result = {"view_count": len(counts), "mean_final_positive_cells": mean,
                             "target_reference8_mean": float(comparison_target_mean),
                             "relative_residual": residual, "empty_view_rate": empty_rate,
                             "within_10pct": abs(residual) <= RETAIN_COMPARISON_TOLERANCE,
                             "empty_view_rate_at_most_1pct": empty_rate <= EMPTY_VIEW_MAX_RATE}
    return {"schema": "stage3_retain_calibration_v1", "status": "COMPLETED",
            "reference_profile_id": reference_profile_id,
            "threshold": best["threshold"], "target_mean_positive_cells_per_view": float(target_mean),
            "comparison_target_mean_positive_cells_per_view": float(comparison_target_mean),
            "calibration_view_count": len(calibration_views),
            "calibration_image_count": len(ids), "calibration_ids_sha256": canonical_sha256(ids),
            "comparison_image_count": len(cmp_ids), "comparison_ids_sha256": canonical_sha256(cmp_ids),
            "comparison_views": comparison_result,
            "calibration_view_ids_sha256": canonical_sha256(cal_view_ids),
            "comparison_view_ids_sha256": canonical_sha256(cmp_view_ids),
            "calibration_image_ids_with_views": cal_view_ids,
            "comparison_image_ids_with_views": cmp_view_ids,
            "calibration_view_order_sha256": canonical_sha256(cal_identities),
            "comparison_view_order_sha256": canonical_sha256(cmp_identities) if comparison_views is not None else None,
            "candidate_grid": {"kind": "513 quantiles plus 0.08", "threshold_count": len(grid),
                               "selection": "minimum absolute final-cell residual; ties prefer higher threshold"},
            "best": best, "history": results,
            "score_comparison": "float64(stored float32 score) >= retain_threshold",
            "target_resolution": reference_profile_id}


_GATE_IDS = (
    "candidate_checkpoint_identity",
    "cache_to_direct_export_parity",
    "comparison_labels_manifest_and_score_identity",
    "generation_calibration_within_2pct",
    "comparison_generation_density_within_10pct",
    "retain_calibration_final_cells_within_2pct",
    "retain_comparison_final_cells_within_10pct",
    "comparison_empty_teacher_view_rate_at_most_1pct",
    "homography_R1_not_more_than_2pp_lower",
    "homography_R3_not_more_than_2pp_lower",
    "homography_RMSE_not_more_than_10pct_worse",
    "internal_seam_band_density_not_down_20pct",
    "no_new_isolated_black_frame_artifact_response",
)


def _evaluate_stage3_quality_gates(metrics: dict[str, Any], *,
                                   expected_denominators: tuple[int, int, int, int, int]
                                   ) -> dict[str, Any]:
    """Shared frozen inequalities for the formal pilot and reduced fixture."""
    try:
        parent = metrics["identity"]
        generation = metrics["generation"]
        retain = metrics["retain"]
        homography = metrics["homography"]
        seam = metrics["seam"]
        artifacts = metrics["black_frame_artifacts"]
        parent_sha = parent["selection_parent_sha256"]
        identity_ok = (isinstance(parent_sha, str) and re.fullmatch(r"[0-9a-f]{64}", parent_sha)
                       is not None and parent_sha == parent["teacher_parent_sha256"] ==
                       parent["initialization_parent_sha256"] ==
                       parent["candidate_checkpoint_sha256"] ==
                       parent["expected_candidate_checkpoint_sha256"] and
                       parent["selection_receipt_verified"] is True and
                       parent["selected_checkpoint_verified"] is True and
                       parent["candidate_checkpoint_bytes_verified"] is True)
        comparison_identity_ok = (generation["comparison_manifest_verified"] is True and
                                  generation["comparison_order_verified"] is True and
                                  generation["comparison_checkpoint_identity_verified"] is True and
                                  generation["comparison_labels_and_scores_identity"] is True)
        gen_cal = float(generation["calibration_relative_residual"])
        gen_cmp = float(generation["comparison_relative_residual"])
        retain_cal = float(retain["calibration_relative_residual"])
        retain_cmp = float(retain["comparison_relative_residual"])
        empty = float(retain["comparison_empty_view_rate"])
        h1_ref, h1 = float(homography["reference_r1"]), float(homography["candidate_r1"])
        h3_ref, h3 = float(homography["reference_r3"]), float(homography["candidate_r3"])
        rmse_ref, rmse = float(homography["reference_rmse"]), float(homography["candidate_rmse"])
        reference_seam_points = int(seam["reference_0_8_points"])
        candidate_seam_points = int(seam["candidate_0_8_points"])
        reference_seam_area = float(seam["reference_0_8_pixel_area"])
        candidate_seam_area = float(seam["candidate_0_8_pixel_area"])
        if (min(reference_seam_points, candidate_seam_points) < 0
                or not all(math.isfinite(area) and area > 0
                           for area in (reference_seam_area, candidate_seam_area))):
            raise ValueError("seam gate requires nonnegative detections and positive area denominators")
        seam_ratio = (candidate_seam_points / candidate_seam_area) / (
            reference_seam_points / reference_seam_area)
        black_fixture_ids = list(artifacts["fixture_ids"])
        black_ok = (black_fixture_ids == ["black_frame_8", "black_frame_17"] and
                    artifacts["all_reference_conditions_present"] is True and
                    artifacts["new_isolated_responses"] == 0)
        numeric = (gen_cal, gen_cmp, retain_cal, retain_cmp, empty, h1_ref, h1,
                   h3_ref, h3, rmse_ref, rmse, seam_ratio)
        denominators = (generation["calibration_images"], generation["comparison_images"],
                        retain["calibration_views"], retain["comparison_views"], homography["images"])
        if (not all(math.isfinite(value) for value in numeric)
                or not 0 <= empty <= 1 or not 0 <= h1_ref <= h3_ref <= 1
                or not 0 <= h1 <= h3 <= 1 or rmse_ref <= 0 or rmse < 0
                or any(type(n) is not int for n in denominators)
                or denominators != expected_denominators):
            raise ValueError("gate metrics contain nonfinite or invalid reference values")
        checks = {
            _GATE_IDS[0]: identity_ok,
            _GATE_IDS[1]: (metrics["parity"]["cache_to_direct_exact"] is True and
                           metrics["parity"]["point_arrays_exact"] is True and
                           metrics["parity"]["score_arrays_exact"] is True),
            _GATE_IDS[2]: comparison_identity_ok,
            _GATE_IDS[3]: abs(gen_cal) <= GENERATION_CALIBRATION_TOLERANCE,
            _GATE_IDS[4]: abs(gen_cmp) <= GENERATION_COMPARISON_TOLERANCE,
            _GATE_IDS[5]: abs(retain_cal) <= RETAIN_CALIBRATION_TOLERANCE,
            _GATE_IDS[6]: abs(retain_cmp) <= RETAIN_COMPARISON_TOLERANCE,
            _GATE_IDS[7]: empty <= EMPTY_VIEW_MAX_RATE,
            _GATE_IDS[8]: h1 - h1_ref >= -0.02,
            _GATE_IDS[9]: h3 - h3_ref >= -0.02,
            _GATE_IDS[10]: rmse <= 1.10 * rmse_ref,
            _GATE_IDS[11]: seam_ratio >= 0.80,
            _GATE_IDS[12]: black_ok,
        }
        details = {"generation_calibration_denominator_images": int(generation["calibration_images"]),
                   "generation_comparison_denominator_images": int(generation["comparison_images"]),
                   "retain_calibration_denominator_views": int(retain["calibration_views"]),
                   "retain_comparison_denominator_views": int(retain["comparison_views"]),
                   "homography_denominator_images": int(homography["images"]),
                   "homography_r1_delta_pp": 100 * (h1 - h1_ref),
                   "homography_r3_delta_pp": 100 * (h3 - h3_ref),
                   "homography_rmse_relative_residual": rmse / rmse_ref - 1,
                   "seam_density_ratio": seam_ratio,
                   "seam_reference_denominator_pixels": reference_seam_area,
                   "seam_candidate_denominator_pixels": candidate_seam_area,
                   "black_frame_fixture_ids": black_fixture_ids,
                   "new_isolated_black_frame_responses": artifacts["new_isolated_responses"]}
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        return {"schema": GATE_SOURCE_ID, "status": "INCOMPLETE", "checks": {},
                "missing_or_invalid": str(error), "formal_pilot_receipt_issued": False}
    return {"schema": GATE_SOURCE_ID, "status": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks, "details": details,
            "gate_ids": list(_GATE_IDS), "formal_pilot_receipt_issued": False}


def evaluate_stage3_quality_gates(
        metrics: dict[str, Any], *,
        expected_denominators: tuple[int, int, int, int, int] = (128, 384, 252, 764, 64)
        ) -> dict[str, Any]:
    """Evaluate the frozen 13 gates; only the explicit profile sizes may vary."""
    if (not isinstance(expected_denominators, tuple) or len(expected_denominators) != 5
            or any(type(value) is not int or value <= 0 for value in expected_denominators)):
        return {"schema": GATE_SOURCE_ID, "status": "INCOMPLETE", "checks": {},
                "missing_or_invalid": "expected denominator profile is invalid",
                "formal_pilot_receipt_issued": False}
    return _evaluate_stage3_quality_gates(metrics, expected_denominators=expected_denominators)


def write_teacher_label(path: Path, *, image_id: str, image_sha256: str,
                        source_hw: tuple[int, int], points: np.ndarray, scores: np.ndarray,
                        coverage: np.ndarray, parent_checkpoint_sha256: str,
                        generation_threshold: float, generation_receipt_sha256: str,
                        retain_receipt_sha256: str, pilot_gate_receipt_sha256: str,
                        source_sha256: str, config_sha256: str, seed: int,
                        export_metadata: dict[str, Any] | None = None,
                        protocol_id: str = TEACHER_PROTOCOL_ID) -> str:
    """Write an immutable one-image NPZ with the frozen typed label arrays."""
    path = Path(path)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    raw_coverage = np.asarray(coverage)
    if raw_coverage.dtype.kind not in "uib" or not np.isin(raw_coverage, (0, 1)).all():
        raise Stage3TeacherError("teacher coverage must contain only binary 0/1 values")
    coverage = np.asarray(raw_coverage, dtype=np.uint8)
    height, width = map(int, source_hw)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if (not isinstance(image_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", image_id)
            or not isinstance(image_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", image_sha256)
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (parent_checkpoint_sha256, generation_receipt_sha256,
                                 retain_receipt_sha256, pilot_gate_receipt_sha256,
                                 source_sha256, config_sha256))
            or type(seed) is not int or seed < 0):
        raise Stage3TeacherError("teacher image and parent/receipt identities require explicit SHA256 values")
    if height < 1 or width < 1 or not math.isfinite(float(generation_threshold)):
        raise Stage3TeacherError("teacher image dimensions and threshold must be finite and positive")
    if not 0 < float(generation_threshold) < 1:
        raise Stage3TeacherError("generation threshold must lie strictly between 0 and 1")
    if len(points) != len(scores) or coverage.shape != (height, width):
        raise Stage3TeacherError("teacher points/scores/coverage shape mismatch")
    if export_metadata is None:
        export_metadata = {}
    if not isinstance(export_metadata, dict):
        raise Stage3TeacherError("teacher export metadata must be a JSON mapping")
    try:
        export_metadata_json = json.dumps(export_metadata, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise Stage3TeacherError("teacher export metadata must contain finite JSON values") from error
    if not np.isfinite(points).all() or not np.isfinite(scores).all():
        raise Stage3TeacherError("teacher point coordinates and scores must be finite")
    if (scores < 0).any() or (scores > 1).any():
        raise Stage3TeacherError("teacher scores must lie in [0,1]")
    if len(points) and ((points[:, 0] < 0).any() or (points[:, 0] > width - 1).any() or
                        (points[:, 1] < 0).any() or (points[:, 1] > height - 1).any() or
                        (scores < float(generation_threshold)).any()):
        raise Stage3TeacherError("teacher points must be in bounds and pass generation threshold")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise Stage3TeacherError("teacher label directory cannot be a symlink")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, points=points, scores=scores, coverage=coverage,
                                image_id=np.asarray(image_id), image_sha256=np.asarray(image_sha256),
                                source_width=np.int32(width), source_height=np.int32(height),
                                coordinate_order=np.asarray("xy"),
                                parent_checkpoint_sha256=np.asarray(parent_checkpoint_sha256),
                                generation_threshold=np.float64(generation_threshold),
                                generation_calibration_receipt_sha256=np.asarray(generation_receipt_sha256),
                                retain_calibration_receipt_sha256=np.asarray(retain_receipt_sha256),
                                pilot_gate_receipt_sha256=np.asarray(pilot_gate_receipt_sha256),
                                source_sha256=np.asarray(source_sha256),
                                config_sha256=np.asarray(config_sha256),
                                generation_seed=np.int64(seed),
                                export_metadata_json=np.asarray(export_metadata_json),
                                source_protocol_id=np.asarray(protocol_id))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return sha256_file(path)


def verify_teacher_manifest(root: str | Path, manifest: dict[str, Any], *,
                            expected_ids: Sequence[str], expected_parent_sha256: str,
                            expected_generation_receipt_sha256: str,
                            expected_retain_receipt_sha256: str,
                            expected_pilot_gate_receipt_sha256: str,
                            image_sha256_by_id: dict[str, str] | None = None,
                            source_hw_by_id: dict[str, tuple[int, int]] | None = None,
                            progress=None) -> dict[str, Any]:
    """Verify exact manifest coverage, per-file SHA, arrays and lineage."""
    root = Path(root)
    expected = list(map(str, expected_ids))
    records = manifest.get("image_records")
    if manifest.get("status") != "COMPLETED" or manifest.get("complete") is not True:
        raise Stage3TeacherError("teacher manifest is not complete")
    if manifest.get("images") != expected or not isinstance(records, list):
        raise Stage3TeacherError("teacher image list/order differs from expected split")
    if len(expected) != len(set(expected)) or len(records) != len(expected):
        raise Stage3TeacherError("teacher manifest has duplicate or missing images")
    if (manifest.get("schema") != "stage3_full_image_teacher_writer_v1"
            or manifest.get("protocol_id") != TEACHER_PROTOCOL_ID
            or manifest.get("format_id") != TEACHER_FORMAT_ID):
        raise Stage3TeacherError("teacher manifest protocol or label-format identity mismatch")
    if manifest.get("parent_checkpoint_sha256") != expected_parent_sha256:
        raise Stage3TeacherError("teacher parent checkpoint identity mismatch")
    if manifest.get("generation_calibration_receipt_sha256") != expected_generation_receipt_sha256:
        raise Stage3TeacherError("generation receipt identity mismatch")
    if manifest.get("retain_calibration_receipt_sha256") != expected_retain_receipt_sha256:
        raise Stage3TeacherError("retain receipt identity mismatch")
    if manifest.get("pilot_gate_receipt_sha256") != expected_pilot_gate_receipt_sha256:
        raise Stage3TeacherError("pilot gate receipt identity mismatch")
    protocol_keys = ("schema", "protocol_id", "format_id", "parent_checkpoint_sha256",
                     "generation_threshold", "generation_calibration_receipt_sha256",
                     "retain_calibration_receipt_sha256", "pilot_gate_receipt_sha256",
                     "source_sha256", "config_sha256", "seed", "fixture_only", "images",
                     "image_rows_sha256")
    if "retain_threshold" in manifest:
        protocol_keys += ("retain_threshold", "profile")
        if (not 0 < float(manifest["retain_threshold"]) < 1
                or manifest.get("profile") not in ("custom", "formal")):
            raise Stage3TeacherError("invalid teacher retain threshold or profile")
    if (any(key not in manifest for key in protocol_keys)
            or manifest.get("protocol_sha256") != canonical_sha256(
                {key: manifest[key] for key in protocol_keys})):
        raise Stage3TeacherError("teacher manifest protocol digest mismatch")
    if manifest.get("output_sha256") != canonical_sha256(records):
        raise Stage3TeacherError("teacher manifest aggregate output digest mismatch")
    seen = []
    for record in progress_iter(records, progress, "Verifying Stage 3 teacher labels", len(records)):
        image_id = str(record["image_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", image_id):
            raise Stage3TeacherError("teacher manifest contains an invalid image ID")
        seen.append(image_id)
        relative = Path(str(record.get("path", "")))
        if (relative.is_absolute() or ".." in relative.parts or relative.name != f"{image_id}.npz"
                or len(relative.parts) != 1):
            raise Stage3TeacherError(f"unsafe teacher label path: {image_id}")
        label = root / relative
        if label.is_symlink() or not label.is_file() or sha256_file(label) != record.get("label_sha256"):
            raise Stage3TeacherError(f"teacher label missing or hash mismatch: {image_id}")
        with np.load(label, allow_pickle=False) as data:
            points, scores, coverage = data["points"], data["scores"], data["coverage"]
            hw = (int(data["source_height"]), int(data["source_width"]))
            if min(hw) < 1 or (source_hw_by_id is not None and hw != source_hw_by_id.get(image_id)):
                raise Stage3TeacherError(f"teacher source dimensions differ: {image_id}")
            if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 2:
                raise Stage3TeacherError(f"teacher point dtype/shape mismatch: {image_id}")
            if scores.dtype != np.float32 or scores.shape != (len(points),):
                raise Stage3TeacherError(f"teacher score dtype/shape mismatch: {image_id}")
            if coverage.dtype != np.uint8 or coverage.shape != hw:
                raise Stage3TeacherError(f"teacher coverage dtype/shape mismatch: {image_id}")
            if not np.isin(coverage, (0, 1)).all():
                raise Stage3TeacherError(f"teacher coverage must be binary: {image_id}")
            if not np.isfinite(points).all() or not np.isfinite(scores).all():
                raise Stage3TeacherError(f"teacher contains nonfinite points/scores: {image_id}")
            if (scores < 0).any() or (scores > 1).any():
                raise Stage3TeacherError(f"teacher scores are outside [0,1]: {image_id}")
            if len(points) and ((points[:, 0] < 0).any() or (points[:, 0] > hw[1] - 1).any() or
                                (points[:, 1] < 0).any() or (points[:, 1] > hw[0] - 1).any()):
                raise Stage3TeacherError(f"teacher coordinate out of bounds: {image_id}")
            if str(data["image_id"].item()) != image_id:
                raise Stage3TeacherError(f"embedded teacher image ID mismatch: {image_id}")
            if (record.get("source_height") != hw[0] or record.get("source_width") != hw[1]
                    or record.get("point_count") != len(points)
                    or record.get("coverage_pixels") != int(coverage.sum())):
                raise Stage3TeacherError(f"teacher manifest row dimensions/counts differ: {image_id}")
            export = json.loads(str(data["export_metadata_json"].item()))
            if not isinstance(export, dict) or any(record.get(key) != value for key, value in export.items()):
                raise Stage3TeacherError(f"teacher manifest row export metadata differs: {image_id}")
            if str(data["coordinate_order"].item()) != "xy":
                raise Stage3TeacherError(f"teacher coordinate order differs: {image_id}")
            if str(data["parent_checkpoint_sha256"].item()) != expected_parent_sha256:
                raise Stage3TeacherError(f"embedded teacher parent mismatch: {image_id}")
            if (str(data["generation_calibration_receipt_sha256"].item()) != expected_generation_receipt_sha256
                    or str(data["retain_calibration_receipt_sha256"].item()) != expected_retain_receipt_sha256
                    or str(data["pilot_gate_receipt_sha256"].item()) != expected_pilot_gate_receipt_sha256):
                raise Stage3TeacherError(f"embedded teacher receipt lineage mismatch: {image_id}")
            if (str(data["source_protocol_id"].item()) != TEACHER_PROTOCOL_ID
                    or float(data["generation_threshold"]) != manifest.get("generation_threshold")):
                raise Stage3TeacherError(f"embedded teacher generation protocol differs: {image_id}")
            if (manifest.get("source_sha256") is not None and
                    str(data["source_sha256"].item()) != manifest.get("source_sha256")):
                raise Stage3TeacherError(f"embedded teacher source identity differs: {image_id}")
            if (manifest.get("config_sha256") is not None and
                    str(data["config_sha256"].item()) != manifest.get("config_sha256")):
                raise Stage3TeacherError(f"embedded teacher config identity differs: {image_id}")
            if (manifest.get("seed") is not None and
                    int(data["generation_seed"]) != manifest.get("seed")):
                raise Stage3TeacherError(f"embedded teacher seed identity differs: {image_id}")
            if image_sha256_by_id is not None and str(data["image_sha256"].item()) != image_sha256_by_id.get(image_id):
                raise Stage3TeacherError(f"embedded teacher input image hash mismatch: {image_id}")
            if image_sha256_by_id is not None and record.get("image_sha256") != image_sha256_by_id.get(image_id):
                raise Stage3TeacherError(f"teacher input image hash mismatch: {image_id}")
            if record.get("image_sha256") != str(data["image_sha256"].item()):
                raise Stage3TeacherError(f"teacher manifest embedded input hash differs: {image_id}")
            if len(points) and (scores < float(data["generation_threshold"])).any():
                raise Stage3TeacherError(f"teacher includes scores below generation threshold: {image_id}")
    if seen != expected:
        raise Stage3TeacherError("teacher record order differs from expected split")
    actual_files = {path.name for path in root.glob("*.npz")}
    expected_files = {f"{image_id}.npz" for image_id in expected}
    if actual_files != expected_files:
        raise Stage3TeacherError("teacher directory has missing or extra NPZ files")
    return {"status": "PASS", "images": len(seen), "unique_ids": len(set(seen)),
            "teacher_files": len(actual_files), "parent_checkpoint_sha256": expected_parent_sha256}


__all__ = [
    "TEACHER_PROTOCOL_ID", "TEACHER_FORMAT_ID", "TILE_HW", "TILE_STRIDE_HW",
    "HA_OBSERVATIONS", "HA_VALID_MARGIN", "HA_MICROBATCH", "TILE_BATCH_SIZE",
    "GENERATION_CANDIDATE_FLOOR", "GENERATION_TARGET", "RETAIN_CANDIDATES",
    "RETAIN_REFERENCE_TARGET_FREEZE", "RETAIN_COMPARISON_REFERENCE_FREEZE",
    "Stage3TeacherError", "FullImageTeacherWriter", "sha256_file",
    "canonical_sha256", "tile_starts", "tile_origins", "owner_map",
    "merge_tile_keypoints", "tile_seed", "sample_tile_homographies",
    "homographic_adaptation_tile", "homographic_adaptation_tiles",
    "export_full_image_teacher",
    "calibrate_generation_threshold", "calibrate_retain_threshold",
    "final_positive_cells", "evaluate_stage3_quality_gates",
    "build_pilot_gate_fixture_receipt", "guard_formal_stage3", "write_teacher_label",
    "verify_teacher_manifest",
]
