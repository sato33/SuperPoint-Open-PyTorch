"""Resumable official dataset downloads with staged, non-overwriting extraction."""
from __future__ import annotations

import errno
from . import _locking as fcntl
import json
import os
import re
import secrets
import stat
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from .config import LoadedConfig, load_data_sources, validate_data_sources
from .paths import PathSafetyError, DatasetPaths
from .storage import sha256_file
from .storage import atomic_write_json
from .cli_progress import progress_iter


class DownloadError(RuntimeError):
    pass


@dataclass(frozen=True)
class DownloadResult:
    dataset: str
    status: str
    message: str
    directory: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"dataset": self.dataset, "status": self.status, "message": self.message, "directory": self.directory}


def download_datasets(
    paths: DatasetPaths,
    *,
    selected: str = "all",
    accept_terms: bool = False,
    config: LoadedConfig | None = None,
    opener=None,
    progress=None,
) -> list[DownloadResult]:
    loaded = config or load_data_sources()
    validate_data_sources(loaded.values)
    datasets = loaded.values["datasets"]
    if selected != "all" and selected not in datasets:
        raise DownloadError(f"unknown dataset: {selected}")
    if paths.data.is_symlink():
        names = list(datasets) if selected == "all" else [selected]
        return [DownloadResult(name, "FAILED", "Repository data/ must not be a symlink.") for name in names]
    names = list(datasets) if selected == "all" else [selected]
    results: list[DownloadResult] = []
    for name in progress_iter(names, progress, "Processing dataset downloads", len(names)):
        source = datasets[name]
        try:
            existing = _existing_dataset_result(paths, name, source)
        except (OSError, ValueError) as error:
            results.append(DownloadResult(name, "FAILED", f"{type(error).__name__}: {error}"))
            continue
        if existing is not None:
            results.append(existing)
            continue
        if not source["auto_download"]:
            results.append(DownloadResult(name, "MANUAL_REQUIRED", f"{source['guidance']} Official source: {source['official_source']}"))
            continue
        if source["requires_terms_acceptance"] and not accept_terms:
            results.append(DownloadResult(name, "TERMS_NOT_ACCEPTED", "Confirm the official dataset terms before download."))
            continue
        try:
            results.append(_download_one(paths, name, source, opener=opener, progress=progress))
        except Exception as error:
            results.append(DownloadResult(name, "FAILED", f"{type(error).__name__}: {error}"))
    return results


def _existing_dataset_result(paths: DatasetPaths, name: str, source: dict[str, Any]) -> DownloadResult | None:
    destination = paths.dataset(name)
    if not destination.is_symlink() and not destination.exists():
        return None
    if _read_complete_marker(destination, name, source):
        return DownloadResult(name, "SKIPPED_COMPLETE", "Existing complete dataset matches configured source and version.", f"data/{name}")
    return DownloadResult(name, "SKIPPED_EXISTING", "Existing directory or symlink is preserved; it has no matching completion marker.", f"data/{name}")


def _download_one(paths: DatasetPaths, name: str, source: dict[str, Any], *, opener=None, progress=None) -> DownloadResult:
    destination = paths.dataset(name)
    paths.ensure_internal_dir("data/.downloads")
    paths.ensure_internal_dir("data/.staging")
    cache_dir = paths.ensure_internal_dir(f"data/.downloads/{name}")
    lock_path = cache_dir / ".download.lock"
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(lock_fd, "r+b") as lock_stream:
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DownloadError(f"download lock is held for {name}") from error
        try:
            # Recheck after taking the per-dataset lock.
            if destination.is_symlink() or destination.exists():
                return DownloadResult(name, "SKIPPED_EXISTING", "Dataset path appeared during download setup; it was preserved.", f"data/{name}")
            downloaded: list[tuple[dict[str, Any], Path, str]] = []
            for archive in source["archives"]:
                if progress is not None:
                    progress.note(f"{name}: downloading archive {archive['name']}")
                file_path, digest = _obtain_archive(cache_dir, source, archive, opener=opener,
                                                     progress=progress, dataset=name)
                downloaded.append((archive, file_path, digest))
            attempt_id = secrets.token_hex(8)
            stage = paths.staging / f"{name}-{_slug(source['version'])}-{attempt_id}"
            stage.mkdir(mode=0o700)
            attempt = {
                "schema_version": 1,
                "dataset": name,
                "version": source["version"],
                "status": "EXTRACTING",
                "archives": [],
            }
            atomic_write_json(stage / ".download_attempt.json", attempt)
            try:
                seen: set[str] = set()
                for archive, archive_path, digest in downloaded:
                    if progress is not None:
                        progress.note(f"{name}: extracting {archive['name']}")
                    _safe_extract(archive_path, stage, archive, seen, progress=progress)
                    attempt["archives"].append({
                        "name": archive["name"],
                        "url": archive["url"],
                        "sha256": digest,
                        "verification": "official_checksum" if archive["sha256"] else "downloaded_content_sha256_only",
                    })
                    atomic_write_json(stage / ".download_attempt.json", attempt)
                if progress is not None:
                    progress.note(f"{name}: validating and publishing archive contents | Output: {destination}")
                _normalize_dataset_layout(stage, name)
                _validate_downloaded_dataset(stage, name, source, progress=progress)
                marker = {
                    "schema_version": 1,
                    "dataset": name,
                    "version": source["version"],
                    "source": source["official_source"],
                    "status": "COMPLETED",
                    "archives": attempt["archives"],
                }
                atomic_write_json(stage / ".dataset_complete.json", marker)
                attempt["status"] = "COMPLETED"
                atomic_write_json(stage / ".download_attempt.json", attempt)
                _promote_noreplace(stage, destination)
            except BaseException as error:
                (stage / ".dataset_complete.json").unlink(missing_ok=True)
                attempt["status"] = "INCOMPLETE"
                attempt["failure"] = {"type": type(error).__name__, "message": str(error)[:1000]}
                try:
                    atomic_write_json(stage / ".download_attempt.json", attempt)
                except OSError:
                    pass
                raise
            return DownloadResult(name, "DOWNLOADED", "Archives verified and safely extracted.", f"data/{name}")
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")[:40] or "dataset"


def _normalize_dataset_layout(stage: Path, name: str) -> None:
    """Flatten the single named wrapper used by the official evaluation archives."""
    wrapper = {"hpatches": "hpatches-sequences-release", "megadepth": "megadepth1500"}.get(name)
    if wrapper is None:
        return
    nested = stage / wrapper
    if not nested.is_dir() or nested.is_symlink():
        return
    for child in nested.iterdir():
        target = stage / child.name
        if target.exists() or target.is_symlink():
            raise DownloadError(f"dataset wrapper normalization collides at {child.name}")
    for child in nested.iterdir():
        os.replace(child, stage / child.name)
    nested.rmdir()


def _validate_downloaded_dataset(root: Path, name: str, source: dict[str, Any], *, progress=None) -> None:
    _validate_expected(root, source["expected_paths"])
    if name in ("hpatches", "megadepth"):
        from .data_setup import verify_evaluation_dataset
        from .evaluation_paths import EvaluationPaths

        kwargs = {"progress": progress} if progress is not None else {}
        verify_evaluation_dataset(EvaluationPaths(root.parent, datasets={name: root}), name, **kwargs)


def _read_complete_marker(destination: Path, name: str, source: dict[str, Any]) -> bool:
    if destination.is_symlink() or not destination.is_dir():
        return False
    marker_path = destination / ".dataset_complete.json"
    if marker_path.is_symlink() or not marker_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(marker, dict):
        return False
    matches = (
        type(marker.get("schema_version")) is int and marker["schema_version"] == 1
        and marker.get("dataset") == name
        and marker.get("version") == source["version"]
        and marker.get("source") == source["official_source"]
        and marker.get("status") == "COMPLETED"
    )
    if not matches or not isinstance(marker.get("archives"), list):
        return False
    archived = marker["archives"]
    if any(not isinstance(item, dict) for item in archived):
        return False
    if [item.get("name") for item in archived] != [item["name"] for item in source["archives"]]:
        return False
    for receipt, source_archive in zip(archived, source["archives"]):
        digest = receipt.get("sha256")
        if (receipt.get("url") != source_archive["url"]
                or not isinstance(digest, str)
                or receipt.get("verification") != ("official_checksum" if source_archive["sha256"]
                                                    else "downloaded_content_sha256_only")
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or (source_archive["sha256"] and digest.lower() != source_archive["sha256"].lower())):
            return False
    try:
        _validate_downloaded_dataset(destination, name, source)
    except (OSError, ValueError, RuntimeError):
        return False
    return True


def _obtain_archive(cache_dir: Path, source: dict[str, Any], archive: dict[str, Any], *, opener=None,
                    progress=None, dataset=None) -> tuple[Path, str]:
    final_path = cache_dir / archive["name"]
    receipt_path = cache_dir / f"{archive['name']}.receipt.json"
    part_path = cache_dir / f"{archive['name']}.part"
    metadata_path = cache_dir / f"{archive['name']}.part.json"
    identity = {"dataset_version": source["version"], "url": archive["url"],
                "name": archive["name"], "official_sha256": archive["sha256"]}
    if final_path.exists() or final_path.is_symlink():
        if final_path.is_symlink() or not final_path.is_file() or receipt_path.is_symlink() or not receipt_path.is_file():
            raise DownloadError(f"unverified archive cache path already exists: {archive['name']}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        size = final_path.stat().st_size
        if (_receipt_matches(receipt, source, archive) and 0 < size <= archive["max_download_bytes"]
                and size == receipt.get("bytes")):
            digest = sha256_file(final_path)
            if digest == receipt.get("sha256") and (archive["sha256"] is None or digest == archive["sha256"].lower()):
                return final_path, digest
        raise DownloadError(f"cached archive verification failed: {archive['name']}")

    meta = identity
    if metadata_path.exists() or metadata_path.is_symlink():
        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise DownloadError(f"partial download metadata is unsafe: {archive['name']}")
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not _receipt_matches(meta, source, archive):
            raise DownloadError(f"partial download source/version mismatch; preserved {archive['name']}.part")
    elif part_path.exists() or part_path.is_symlink():
        raise DownloadError(f"partial download has no source metadata: {archive['name']}")

    offset = 0
    digest = None
    etag = meta.get("etag")
    if part_path.exists() or part_path.is_symlink():
        info = part_path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise DownloadError(f"partial download path is unsafe: {archive['name']}")
        if info.st_size > archive["max_download_bytes"]:
            raise DownloadError("partial archive exceeds configured download size limit")
        if info.st_size and info.st_size == meta.get("bytes_written") and meta.get("prefix_sha256"):
            digest = sha256_file(part_path)
            if digest != meta["prefix_sha256"]:
                raise DownloadError(f"partial archive hash mismatch; preserved {archive['name']}.part")
            prior_total = meta.get("expected_total_bytes")
            if _strong_etag(etag) and (prior_total is None or type(prior_total) is int and info.st_size < prior_total):
                offset = info.st_size
        if meta.get("status") != "TRANSFER_COMPLETE" or digest is None:
            digest = None
    if digest is None:
        digest, etag = _transfer(part_path, metadata_path, identity, meta, archive, offset, opener,
                                 progress=progress, dataset=dataset)

    size = part_path.stat().st_size
    if archive["sha256"] is not None and digest != archive["sha256"].lower():
        quarantine = cache_dir / f"{archive['name']}.checksum-failed-{secrets.token_hex(4)}.part"
        os.rename(part_path, quarantine)
        metadata_path.unlink(missing_ok=True)
        raise DownloadError(f"official checksum mismatch (SHA-256) for {archive['name']}; partial retained")
    receipt = {
        **identity, "bytes": size, "sha256": digest, "etag": etag,
        "verification": "official_checksum" if archive["sha256"] else "downloaded_content_sha256_only",
    }
    # Persist verification before exposing the cache entry. The partial stays
    # usable if interrupted before the link, and the final file if after it.
    if receipt_path.is_symlink() or (receipt_path.exists() and not receipt_path.is_file()):
        raise DownloadError(f"unsafe archive receipt path: {archive['name']}")
    atomic_write_json(receipt_path, receipt)
    try:
        os.link(part_path, final_path, follow_symlinks=False)
    except FileExistsError as error:
        raise DownloadError(f"archive cache promotion collision: {archive['name']}") from error
    part_path.unlink()
    metadata_path.unlink(missing_ok=True)
    return final_path, digest


def _strong_etag(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r'"[^"\r\n]*"', value) is not None


def _transfer(part_path, metadata_path, identity, previous, archive, offset, opener, progress=None, dataset=None):
    headers = {"User-Agent": "superpoint-open-pytorch/0.1.0", "Accept-Encoding": "identity"}
    if offset:
        headers.update({"Range": f"bytes={offset}-", "If-Range": previous["etag"]})
    request = urllib.request.Request(archive["url"], headers=headers)
    response = (opener or urllib.request.urlopen)(request, timeout=60)
    progress_task = None
    transfer_complete = False
    try:
        status = response.getcode()
        etag = response.headers.get("ETag")
        effective_url = response.geturl()
        length = _content_length(response)
        limit = archive["max_download_bytes"]
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise DownloadError("unexpected Content-Encoding for archive transfer")
        if status == 206 and offset:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise DownloadError("server returned an invalid Content-Range")
            start, end, total = map(int, match.groups())
            if (start != offset or not start <= end == total - 1
                    or (length is not None and length != total - start)):
                raise DownloadError("server returned an inconsistent Content-Range")
            if (etag != previous["etag"] or effective_url != previous.get("effective_url")
                    or previous.get("expected_total_bytes") not in (None, total)):
                # Signed redirect URLs can change between requests. Never append
                # bytes from a different response identity to the existing prefix.
                response.close()
                return _transfer(part_path, metadata_path, identity, previous, archive, 0, opener,
                                 progress=progress, dataset=dataset)
        elif status == 200:
            offset = 0
            total = length
        else:
            raise DownloadError(f"unexpected HTTP status {status} for {archive['name']}")
        if total is not None and not 0 < total <= limit:
            raise DownloadError("archive exceeds download size limit or is empty")

        if progress is not None:
            label = f"Downloading {dataset + ': ' if dataset else ''}{archive['name']}"
            if offset:
                progress.note(f"{label}: resuming from {offset:,} bytes")
            progress_task = progress.task(label, total, unit="bytes")
            progress_task.resume_at(offset)

        meta = {**identity, "etag": etag, "effective_url": effective_url, "expected_total_bytes": total}
        if not part_path.exists():
            # Record ownership of the path before creating the partial file.
            atomic_write_json(metadata_path, {**meta, "bytes_written": 0, "status": "PARTIAL"})
        flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(part_path, flags, 0o600)
        count = offset
        complete = False
        with os.fdopen(descriptor, "wb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise DownloadError(f"partial download path is unsafe: {archive['name']}")
            if offset and info.st_size != offset:
                raise DownloadError("partial length changed before resume")
            if not offset:
                stream.truncate(0)
            stream.seek(offset)
            try:
                while block := response.read(1024 * 1024):
                    if count + len(block) > (total if total is not None else limit):
                        raise DownloadError("archive exceeded declared or configured download size")
                    stream.write(block)
                    count += len(block)
                    if progress_task is not None:
                        progress_task.update(count)
                if count == 0 or (total is not None and count != total):
                    raise DownloadError(f"partial download retained for resume ({count}/{total} bytes): {archive['name']}")
                complete = True
            finally:
                if complete and progress is not None:
                    progress.note(f"Saving and hashing {archive['name']}")
                stream.flush()
                os.fsync(stream.fileno())
                digest = sha256_file(part_path)
                atomic_write_json(metadata_path, {
                    **meta, "bytes_written": count, "prefix_sha256": digest,
                    "status": "TRANSFER_COMPLETE" if complete else "PARTIAL",
                })
        transfer_complete = True
        return digest, etag
    finally:
        if progress_task is not None:
            progress_task.finish("completed" if transfer_complete else "failed")
        response.close()


def _receipt_matches(receipt: dict[str, Any], source: dict[str, Any], archive: dict[str, Any]) -> bool:
    if not isinstance(receipt, dict):
        return False
    return (
        receipt.get("dataset_version") == source["version"]
        and receipt.get("url") == archive["url"]
        and receipt.get("name") == archive["name"]
        and receipt.get("official_sha256") == archive["sha256"]
    )


def _content_length(response) -> int | None:
    raw = response.headers.get("Content-Length") if getattr(response, "headers", None) else None
    try:
        if raw is None:
            return None
        if not re.fullmatch(r"[0-9]+", raw):
            raise ValueError(raw)
        return int(raw)
    except (TypeError, ValueError):
        raise DownloadError("invalid Content-Length from download source")


def _safe_member_path(raw: str) -> tuple[PurePosixPath, str]:
    if not isinstance(raw, str) or not raw or "\\" in raw or "\x00" in raw:
        raise DownloadError(f"unsafe archive member name: {raw!r}")
    directory_hint = raw.endswith("/")
    name = raw[:-1] if directory_hint else raw
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in name.split("/")):
        raise DownloadError(f"unsafe archive member path: {raw!r}")
    if ":" in path.parts[0]:
        raise DownloadError(f"unsafe archive member path: {raw!r}")
    return path, "directory" if directory_hint else "file"


def _safe_extract(archive_path: Path, destination: Path, archive: dict[str, Any], seen: set[str], progress=None) -> None:
    fmt = archive["format"]
    if fmt == "zip":
        with archive_path.open("rb") as stream:
            _check_zip_directory(stream, archive)
            _extract_zip(stream, destination, archive, seen, progress=progress)
    else:
        _extract_tar(archive_path, destination, archive, seen, progress=progress)


def _check_zip_directory(stream: BinaryIO, archive: dict[str, Any]) -> None:
    # CPython 3.10 reads the whole central directory before exposing entries.
    # Use its ZIP64-aware footer reader before invoking the full parser.
    footer = zipfile._EndRecData(stream)
    if footer is None:
        raise DownloadError("missing ZIP central directory")
    _check_member_count(footer[zipfile._ECD_ENTRIES_TOTAL], archive)
    if footer[zipfile._ECD_SIZE] > 64 * 1024 * 1024:
        raise DownloadError("ZIP central directory exceeds 64 MiB")


def _extract_zip(stream: BinaryIO, destination: Path, archive: dict[str, Any], seen: set[str], progress=None) -> None:
    with zipfile.ZipFile(stream) as bundle:
        infos = bundle.infolist()
        _check_member_count(len(infos), archive)
        declared = 0
        members = []
        for info in infos:
            path, hinted = _safe_member_path(info.orig_filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            file_type = stat.S_IFMT(mode)
            if stat.S_ISLNK(mode) or file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise DownloadError(f"archive link or special file rejected: {info.filename}")
            is_dir = info.is_dir() or file_type == stat.S_IFDIR
            if hinted == "directory" and not is_dir:
                raise DownloadError(f"file name has a trailing directory marker: {info.filename}")
            if is_dir and info.file_size != 0:
                raise DownloadError(f"directory with payload rejected: {info.filename}")
            declared += 0 if is_dir else info.file_size
            members.append((path, is_dir, info))
        _check_declared_size(declared, archive)
        written_total = [0]
        for path, is_dir, info in progress_iter(members, progress, "Extracting ZIP members", len(members)):
            _record_member(seen, path)
            if is_dir:
                _make_directory(destination, path)
            else:
                with bundle.open(info, "r") as source, _open_output(destination, path) as target:
                    _copy_bounded(source, target, archive, declared, info.file_size, written_total)


def _extract_tar(archive_path: Path, destination: Path, archive: dict[str, Any], seen: set[str], progress=None) -> None:
    mode = {"tar.gz": "r|gz", "tar.xz": "r|xz", "tar": "r|"}[archive["format"]]
    metadata_bytes = 0
    metadata_depth = 0

    class BoundedTarInfo(tarfile.TarInfo):
        def _proc_member(self, bundle):
            # tarfile parses these hidden records before yielding regular members.
            nonlocal metadata_bytes, metadata_depth
            if self.type not in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE,
                                 tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK):
                if self.type == tarfile.GNUTYPE_SPARSE:
                    raise DownloadError("sparse TAR members are unsupported")
                return super()._proc_member(bundle)
            metadata_bytes += self.size
            if not 0 <= self.size <= 1024 * 1024 or metadata_bytes > 64 * 1024 * 1024:
                raise DownloadError("TAR extension metadata exceeds extraction limit")
            if metadata_depth >= 32:
                raise DownloadError("TAR extension headers are nested too deeply")
            metadata_depth += 1
            try:
                return super()._proc_member(bundle)
            finally:
                metadata_depth -= 1

    with tarfile.open(archive_path, mode, tarinfo=BoundedTarInfo) as bundle:
        declared = 0
        written_total = [0]
        members = enumerate(bundle, start=1)
        for count, member in progress_iter(members, progress, "Extracting TAR members"):
            _check_member_count(count, archive)
            path, hinted = _safe_member_path(member.name)
            _record_member(seen, path)
            if member.isdir() and member.size == 0:
                _make_directory(destination, path)
            elif member.isfile() and not member.issparse() and member.size >= 0 and hinted == "file":
                declared += member.size
                _check_declared_size(declared, archive)
                source = bundle.extractfile(member)
                if source is None:
                    raise DownloadError(f"cannot read archive member: {member.name}")
                with source, _open_output(destination, path) as target:
                    _copy_bounded(source, target, archive, declared, member.size, written_total)
            else:
                raise DownloadError(f"archive link or special file rejected, or invalid member size/type: {member.name}")


def _check_member_count(count: int, archive: dict[str, Any]) -> None:
    if count > archive["max_files"]:
        raise DownloadError(f"archive has too many members ({count}>{archive['max_files']})")


def _check_declared_size(size: int, archive: dict[str, Any]) -> None:
    if size > archive["max_uncompressed_bytes"]:
        raise DownloadError(f"archive exceeds extraction size limit ({size}>{archive['max_uncompressed_bytes']})")


def _record_member(seen: set[str], path: PurePosixPath) -> None:
    key = path.as_posix()
    if path.parts[0] in {".download_attempt.json", ".dataset_complete.json"}:
        raise DownloadError(f"archive member collides with downloader metadata: {key}")
    if key in seen:
        raise DownloadError(f"duplicate archive member: {key}")
    seen.add(key)


def _safe_destination(destination: Path, path: PurePosixPath) -> Path:
    target = destination.joinpath(*path.parts)
    try:
        target.resolve(strict=False).relative_to(destination.resolve(strict=True))
    except ValueError as error:
        raise DownloadError(f"archive member escapes staging: {path}") from error
    return target


def _make_directory(destination: Path, path: PurePosixPath) -> None:
    current = destination
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise DownloadError(f"staging contains an unexpected symlink: {current}")
        try:
            current.mkdir()
        except FileExistsError:
            if not current.is_dir():
                raise DownloadError(f"archive path collides with a file: {path}")


def _open_output(destination: Path, path: PurePosixPath) -> BinaryIO:
    target = _safe_destination(destination, path)
    if len(path.parts) > 1:
        _make_directory(destination, PurePosixPath(*path.parts[:-1]))
    if target.is_symlink() or target.exists():
        raise DownloadError(f"archive path collision: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(target, flags, 0o600)
    return os.fdopen(descriptor, "wb")


def _copy_bounded(
    source: BinaryIO,
    target: BinaryIO,
    archive: dict[str, Any],
    declared_total: int,
    member_limit: int,
    total_written: list[int],
) -> None:
    copied = 0
    while True:
        block = source.read(1024 * 1024)
        if not block:
            break
        copied += len(block)
        total_written[0] += len(block)
        if copied > member_limit or total_written[0] > declared_total or total_written[0] > archive["max_uncompressed_bytes"]:
            raise DownloadError("archive member exceeded declared or configured size limit")
        target.write(block)
    if copied != member_limit:
        raise DownloadError("archive member ended before its declared size")


def _validate_expected(root: Path, patterns: list[str]) -> None:
    for pattern in patterns:
        directory = pattern.endswith("/")
        match_pattern = pattern.removesuffix("/")
        for item in root.glob(match_pattern):
            relative = item.relative_to(root)
            if any((root / parent).is_symlink() for parent in (relative, *relative.parents)):
                continue
            matches_type = item.is_dir() if directory else item.is_file()
            if matches_type:
                break
        else:
            raise DownloadError(f"extracted dataset is missing expected layout entry: {pattern}")


def _promote_noreplace(source: Path, destination: Path) -> None:
    """Atomically rename a completed staging directory without replacing any target."""
    if destination.exists() or destination.is_symlink():
        raise DownloadError(f"dataset promotion target already exists; preserved: {destination}")
    import sys
    if os.name == "nt":
        os.rename(source, destination)  # Windows rename refuses existing destinations.
        return
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(os.fsencode(source), os.fsencode(destination), 4)  # RENAME_EXCL
    elif hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
    else:
        raise DownloadError("atomic no-replace directory promotion is unavailable on this platform")
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number in (errno.EEXIST, errno.ENOTEMPTY):
            raise DownloadError(f"dataset promotion collision; preserved target: {destination}")
        raise OSError(error_number, os.strerror(error_number), str(destination))
