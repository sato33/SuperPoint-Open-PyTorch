import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from threading import Thread
import zipfile
import tarfile

import pytest

from superpoint_open.config import LoadedConfig, load_data_sources, validate_data_sources
from superpoint_open.download import download_datasets
from superpoint_open.download import _normalize_dataset_layout, _safe_extract, DownloadError
from superpoint_open.paths import DatasetPaths


def archive_bytes(name):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(name, b"fixture")
    return stream.getvalue()


@pytest.fixture
def server():
    state = {"body": archive_bytes("train2014/example.jpg"), "ranges": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/fixture.zip" and state.get("redirect"):
                self.send_response(302)
                self.send_header("Location", state["redirect"])
                self.end_headers()
                return
            body = state["body"]
            header = self.headers.get("Range")
            state["ranges"].append(header)
            offset = int(header[6:-1]) if header else 0
            self.send_response(206 if header else 200)
            self.send_header("ETag", '"fixture-v1"')
            self.send_header("Content-Length", str(len(body) - offset))
            if header:
                self.send_header("Content-Range", f"bytes {offset}-{len(body)-1}/{len(body)}")
            self.end_headers()
            self.wfile.write(body[offset:])

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{http.server_port}/fixture.zip"
    finally:
        http.shutdown()
        thread.join()
        http.server_close()


def configured(url, body):
    values = load_data_sources().values
    coco = values["datasets"]["coco"]
    coco["archives"] = [dict(name="fixture.zip", url=url, format="zip",
                             sha256=hashlib.sha256(body).hexdigest(), max_download_bytes=100000,
                             max_uncompressed_bytes=100000, max_files=10)]
    coco["expected_paths"] = ["train2014/example.jpg"]
    validate_data_sources(values)
    return LoadedConfig(values, "unused", "fixture")


def test_resume_and_preserve_existing(tmp_path, server):
    state, url = server
    config = configured(url, state["body"])
    paths = DatasetPaths(tmp_path / "custom-data")
    cache = paths.ensure_internal_dir("data/.downloads/coco")
    prefix = state["body"][:20]
    (cache / "fixture.zip.part").write_bytes(prefix)
    meta = dict(dataset_version=config.values["datasets"]["coco"]["version"], url=url,
                name="fixture.zip", official_sha256=hashlib.sha256(state["body"]).hexdigest(),
                etag='"fixture-v1"', effective_url=url, expected_total_bytes=len(state["body"]),
                bytes_written=len(prefix), prefix_sha256=hashlib.sha256(prefix).hexdigest(), status="PARTIAL")
    (cache / "fixture.zip.part.json").write_text(json.dumps(meta))
    assert download_datasets(paths, selected="coco", config=config)[0].status == "TERMS_NOT_ACCEPTED"
    result = download_datasets(paths, selected="coco", accept_terms=True, config=config)[0]
    assert result.status == "DOWNLOADED", result
    assert state["ranges"] == ["bytes=20-"]
    image = paths.dataset("coco") / "train2014/example.jpg"
    assert image.read_bytes() == b"fixture"
    image.write_bytes(b"local")
    assert download_datasets(paths, selected="coco", accept_terms=True, config=config)[0].status == "SKIPPED_COMPLETE"
    assert image.read_bytes() == b"local"


@pytest.mark.parametrize("member", ["../escape", "/absolute", "train2014/../../escape", "bad\\name"])
def test_reject_unsafe_archives(tmp_path, server, member):
    state, url = server
    state["body"] = archive_bytes(member)
    paths = DatasetPaths(tmp_path / "data")
    result = download_datasets(paths, selected="coco", accept_terms=True,
                               config=configured(url, state["body"]))[0]
    assert result.status == "FAILED", result
    assert not paths.dataset("coco").exists()
    assert not (tmp_path / "escape").exists()


def test_changed_redirect_restarts_transfer(tmp_path, server):
    state, url = server
    state["redirect"] = "/new-location.zip"
    config = configured(url, state["body"])
    paths = DatasetPaths(tmp_path / "data")
    cache = paths.ensure_internal_dir("data/.downloads/coco")
    partial = state["body"][:20]
    (cache / "fixture.zip.part").write_bytes(partial)
    (cache / "fixture.zip.part.json").write_text(json.dumps({
        "dataset_version": config.values["datasets"]["coco"]["version"],
        "url": url, "name": "fixture.zip",
        "official_sha256": hashlib.sha256(state["body"]).hexdigest(),
        "etag": '"fixture-v1"', "effective_url": url.replace("fixture.zip", "old-location.zip"),
        "expected_total_bytes": len(state["body"]), "bytes_written": len(partial),
        "prefix_sha256": hashlib.sha256(partial).hexdigest(), "status": "PARTIAL",
    }))
    result = download_datasets(paths, selected="coco", accept_terms=True, config=config)[0]
    assert result.status == "DOWNLOADED", result
    assert state["ranges"] == ["bytes=20-", None]
    assert (paths.dataset("coco") / "train2014/example.jpg").read_bytes() == b"fixture"


def test_existing_directory_is_never_merged(tmp_path, server):
    state, url = server
    paths = DatasetPaths(tmp_path / "data")
    existing = paths.dataset("coco")
    existing.mkdir(parents=True)
    (existing / "keep").write_text("original")
    result = download_datasets(paths, selected="coco", accept_terms=True,
                               config=configured(url, state["body"]))[0]
    assert result.status == "SKIPPED_EXISTING"
    assert (existing / "keep").read_text() == "original"
    assert state["ranges"] == []


def test_dataset_archive_wrapper_layouts_normalize(tmp_path):
    for dataset, wrapper, content in (
        ("hpatches", "hpatches-sequences-release", "i_example/1.ppm"),
        ("megadepth", "megadepth1500", "images/example.jpg"),
    ):
        stage = tmp_path / dataset
        (stage / wrapper / Path(content).parent).mkdir(parents=True)
        (stage / wrapper / content).write_bytes(b"fixture")
        _normalize_dataset_layout(stage, dataset)
        assert (stage / content).read_bytes() == b"fixture"
        assert not (stage / wrapper).exists()


@pytest.mark.parametrize("dataset,wrapper,content", [
    ("hpatches", "hpatches-sequences-release", "i_example/1.ppm"),
    ("megadepth", "megadepth1500", "images/example.jpg"),
])
def test_evaluation_archive_download_normalizes_and_skips(tmp_path, server, monkeypatch, dataset, wrapper, content):
    state, url = server
    state["body"] = archive_bytes(f"{wrapper}/{content}")
    values = load_data_sources().values
    source = values["datasets"][dataset]
    source["archives"] = [dict(name="fixture.zip", url=url, format="zip", sha256=None,
        max_download_bytes=100000, max_uncompressed_bytes=100000, max_files=10)]
    source["expected_paths"] = [content]
    config = LoadedConfig(values, "unused", "fixture")
    paths = DatasetPaths(tmp_path / "data")
    failed = download_datasets(paths, selected=dataset, config=config)[0]
    assert failed.status == "FAILED"
    assert not paths.dataset(dataset).exists()
    attempt = next(paths.staging.iterdir())
    assert not (attempt / ".dataset_complete.json").exists()

    def fixture_inventory(paths, name):
        assert name == dataset
        assert (paths.external_dataset_root(name) / content).read_bytes() == b"fixture"

    # The tiny archive cannot satisfy the public protocol's full inventory.
    monkeypatch.setattr("superpoint_open.data_setup.verify_evaluation_dataset", fixture_inventory)
    first = download_datasets(paths, selected=dataset, config=config)[0]
    assert first.status == "DOWNLOADED", first
    assert (paths.dataset(dataset) / content).read_bytes() == b"fixture"
    assert (paths.dataset(dataset) / ".dataset_complete.json").is_file()
    assert download_datasets(paths, selected=dataset, config=config)[0].status == "SKIPPED_COMPLETE"
    assert state["ranges"] == [None]


@pytest.mark.parametrize("entry_type", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE])
def test_tar_links_and_special_files_are_rejected(tmp_path, entry_type):
    archive_path = tmp_path / "bad.tar"
    with tarfile.open(archive_path, "w") as bundle:
        link = tarfile.TarInfo("escape")
        link.type = entry_type
        link.linkname = "../../outside"
        bundle.addfile(link)
    destination = tmp_path / "stage"
    destination.mkdir()
    with pytest.raises(DownloadError, match="special file"):
        _safe_extract(archive_path, destination,
            {"format": "tar", "max_files": 10, "max_uncompressed_bytes": 100}, set())
    assert not (tmp_path.parent / "outside").exists()


def test_scannet_scene_export_validation(tmp_path):
    import cv2
    import numpy as np
    from superpoint_open.scannet_export import validate_scene

    scene = tmp_path / "scene0000_00"
    for kind in ("color", "depth", "pose", "intrinsic"):
        (scene / kind).mkdir(parents=True)
    color = np.zeros((968, 1296, 3), dtype=np.uint8)
    depth = np.full((480, 640), 1200, dtype=np.uint16)
    assert cv2.imwrite(str(scene / "color" / "0.jpg"), color)
    assert cv2.imwrite(str(scene / "depth" / "0.png"), depth)
    np.savetxt(scene / "pose" / "0.txt", np.eye(4))
    assert cv2.imwrite(str(scene / "color" / "1.jpg"), color)
    assert cv2.imwrite(str(scene / "depth" / "1.png"), depth)
    np.savetxt(scene / "pose" / "1.txt", np.full((4, 4), -np.inf))
    for name in ("intrinsic_color.txt", "intrinsic_depth.txt"):
        K = np.eye(4)
        K[0, 0] = K[1, 1] = 500
        np.savetxt(scene / "intrinsic" / name, K)
    for name in ("extrinsic_color.txt", "extrinsic_depth.txt"):
        np.savetxt(scene / "intrinsic" / name, np.eye(4))
    assert validate_scene(scene) == {"frames": 2, "valid_poses": 1, "invalid_poses": 1}
    np.savetxt(scene / "pose" / "0.txt", np.full((4, 4), np.nan))
    with pytest.raises(ValueError, match="invalid ScanNet camera pose"):
        validate_scene(scene)

def test_tar_pax_metadata_limit(tmp_path):
    destination = tmp_path / "staging"
    destination.mkdir()
    path = tmp_path / "metadata.tar"
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as bundle:
        metadata = {"comment": "a" * (1024 * 1024)}
        info = tarfile.TarInfo("entry")
        info.pax_headers = metadata
        bundle.addfile(info)
    with pytest.raises(DownloadError, match="TAR extension metadata"):
        _safe_extract(path, destination,
                      {"format": "tar", "max_files": 10, "max_uncompressed_bytes": 100}, set())
    assert list(destination.iterdir()) == []

@pytest.mark.parametrize("field,limit,diagnostic", [
    ("max_files", 1, "too many members"),
    ("max_uncompressed_bytes", 9, "extraction size limit"),
])
def test_zip_limits_before_extraction(tmp_path, field, limit, diagnostic):
    destination = tmp_path / "staging"
    destination.mkdir()
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("first.txt", "12345")
        bundle.writestr("second.txt", "67890")
    config = {"format": "zip", "max_files": 10, "max_uncompressed_bytes": 100}
    config[field] = limit
    with pytest.raises(DownloadError, match=diagnostic):
        _safe_extract(archive, destination, config, set())
    assert list(destination.iterdir()) == []
