"""Strict, versioned YAML loading for configuration files."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .paths import PathSafetyError, DatasetPaths, validate_relative_path


class ConfigError(ValueError):
    """Invalid YAML or unsupported configuration schema."""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as error:
            raise ConfigError("YAML mapping keys must be hashable") from error
        if duplicate:
            raise ConfigError(f"duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


@dataclass(frozen=True)
class LoadedConfig:
    values: dict[str, Any]
    sha256: str
    source: str

    def resolved_yaml(self) -> str:
        return yaml.safe_dump(self.values, sort_keys=True, allow_unicode=True)


def data_sources_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_data_sources(path: str | Path | None = None) -> LoadedConfig:
    """Load and validate the repository's versioned dataset source manifest."""
    if path is None:
        path = Path(__file__).parent / "recipes" / "data_sources.yaml"
    source = Path(path)
    try:
        loaded = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    except (OSError, yaml.YAMLError, ConfigError) as error:
        raise ConfigError(f"cannot read YAML configuration {source}: {error}") from error
    validate_data_sources(loaded)
    return LoadedConfig(loaded, data_sources_sha256(loaded), source.name)


def validate_data_sources(value: Any) -> None:
    """Validate a decoded source manifest before any path or network operation."""
    _validate_data_sources(value)


def _mapping(value: Any, *, label: str, required: set[str]) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ConfigError(f"{label} must be a string-keyed mapping")
    unknown = set(value) - required
    missing = required - set(value)
    if unknown:
        raise ConfigError(f"unknown {label} field(s): {', '.join(sorted(unknown))}")
    if missing:
        raise ConfigError(f"missing {label} field(s): {', '.join(sorted(missing))}")
    return value


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value


def _validate_data_sources(value: Any) -> None:
    top = _mapping(value, label="root", required={"schema_version", "datasets"})
    if type(top["schema_version"]) is not int or top["schema_version"] != 1:
        raise ConfigError("unsupported data source schema_version")
    datasets = top["datasets"]
    expected_names = {"coco", "hpatches", "megadepth", "scannet"}
    if not isinstance(datasets, dict) or set(datasets) != expected_names:
        raise ConfigError("datasets must define exactly coco, hpatches, megadepth, and scannet")
    dataset_keys = {"version", "official_source", "auto_download", "requires_terms_acceptance",
                    "terms", "archives", "expected_paths", "guidance"}
    archive_keys = {"name", "url", "format", "sha256", "max_download_bytes", "max_uncompressed_bytes", "max_files"}
    for name, raw in datasets.items():
        item = _mapping(raw, label=f"datasets.{name}", required=dataset_keys)
        for field in ("version", "official_source", "terms", "guidance"):
            _nonempty_string(item[field], f"datasets.{name}.{field}")
        for field in ("auto_download", "requires_terms_acceptance"):
            if type(item[field]) is not bool:
                raise ConfigError(f"datasets.{name}.{field} must be boolean")
        if item["auto_download"] and not item["archives"]:
            raise ConfigError(f"datasets.{name} enables download without archives")
        if not isinstance(item["archives"], list):
            raise ConfigError(f"datasets.{name}.archives must be a list")
        seen_names: set[str] = set()
        for index, archive in enumerate(item["archives"]):
            where = f"datasets.{name}.archives[{index}]"
            archive = _mapping(archive, label=where, required=archive_keys)
            filename = _nonempty_string(archive["name"], f"{where}.name")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", filename):
                raise ConfigError(f"{where}.name must be a plain filename")
            if filename in seen_names:
                raise ConfigError(f"duplicate archive name in datasets.{name}: {filename}")
            seen_names.add(filename)
            url = _nonempty_string(archive["url"], f"{where}.url")
            if not re.match(r"^https?://[^\s]+$", url):
                raise ConfigError(f"{where}.url must use HTTP or HTTPS")
            if not isinstance(archive["format"], str) or archive["format"] not in {"zip", "tar.gz", "tar.xz", "tar"}:
                raise ConfigError(f"unsupported {where}.format")
            if not filename.endswith("." + archive["format"]):
                raise ConfigError(f"{where}.name must end with the configured archive format")
            checksum = archive["sha256"]
            if checksum is not None and (not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum)):
                raise ConfigError(f"{where}.sha256 must be null or 64 hexadecimal characters")
            for field in ("max_download_bytes", "max_uncompressed_bytes", "max_files"):
                number = archive[field]
                if type(number) is not int or number <= 0:
                    raise ConfigError(f"{where}.{field} must be a positive integer")
        expected = item["expected_paths"]
        if not isinstance(expected, list) or not expected or any(not isinstance(p, str) or not p for p in expected):
            raise ConfigError(f"datasets.{name}.expected_paths must be a non-empty list of non-empty strings")
        for pattern in expected:
            try:
                validate_relative_path(pattern.removesuffix("/"))
            except PathSafetyError as error:
                raise ConfigError(f"unsafe expected layout pattern for {name}: {pattern!r}") from error
        if not item["auto_download"] and not item["guidance"].strip():
            raise ConfigError(f"manual dataset {name} must include acquisition guidance")
