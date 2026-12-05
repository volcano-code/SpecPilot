"""Read-only structural checks for a locally staged Hugging Face model.

These checks deliberately do not attest a repository revision or weight bytes.
A directory name, config field, and self-reported checksum cannot establish
upstream provenance. No model code is imported and no network request is made.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from typing import Any

from .rounds import strict_json_loads


_JSON_LIMIT = 8 * 1024 * 1024
_TOKENIZER_JSON_LIMIT = 64 * 1024 * 1024
_MAX_WEIGHT_FILES = 4096


def _regular_file(path: Path) -> int:
    """Allow ordinary HF cache symlinks, but require their target to be a file."""
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ValueError("expected a nonempty regular file")
    return info.st_size


def _json_object(path: Path, *, limit: int = _JSON_LIMIT) -> tuple[dict, dict]:
    size = _regular_file(path)
    if size > limit:
        raise ValueError("metadata exceeds the bounded JSON size limit")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("metadata exceeds the bounded JSON size limit")
    value = strict_json_loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    # strict_json_loads rejects NaN/Infinity literals; JSON number overflow such
    # as 1e999 must also fail, including when nested in otherwise valid config.
    json.dumps(value, allow_nan=False)
    return value, {"path": path.name, "bytes": len(raw),
                   "sha256": hashlib.sha256(raw).hexdigest()}


def _identifier(value: Any) -> bool:
    return (isinstance(value, str) and bool(value.strip())
            and len(value) <= 256 and not any(ord(c) < 32 for c in value))


def _weight_reference(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ValueError("weight shard must be a safe relative safetensors path")
    parts = value.split("/")
    path = PurePosixPath(value)
    if (path.is_absolute() or any(part in {"", ".", ".."} for part in parts)
            or ":" in parts[0] or not value.endswith(".safetensors")):
        raise ValueError("weight shard must be a safe relative safetensors path")
    return value


def check_local_model(model_path: str | Path) -> dict:
    """Inspect file layout without importing code, hashing weights, or downloading.

    Ordinary missing/invalid/unreadable assets are represented as failed checks.
    The result is structural evidence, not a claim that the model can execute or
    matches a particular upstream repository. Cache symlinks are supported.
    """
    model = Path(model_path).expanduser()
    try:
        model = model.resolve()
    except (OSError, RuntimeError):
        # Broken/looped cache links are an asset failure, not a preflight crash.
        model = model.absolute()
    checks: list[dict] = []
    metadata: list[dict] = []
    weights: list[dict] = []

    def add(name: str, passed: bool, observed: Any, expected: str) -> None:
        checks.append({"name": name, "passed": passed,
                       "observed": observed, "expected": expected})

    try:
        directory_exists = model.is_dir()
    except OSError:
        directory_exists = False
    add("model_directory", directory_exists, str(model), "existing local directory")
    for filename in ("config.json", "tokenizer_config.json"):
        try:
            config, item = _json_object(model / filename)
            if filename == "config.json":
                architectures = config.get("architectures")
                if not (_identifier(config.get("model_type"))
                        and isinstance(architectures, list) and architectures
                        and all(_identifier(value) for value in architectures)):
                    raise ValueError("config requires model_type and nonempty architectures")
            elif not config:
                raise ValueError("tokenizer_config.json must be a nonempty object")
            metadata.append(item)
            observed = ({"model_type": config["model_type"],
                         "architectures": config["architectures"]}
                        if filename == "config.json" else "valid JSON object")
            add(filename, True, observed, "bounded, strict model/tokenizer configuration")
        except (OSError, ValueError, RecursionError) as exc:
            add(filename, False, type(exc).__name__, "bounded, strict model/tokenizer configuration")

    # Prefer the explicit fast tokenizer when present. A broken selected file
    # cannot be hidden by falling back to a different tokenizer representation.
    tokenizer_file = model / "tokenizer.json"
    try:
        has_fast_tokenizer = tokenizer_file.exists() or tokenizer_file.is_symlink()
    except OSError:
        # Let the guarded file read below record the inaccessible asset.
        has_fast_tokenizer = True
    tokenizer_name = "tokenizer.json" if has_fast_tokenizer else "tokenizer.model"
    try:
        if tokenizer_name == "tokenizer.json":
            tokenizer, item = _json_object(model / tokenizer_name, limit=_TOKENIZER_JSON_LIMIT)
            if not isinstance(tokenizer.get("model"), dict) or not tokenizer["model"]:
                raise ValueError("tokenizer.json requires a tokenizer model object")
            metadata.append(item)
        else:
            # SentencePiece is a binary protobuf. Size/file type is structural
            # evidence only; this module does not claim protobuf validation.
            size = _regular_file(model / tokenizer_name)
            metadata.append({"path": tokenizer_name, "bytes": size, "sha256": None})
        add("tokenizer_asset", True, tokenizer_name, "tokenizer.json or tokenizer.model")
    except (OSError, ValueError, RecursionError) as exc:
        add("tokenizer_asset", False, type(exc).__name__, "tokenizer.json or tokenizer.model")

    index = model / "model.safetensors.index.json"
    try:
        if index.exists() or index.is_symlink():
            document, item = _json_object(index)
            mapping = document.get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("safetensors index requires a nonempty weight_map")
            if not all(isinstance(key, str) and key.strip() for key in mapping):
                raise ValueError("weight_map tensor names must be nonempty strings")
            if "metadata" in document and not isinstance(document["metadata"], dict):
                raise ValueError("safetensors index metadata must be an object")
            references = sorted({_weight_reference(value) for value in mapping.values()})
            if len(references) > _MAX_WEIGHT_FILES:
                raise ValueError("too many weight shards")
            metadata.append(item)
        else:
            references = ["model.safetensors"]
        for name in references:
            size = _regular_file(model / name)
            weights.append({"path": name, "bytes": size})
        add("safetensors_weights", True, len(weights), "all indexed shards or model.safetensors exist and are nonempty")
    except (OSError, ValueError, RecursionError) as exc:
        add("safetensors_weights", False, type(exc).__name__, "all indexed shards or model.safetensors exist and are nonempty")

    ready = all(check["passed"] for check in checks)
    return {
        "schema_version": 1, "model_path": str(model), "ready": ready,
        "asset_layout_verified": ready, "checks": checks,
        "metadata_files": metadata, "weight_files": weights,
        "weight_file_count": len(weights),
        "weight_total_bytes": sum(item["bytes"] for item in weights),
        "model_revision_verified": False, "model_bytes_verified": False,
        "model_execution_verified": False,
        "verification_scope": "local file layout and bounded JSON syntax only",
    }
