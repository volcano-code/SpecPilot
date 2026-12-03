#!/usr/bin/env python3
"""Collect immutable public file metadata; never download model/source contents.

GitHub inventories cover the complete Python source subtree of a checkout.
Hugging Face inventories cover all files at the pinned model revision. Metadata
observations are not verification of an installed environment or local weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import socket
import sys
import threading
import time
from urllib.parse import parse_qsl, urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot.compatibility import load_compatibility_manifest, manifest_sha256
from specpilot.io import write_json
from specpilot.phase1_integrity import inventory_sha256, validate_inventory
from specpilot.rounds import strict_json_loads

MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_ENTRIES = 100_000
MAX_PAGES = 100
_HEX40 = re.compile(r"[a-f0-9]{40}\Z")
_HEX64 = re.compile(r"[a-f0-9]{64}\Z")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class MetadataError(RuntimeError):
    """Public, sanitized error without remote response bodies or credentials."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Metadata collection deadline exceeded")
    return remaining


def _safe_url(url: str) -> tuple[str, str]:
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc not in {"api.github.com", "huggingface.co"}
            or parsed.username is not None or parsed.password is not None or parsed.fragment
            or any(ord(c) < 33 or ord(c) == 127 for c in url)):
        raise MetadataError("Metadata URL must use the approved public HTTPS APIs")
    if not (parsed.path.startswith("/repos/") if parsed.netloc == "api.github.com"
            else parsed.path.startswith("/api/models/")):
        raise MetadataError("Metadata URL is outside the public repository APIs")
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if any(key.lower() in {"token", "access_token", "auth", "authorization"} for key in query):
        raise MetadataError("Metadata URLs must not contain credentials")
    return parsed.netloc, parsed.path + ("?" + parsed.query if parsed.query else "")


def _validate_github_token(value: object) -> str:
    if (not isinstance(value, str) or not value
            or any(ord(char) < 33 or ord(char) > 126 for char in value)):
        raise MetadataError("Explicit GitHub token must be a non-empty single-line ASCII value")
    return value


def _request_json(url: str, deadline: float, *, github_token: str | None = None) -> tuple[object, dict, dict]:
    """One direct HTTPS GET; optional explicit token is restricted to GitHub."""
    host, path = _safe_url(url)
    headers = {"Accept": "application/json", "User-Agent": "SpecPilot-metadata/1",
               "Connection": "close", "Accept-Encoding": "identity"}
    if github_token is not None:
        if host != "api.github.com":
            raise MetadataError("Explicit GitHub authentication is restricted to api.github.com")
        headers["Authorization"] = "Bearer " + _validate_github_token(github_token)
    connection = http.client.HTTPSConnection(host, timeout=min(30.0, _remaining(deadline)))
    response = None
    watchdog = None
    expired = threading.Event()
    try:
        connection.connect()
        _remaining(deadline)
        transport = connection.sock

        def expire():
            expired.set()
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        watchdog = threading.Timer(_remaining(deadline), expire)
        watchdog.daemon = True
        watchdog.start()
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        _remaining(deadline)
        if response.status != 200:
            raise MetadataError(f"Metadata request returned HTTP {response.status}")
        if response.getheader("Content-Encoding", "identity").strip().lower() not in {"", "identity"}:
            raise MetadataError("Compressed metadata responses are unsupported")
        blocks = []
        count = 0
        while True:
            _remaining(deadline)
            block = response.read1(65536)
            _remaining(deadline)
            if not block:
                if response.length not in (None, 0):
                    raise MetadataError("Metadata response ended before its declared length")
                break
            count += len(block)
            if count > MAX_RESPONSE_BYTES:
                raise MetadataError("Metadata response exceeds the size limit")
            blocks.append(block)
        raw = b"".join(blocks)
        try:
            value = strict_json_loads(raw.decode("utf-8"))
            json.dumps(value, allow_nan=False)
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise MetadataError("Metadata response is not strict finite UTF-8 JSON") from exc
        return value, {"link": response.getheader("Link", "")}, {
            "url": url, "bytes": len(raw), "response_sha256": hashlib.sha256(raw).hexdigest(),
        }
    except (OSError, http.client.HTTPException) as exc:
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError("Metadata collection deadline exceeded") from exc
        raise MetadataError("Metadata HTTPS transport failed") from exc
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if response is not None:
            response.close()
        connection.close()
        if watchdog is not None:
            watchdog.join(timeout=0.1)


def _path(value: object) -> str:
    if (not isinstance(value, str) or not value or "\\" in value
            or any(ord(c) < 32 or ord(c) == 127 for c in value)
            or PurePosixPath(value).is_absolute()
            or any(part in {"", ".", ".."} for part in value.split("/"))
            or ":" in value.split("/", 1)[0]):
        raise MetadataError("Metadata contains an unsafe repository path")
    return value


def _hash(value: object, algorithm: str) -> str:
    pattern = _HEX40 if algorithm == "git_blob_sha1" else _HEX64
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise MetadataError("Metadata contains an invalid content digest")
    return value


def _size(value: object) -> int:
    if type(value) is not int or value < 0:
        raise MetadataError("Metadata contains an invalid file size")
    return value


def _tree(value: object, expected_sha: str) -> list[dict]:
    if (not isinstance(value, dict) or value.get("sha") != expected_sha
            or value.get("truncated") is not False or not isinstance(value.get("tree"), list)):
        raise MetadataError("GitHub tree is truncated, malformed, or bound to a different object")
    entries = value["tree"]
    if len(entries) > MAX_ENTRIES:
        raise MetadataError("GitHub tree exceeds the entry limit")
    paths = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise MetadataError("GitHub tree entry is malformed")
        name = _path(entry.get("path"))
        if name in paths:
            raise MetadataError("GitHub tree contains duplicate paths")
        paths.add(name)
    return entries


def _engine_inventory(profile: dict, get) -> dict:
    identity = profile["engine"]
    base = f"https://api.github.com/repos/{identity['repo']}/git"
    commit, _ = get(f"{base}/commits/{identity['revision']}")
    if (not isinstance(commit, dict) or commit.get("sha") != identity["revision"]
            or not isinstance(commit.get("tree"), dict)):
        raise MetadataError("GitHub commit identity does not match the immutable profile")
    sha = _hash(commit["tree"].get("sha"), "git_blob_sha1")
    for component in ("python", "sglang"):
        tree, _ = get(f"{base}/trees/{sha}")
        entries = _tree(tree, sha)
        selected = [entry for entry in entries if entry["path"] == component]
        if len(selected) != 1 or selected[0].get("type") != "tree" or selected[0].get("mode") != "040000":
            raise MetadataError("Pinned source does not contain the required Python package subtree")
        sha = _hash(selected[0].get("sha"), "git_blob_sha1")
    tree, _ = get(f"{base}/trees/{sha}?recursive=1")
    entries = _tree(tree, sha)
    files = []
    for entry in entries:
        name = entry["path"]
        if entry.get("type") == "commit":
            raise MetadataError("Source package contains an unresolved Git submodule")
        if not name.endswith(".py"):
            continue
        if entry.get("type") != "blob" or entry.get("mode") not in {"100644", "100755"}:
            raise MetadataError("Python source inventory requires regular Git blob files")
        files.append({"path": name, "size": _size(entry.get("size")),
                      "digest": {"algorithm": "git_blob_sha1", "value": _hash(entry.get("sha"), "git_blob_sha1")}})
    if not files:
        raise MetadataError("Pinned Python source inventory is empty")
    return {"schema_version": 1, "kind": "engine", "repo": identity["repo"],
            "revision": identity["revision"], "origin": "engine_github_git_tree",
            "scope": "python_source_files", "source_prefix": "python/sglang/", "complete": True,
            "files": sorted(files, key=lambda item: item["path"])}


def _next_page(link: str, expected_path: str) -> str | None:
    if not link:
        return None
    # Both providers use RFC 8288 '<url>; rel="next"' link values. Do not
    # silently accept an unparseable header as a complete inventory.
    parts = re.split(r",\s*(?=<)", link)
    following = []
    for part in parts:
        match = re.fullmatch(r'\s*<([^>]+)>\s*;\s*rel="([a-z ]+)"\s*', part)
        if match is None:
            raise MetadataError("Unrecognized metadata pagination header")
        if "next" not in match[2].split():
            continue
        candidate = match[1]
        host, _ = _safe_url(candidate)
        parsed = urlsplit(candidate)
        if host != "huggingface.co" or parsed.path != expected_path:
            raise MetadataError("Pagination changed repository, revision, or provider")
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        values = dict(pairs)
        if len(values) != len(pairs) or set(values) - {"recursive", "expand", "limit", "cursor"}:
            raise MetadataError("Pagination has unsupported or duplicate query parameters")
        if values.get("recursive", "").lower() != "true" or values.get("expand", "false").lower() != "false":
            raise MetadataError("Pagination changed recursive inventory semantics")
        if not values.get("cursor"):
            raise MetadataError("Pagination is missing its cursor")
        if "limit" in values and (not values["limit"].isdigit() or not 1 <= int(values["limit"]) <= 1000):
            raise MetadataError("Pagination page size is invalid")
        following.append(candidate)
    if len(following) > 1:
        raise MetadataError("Pagination contains multiple next links")
    return following[0] if following else None


def _model_inventory(profile: dict, get) -> dict:
    identity = profile["model"]
    base = f"https://huggingface.co/api/models/{identity['repo']}"
    info, _ = get(f"{base}/revision/{identity['revision']}")
    if not isinstance(info, dict) or info.get("sha") != identity["revision"] or info.get("id") != identity["repo"]:
        raise MetadataError("Hugging Face model identity does not match the immutable profile")
    path = f"/api/models/{identity['repo']}/tree/{identity['revision']}"
    url = "https://huggingface.co" + path + "?" + urlencode({"recursive": "true", "expand": "false", "limit": 1000})
    visited = set()
    seen_paths = set()
    files = []
    while url:
        if url in visited or len(visited) >= MAX_PAGES:
            raise MetadataError("Pagination repeats or exceeds the page limit")
        visited.add(url)
        entries, headers = get(url)
        if not isinstance(entries, list):
            raise MetadataError("Hugging Face file tree must be a JSON array")
        for entry in entries:
            if not isinstance(entry, dict):
                raise MetadataError("Hugging Face tree entry is malformed")
            name = _path(entry.get("path"))
            if name in seen_paths:
                raise MetadataError("Hugging Face tree contains duplicate paths")
            seen_paths.add(name)
            if len(seen_paths) > MAX_ENTRIES:
                raise MetadataError("Hugging Face tree exceeds the entry limit")
            if entry.get("type") == "directory":
                continue
            if entry.get("type") != "file":
                raise MetadataError("Hugging Face tree has an unsupported entry type")
            size = _size(entry.get("size"))
            lfs = entry.get("lfs")
            if lfs is not None:
                if not isinstance(lfs, dict) or _size(lfs.get("size")) != size:
                    raise MetadataError("Hugging Face LFS size disagrees with the file metadata")
                algorithm, digest = "sha256", _hash(lfs.get("oid"), "sha256")
            else:
                if entry.get("xetHash"):
                    raise MetadataError("Xet file has no content SHA-256 metadata")
                algorithm, digest = "git_blob_sha1", _hash(entry.get("oid"), "git_blob_sha1")
            files.append({"path": name, "size": size,
                          "digest": {"algorithm": algorithm, "value": digest}})
        url = _next_page(headers.get("link", ""), path)
    if not files:
        raise MetadataError("Pinned model inventory is empty")
    return {"schema_version": 1, "kind": "model", "repo": identity["repo"],
            "revision": identity["revision"], "origin": "model_huggingface_tree",
            "scope": "repository_files", "source_prefix": "", "complete": True,
            "files": sorted(files, key=lambda item: item["path"])}


def collect_inventory(manifest_path: str, output_dir: str, *, kind: str, timeout_s: float = 120,
                      github_token_env: str | None = None) -> dict:
    """Save a complete immutable inventory or retain a blocked collection report."""
    if kind not in {"engine", "model"}:
        raise ValueError("kind must be engine or model")
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 1800:
        raise ValueError("timeout must be finite, positive and at most 1800 seconds")
    if github_token_env is not None:
        if kind != "engine":
            raise ValueError("github_token_env is supported only for engine metadata")
        if not isinstance(github_token_env, str) or not _ENV_NAME.fullmatch(github_token_env):
            raise ValueError("github_token_env must be an environment variable name")
    output = Path(output_dir).expanduser().resolve()
    if Path(manifest_path).expanduser().resolve().is_relative_to(output):
        raise ValueError("Output must not contain the input manifest")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = {"schema_version": 1, "operation": "collect_phase1_inventory", "kind": kind,
              "status": "collecting", "passed": False, "started_at_utc": _now(),
              "finished_at_utc": None, "metadata_only": True, "model_weights_downloaded": False,
              "source_contents_downloaded": False, "local_files_verified": False,
              "source_independently_attested": False, "gpu_execution_verified": False,
              "performance_claims_allowed": False,
              "github_token_explicitly_selected": github_token_env is not None, "sources": []}
    write_json(output / "collection.json", report)
    deadline = time.monotonic() + timeout_s
    github_token = None

    def get(url):
        if github_token is None:
            value, headers, evidence = _request_json(url, deadline)
        else:
            value, headers, evidence = _request_json(url, deadline, github_token=github_token)
        report["sources"].append(evidence)
        write_json(output / "collection.json", report)
        return value, headers

    try:
        if github_token_env is not None:
            github_token = _validate_github_token(os.environ.get(github_token_env))
        profile = load_compatibility_manifest(manifest_path)
        report.update(manifest_sha256=manifest_sha256(profile), repo=profile[kind]["repo"],
                      revision=profile[kind]["revision"])
        inventory = _engine_inventory(profile, get) if kind == "engine" else _model_inventory(profile, get)
        normalized = validate_inventory(inventory, profile, kind=kind)
        _remaining(deadline)
        write_json(output / "inventory.json", normalized)
        report.update(status="collected", passed=True, inventory_sha256=inventory_sha256(normalized),
                      inventory_file="inventory.json", file_count=len(normalized["files"]),
                      total_file_bytes=sum(item["size"] for item in normalized["files"]))
    except KeyboardInterrupt:
        report.update(status="interrupted", error_type="KeyboardInterrupt")
    except Exception as exc:
        report.update(status="blocked", error_type=type(exc).__name__)
        if isinstance(exc, (MetadataError, TimeoutError)):
            report["error_message"] = str(exc)
    finally:
        report["finished_at_utc"] = _now()
        write_json(output / "collection.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--kind", choices=("engine", "model"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--github-token-env", help="Explicit token environment variable for engine GitHub metadata only")
    args = parser.parse_args()
    try:
        report = collect_inventory(args.manifest, args.output_dir, kind=args.kind, timeout_s=args.timeout,
                                   github_token_env=args.github_token_env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 130 if report["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
