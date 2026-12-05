#!/usr/bin/env python3
"""Verify an extracted SpecPilot release using only Python's standard library.

This checks integrity against an unsigned, self-hash-excluded manifest. It does
not authenticate the publisher or independently reproduce tests/GPU results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys


def _object(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _nonfinite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def _regular(path: Path) -> os.stat_result:
    """Reject symlinks in every existing path component before opening bytes."""
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError("Symlinks are not accepted in release paths")
    metadata = path.stat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("Manifest entries must be regular files")
    return metadata


def _name(value: object) -> str:
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or any(ord(character) < 32 for character in value)):
        raise ValueError("Invalid portable release path")
    path = PurePosixPath(value)
    if (path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/"))
            or path.as_posix() != value or value == "release_manifest.json"):
        raise ValueError("Release paths must be canonical relative files; manifest self-hash is excluded")
    return value


def verify_release(root: str | Path, *, strict: bool = False) -> dict:
    """Check all listed files; optionally reject files absent from the manifest.

    Missing/changed files yield ``passed=False``. Invalid manifests raise a
    ValueError, and unreadable roots/manifests may raise OSError. No project
    package is imported and no file is executed by this verifier.
    """
    if type(strict) is not bool:
        raise ValueError("strict must be boolean")
    directory = Path(os.path.abspath(Path(root).expanduser()))
    if not directory.is_dir():
        raise ValueError("Release root must be an existing directory")
    source = directory / "release_manifest.json"
    if _regular(source).st_size > 32 * 1024 * 1024:
        raise ValueError("Release manifest exceeds the 32 MiB limit")
    payload = source.read_bytes()
    manifest = json.loads(payload, object_pairs_hook=_object, parse_constant=_nonfinite)
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1 or manifest.get("project") != "SpecPilot"
            or not isinstance(manifest.get("version"), str) or not manifest["version"]
            or manifest.get("manifest_self_hash_excluded") is not True):
        raise ValueError("Unsupported or incomplete release manifest")
    rows = manifest.get("files")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100000:
        raise ValueError("Manifest must list between 1 and 100000 files")
    names = set()
    # Validate every name before reading any listed path.
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError("Malformed manifest file entry")
        name = _name(row["path"])
        if name in names:
            raise ValueError("Duplicate manifest path")
        names.add(name)
        if (type(row["bytes"]) is not int or row["bytes"] < 0
                or not isinstance(row["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
            raise ValueError("Invalid manifest byte count or SHA256")

    errors = []
    verified = 0
    verified_bytes = 0
    for row in rows:
        path = directory.joinpath(*PurePosixPath(row["path"]).parts)
        try:
            if _regular(path).st_size != row["bytes"]:
                errors.append({"path": row["path"], "reason": "size_mismatch"})
                continue
            digest = hashlib.sha256()
            count = 0
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    count += len(block)
                    digest.update(block)
            if count != row["bytes"] or digest.hexdigest() != row["sha256"]:
                errors.append({"path": row["path"], "reason": "content_mismatch"})
                continue
            verified += 1
            verified_bytes += count
        except (OSError, ValueError) as exc:
            errors.append({"path": row["path"], "reason": "unreadable_or_nonregular",
                           "error_type": type(exc).__name__})

    unexpected = []
    if strict:
        def failed_walk(error: OSError) -> None:
            raise error

        for parent, directories, files in os.walk(directory, followlinks=False, onerror=failed_walk):
            for name in list(directories):
                path = Path(parent) / name
                if path.is_symlink():
                    unexpected.append(path.relative_to(directory).as_posix())
                    directories.remove(name)
            for name in files:
                relative = (Path(parent) / name).relative_to(directory).as_posix()
                if relative not in names and relative != "release_manifest.json":
                    unexpected.append(relative)
        unexpected.sort()
    return {
        "schema_version": 1, "project": "SpecPilot", "release_version": manifest["version"],
        "root": str(directory), "passed": not errors and not unexpected,
        "manifest_sha256": hashlib.sha256(payload).hexdigest(), "manifest_self_hash_excluded": True,
        "listed_files": len(rows), "verified_files": verified, "verified_bytes": verified_bytes,
        "strict": strict, "errors": errors, "unexpected_paths": unexpected,
        "publisher_authenticated": False, "tests_reexecuted": False,
        "gpu_execution_verified": False,
        "scope": "Byte integrity against an unsigned manifest, not publisher authentication or execution evidence",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--strict", action="store_true", help="Also reject unlisted files; use on a fresh extraction")
    parser.add_argument("--output", help="Optional new JSON report path, preferably outside the release directory")
    args = parser.parse_args(argv)
    try:
        result = verify_release(args.root, strict=args.strict)
        code = 0 if result["passed"] else 1
    except (OSError, ValueError, TypeError) as exc:
        result = {"schema_version": 1, "passed": False, "error": str(exc),
                  "error_type": type(exc).__name__, "gpu_execution_verified": False}
        code = 2
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        try:
            destination = Path(args.output).expanduser()
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        except OSError as exc:
            print(f"verify_release: report was not written ({type(exc).__name__}); existing files are not replaced",
                  file=sys.stderr)
            return 2
    sys.stdout.write(payload)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
