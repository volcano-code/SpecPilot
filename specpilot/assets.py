"""Content-pinned tokenizer assets, without model weights or implicit credentials.

Only the official Hugging Face origin and the explicitly observed official CDN
origin below are accepted. Redirect credentials never cross an origin boundary.
The final directory appears only after every required file has been verified.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from .dataset import _load_config

MAX_ASSET_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 128 * 1024 * 1024
MAX_ASSET_FILES = 16
# us.aws.cdn.hf.co was observed in the official Qwen3-8B pinned tokenizer
# response. Do not replace this allowlist with an arbitrary suffix wildcard.
ASSET_HOSTS = frozenset({"huggingface.co", "us.aws.cdn.hf.co"})
_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json\Z")


class _AssetFailure(Exception):
    """A safe, fixed-category failure; never carry a remote URL or body."""

    def __init__(self, code: str, *, file: str | None = None, http_status: int | None = None):
        super().__init__(code)
        self.code, self.file, self.http_status = code, file, http_status

    def as_dict(self) -> dict:
        result = {"code": self.code}
        if self.file is not None:
            result["file"] = self.file
        if self.http_status is not None:
            result["http_status"] = self.http_status
        return result


def _absolute(path: str | Path) -> Path:
    # abspath normalizes '..' without following symlinks, unlike resolve().
    return Path(os.path.abspath(os.fspath(path)))


def _check_path(path: Path) -> None:
    for parent in (*reversed(path.parents), path):
        if parent.is_symlink():
            raise _AssetFailure("symlink_path_rejected")


def _spec(config_path: str | Path, asset_dir: str | Path | None) -> tuple[dict, Path, str]:
    config, base = _load_config(config_path, allow_fixture=False)
    tok = config["tokenizer"]
    if tok["backend"] != "transformers":
        raise ValueError("Asset preparation requires a real transformers tokenizer")
    if not _REPO_ID.fullmatch(tok["model_id"]) or ".." in tok["model_id"] or "--" in tok["model_id"]:
        raise ValueError("Tokenizer model_id must be an official owner/repository identifier")
    if len(tok["files"]) > MAX_ASSET_FILES:
        raise ValueError("Too many tokenizer asset files")
    for name in tok["files"]:
        if not _FILE_NAME.fullmatch(name) or ".." in name:
            raise ValueError("Tokenizer asset filenames must be plain JSON filenames")
    directory = _absolute(asset_dir if asset_dir is not None else base / tok["path"])
    identity = {key: tok[key] for key in ("model_id", "revision", "files", "transformers_version", "tokenizers_version")}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return tok, directory, fingerprint


def _report(tok: dict, directory: Path, fingerprint: str, operation: str) -> dict:
    return {
        "schema_version": 1, "operation": operation, "status": "blocked", "ready": False,
        "scope": "pinned_tokenizer_files_only", "model_id": tok["model_id"],
        "revision": tok["revision"], "tokenizer_spec_sha256": fingerprint,
        "asset_directory": str(directory), "files": [], "blockers": [],
        "model_weights_downloaded": False, "model_execution_verified": False,
        "tokenizer_implementation_executed": False, "network_used": False,
        "reused_existing": False,
    }


def _verified_file(path: Path, pins: dict) -> dict:
    _check_path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        raise _AssetFailure("missing_asset", file=path.name) from None
    except OSError:
        raise _AssetFailure("unreadable_asset", file=path.name) from None
    with os.fdopen(descriptor, "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise _AssetFailure("non_regular_asset", file=path.name)
        if not 0 < before.st_size <= MAX_ASSET_BYTES:
            raise _AssetFailure("asset_size_limit", file=path.name)
        sha = hashlib.sha256()
        git = hashlib.sha1(f"blob {before.st_size}\0".encode())
        size = 0
        while chunk := handle.read(65536):
            size += len(chunk)
            if size > MAX_ASSET_BYTES:
                raise _AssetFailure("asset_size_limit", file=path.name)
            sha.update(chunk)
            git.update(chunk)
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns) or size != before.st_size:
        raise _AssetFailure("asset_changed_during_read", file=path.name)
    observed = {"sha256": sha.hexdigest(), "git_blob_sha1": git.hexdigest()}
    if any(observed[key] != expected for key, expected in pins.items()):
        raise _AssetFailure("asset_integrity_mismatch", file=path.name)
    return {"name": path.name, "status": "verified", "bytes": size, **observed}


def _inspect(tok: dict, directory: Path, fingerprint: str, operation: str = "check") -> dict:
    result = _report(tok, directory, fingerprint, operation)
    try:
        _check_path(directory)
        if not directory.is_dir():
            raise _AssetFailure("asset_directory_unavailable")
        total = 0
        for name, pins in sorted(tok["files"].items()):
            try:
                entry = _verified_file(directory / name, pins)
                total += entry["bytes"]
                result["files"].append(entry)
            except _AssetFailure as error:
                result["files"].append({"name": name, "status": "blocked", **error.as_dict()})
                result["blockers"].append(error.as_dict())
        if total > MAX_TOTAL_BYTES:
            result["blockers"].append({"code": "total_asset_size_limit"})
        if not result["blockers"]:
            result.update(status="ready", ready=True)
    except _AssetFailure as error:
        result["blockers"].append(error.as_dict())
    except OSError:
        result["blockers"].append({"code": "filesystem_access_failed"})
    return result


def check_tokenizer_assets(config_path: str | Path, *, asset_dir: str | Path | None = None) -> dict:
    """Read-only asset-byte verification; this does not load a tokenizer/model."""
    tok, directory, fingerprint = _spec(config_path, asset_dir)
    return _inspect(tok, directory, fingerprint)


def _origin(url: str) -> tuple[str, str, int]:
    try:
        parsed = urllib.parse.urlsplit(url)
        port = 443 if parsed.port is None else parsed.port
    except ValueError:
        raise _AssetFailure("download_origin_rejected") from None
    if (parsed.scheme != "https" or parsed.hostname not in ASSET_HOSTS or port != 443
            or parsed.username is not None or parsed.password is not None or parsed.fragment):
        raise _AssetFailure("download_origin_rejected")
    return parsed.scheme, parsed.hostname, port


class _PinnedRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_repeats = 2
    max_redirections = 5

    def __init__(self, *, deadline: float | None = None):
        super().__init__()
        self.deadline = deadline

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise _AssetFailure("asset_transfer_timeout")
            if isinstance(getattr(req, "timeout", None), (int, float)):
                req.timeout = min(req.timeout, remaining)
        newurl = urllib.parse.urljoin(req.full_url, newurl)
        previous, following = _origin(req.full_url), _origin(newurl)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and previous != following:
            for name in list(redirected.headers):
                if name.lower() in {"authorization", "cookie", "proxy-authorization"}:
                    redirected.remove_header(name)
            for name in list(redirected.unredirected_hdrs):
                if name.lower() in {"authorization", "cookie", "proxy-authorization"}:
                    redirected.remove_header(name)
        return redirected


def _download_file(tok: dict, name: str, output: Path, *, token: str | None, timeout_s: float) -> None:
    url = f"https://huggingface.co/{tok['model_id']}/resolve/{tok['revision']}/{name}"
    _origin(url)
    headers = {"User-Agent": "SpecPilot-tokenizer-assets", "Accept-Encoding": "identity"}
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, headers=headers)
    deadline = time.monotonic() + timeout_s
    opener = urllib.request.build_opener(_PinnedRedirectHandler(deadline=deadline))
    try:
        with opener.open(request, timeout=timeout_s) as response:
            _origin(response.geturl())
            if response.getcode() != 200:
                raise _AssetFailure("unexpected_http_status", file=name, http_status=response.getcode())
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if encoding not in {"", "identity"}:
                raise _AssetFailure("unexpected_content_encoding", file=name)
            declared = response.headers.get("Content-Length")
            if declared is not None:
                if len(declared) > 12 or not re.fullmatch(r"[0-9]+", declared) or not 0 < int(declared) <= MAX_ASSET_BYTES:
                    raise _AssetFailure("asset_size_limit", file=name)
            size = 0
            # read1 returns after one underlying read, allowing a deadline
            # check between trickled chunks rather than waiting to fill 64 KiB.
            read = getattr(response, "read1", response.read)
            with output.open("xb") as handle:
                while True:
                    if time.monotonic() >= deadline:
                        raise _AssetFailure("asset_transfer_timeout", file=name)
                    chunk = read(65536)
                    if time.monotonic() >= deadline:
                        raise _AssetFailure("asset_transfer_timeout", file=name)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_ASSET_BYTES:
                        raise _AssetFailure("asset_size_limit", file=name)
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if declared is not None and size != int(declared):
                raise _AssetFailure("incomplete_asset_download", file=name)
    except urllib.error.HTTPError as error:
        status = error.code
        error.close()
        raise _AssetFailure("model_access_required" if status in {401, 403} else "http_download_failed",
                            file=name, http_status=status) from None
    except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException):
        raise _AssetFailure("network_or_file_transfer_failed", file=name) from None


def _copy_file(source: Path, destination: Path) -> None:
    _check_path(source)
    try:
        descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as source_handle, destination.open("xb") as output:
            if not stat.S_ISREG(os.fstat(source_handle.fileno()).st_mode):
                raise _AssetFailure("non_regular_asset", file=source.name)
            size = 0
            while chunk := source_handle.read(65536):
                size += len(chunk)
                if size > MAX_ASSET_BYTES:
                    raise _AssetFailure("asset_size_limit", file=source.name)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
    except OSError:
        raise _AssetFailure("local_asset_copy_failed", file=source.name) from None


def _publish(source: Path, target: Path) -> None:
    """Atomic Linux no-replace rename; never fall back to an overwriting rename."""
    if not sys.platform.startswith("linux"):
        raise _AssetFailure("atomic_publish_requires_linux")
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, "renameat2", None)
    if rename is None:
        raise _AssetFailure("atomic_publish_unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    # AT_FDCWD=-100, RENAME_NOREPLACE=1; an appearing empty directory must not
    # silently be replaced either.
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        code = ctypes.get_errno()
        raise _AssetFailure("destination_already_exists" if code == errno.EEXIST else "atomic_publish_failed")


def _stage(config_path: str | Path, output_dir: str | Path | None, *, source_dir: str | Path | None,
           token_env: str | None, timeout_s: float, operation: str) -> dict:
    tok, directory, fingerprint = _spec(config_path, output_dir)
    result = _report(tok, directory, fingerprint, operation)
    if token_env is not None and (not isinstance(token_env, str) or not _ENV_NAME.fullmatch(token_env)):
        raise ValueError("token_env must name one environment variable")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 300:
        raise ValueError("timeout_s must be finite and in (0, 300]")
    try:
        _check_path(directory)
        if directory.exists():
            previous = _inspect(tok, directory, fingerprint, operation)
            if previous["ready"]:
                previous["reused_existing"] = True
                return previous
            result["blockers"] = [{"code": "destination_conflict"}, *previous["blockers"]]
            return result
        token = None
        if token_env is not None:
            token = os.environ.get(token_env)
            if not token:
                raise _AssetFailure("requested_credential_unavailable")
            if len(token) > 2048 or not re.fullmatch(r"[A-Za-z0-9_.-]+", token):
                raise _AssetFailure("requested_credential_invalid")
        source = _absolute(source_dir) if source_dir is not None else None
        if source is not None:
            inspected = _inspect(tok, source, fingerprint)
            if not inspected["ready"]:
                result["blockers"] = [{"code": "source_assets_unverified"}, *inspected["blockers"]]
                return result
        directory.parent.mkdir(parents=True, exist_ok=True)
        _check_path(directory.parent)
        with tempfile.TemporaryDirectory(prefix=f".{directory.name}.staging-", dir=directory.parent) as staging:
            temporary = Path(staging)
            total = 0
            for name, pins in sorted(tok["files"].items()):
                if source is not None:
                    _copy_file(source / name, temporary / name)
                else:
                    result["network_used"] = True
                    _download_file(tok, name, temporary / name, token=token, timeout_s=float(timeout_s))
                entry = _verified_file(temporary / name, pins)
                total += entry["bytes"]
                if total > MAX_TOTAL_BYTES:
                    raise _AssetFailure("total_asset_size_limit")
                result["files"].append(entry)
            _check_path(directory)
            _publish(temporary, directory)
        result.update(status="ready", ready=True)
    except _AssetFailure as error:
        result["blockers"].append(error.as_dict())
    except OSError:
        result["blockers"].append({"code": "filesystem_access_failed"})
    return result


def import_tokenizer_assets(config_path: str | Path, source_dir: str | Path,
                            output_dir: str | Path | None = None) -> dict:
    """Import only pinned files from user-provided local assets, without network."""
    return _stage(config_path, output_dir, source_dir=source_dir, token_env=None, timeout_s=60, operation="import")


def download_tokenizer_assets(config_path: str | Path, output_dir: str | Path | None = None,
                              *, token_env: str | None = None, timeout_s: float = 60) -> dict:
    """Fetch pinned official tokenizer files; never accept a model license."""
    return _stage(config_path, output_dir, source_dir=None, token_env=token_env, timeout_s=timeout_s, operation="fetch")
