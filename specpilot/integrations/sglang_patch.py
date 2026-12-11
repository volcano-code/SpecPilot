"""Explicit, reversible source integration for the exact SGLang v0.5.22 files.

Inspection and dry runs never change the installation. Applying this patch is
an explicit operation on an offline engine installation; restart the service
afterwards. The patch adds hooks, not a claim of GPU correctness or performance.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

REFERENCE_VERSION = "0.5.22"
PATCH_ID = "specpilot-sglang-v0522-bridge-v1"
ORIGINAL_SHA256 = {
    "srt/speculative/eagle_worker_v2.py": "618bd38535abe53f779854dd4649081c58150594a0a99f6d3ef7e3a1a00bdeff",
    "srt/managers/scheduler.py": "ab23556739fc4a1a089da5d33f8cb925c14b7c68ae564294b5ed13d96b427c36",
}
UPSTREAM_BLOB_SHA = {
    "srt/speculative/eagle_worker_v2.py": "2ddca4bc97c1d09a38a85c14bd4c0924c1e6c137",
    "srt/managers/scheduler.py": "79efa0bacc63b49c08540af6bcc644576e1b12a0",
}

_IMPORT_BEFORE = "import logging\nimport time\n"
_IMPORT_AFTER = "import logging\nimport os\nimport time\n"
_INIT_BEFORE = "        # Some dummy tensors\n"
_INIT_AFTER = '''        # SPECPILOT_BRIDGE_V1: opt-in source integration; baseline needs no package.
        self._specpilot_bridge = None
        if os.environ.get("SPECPILOT_BRIDGE_CONFIG"):
            from specpilot.integrations.sglang_runtime import create_worker_bridge

            self._specpilot_bridge = create_worker_bridge(self, server_args)

        # Some dummy tensors
'''
_FORWARD_BEFORE = '''    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
'''
_FORWARD_AFTER = '''    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        # SPECPILOT_BRIDGE_V1: preserve the complete upstream forward body below.
        bridge = self._specpilot_bridge
        ticket = None
        try:
            if bridge is not None:
                ticket = bridge.begin(batch)
            result = self._specpilot_forward_batch_generation_impl(
                batch,
                on_publish=on_publish,
                grammar_barrier=grammar_barrier,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            if ticket is not None:
                bridge.finish(ticket, result)
            return result
        except BaseException as exc:
            if ticket is not None:
                try:
                    bridge.abort(ticket, exc)
                except Exception:
                    logger.exception("SpecPilot failed to record an aborted round")
            raise

    def _specpilot_forward_batch_generation_impl(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
'''
_SCHEDULER_BEFORE = '''        if batch.forward_mode.is_decode():
            self.batch_result_processor.process_batch_result_decode(batch, result)
'''
_SCHEDULER_AFTER = '''        if batch.forward_mode.is_decode():
            self.batch_result_processor.process_batch_result_decode(batch, result)
            # SPECPILOT_BRIDGE_V1: EOS/stop truncation is now reflected in reqs.
            specpilot_bridge = getattr(self.model_worker, "_specpilot_bridge", None)
            if specpilot_bridge is not None:
                specpilot_bridge.after_commit(batch, result)
'''
_SHUTDOWN_BEFORE = '''    finally:
        if scheduler is not None:
            # FPM has a background ZMQ publisher thread that needs explicit
'''
_SHUTDOWN_AFTER = '''    finally:
        if scheduler is not None:
            # SPECPILOT_BRIDGE_V1: child-process exit may skip Python atexit.
            specpilot_bridge = getattr(
                getattr(scheduler, "model_worker", None), "_specpilot_bridge", None
            )
            if specpilot_bridge is not None:
                try:
                    specpilot_bridge.close()
                except Exception:
                    logger.exception(
                        "SpecPilot observer failed to close; capture is incomplete"
                    )
            # FPM has a background ZMQ publisher thread that needs explicit
'''


class PatchError(ValueError):
    """Installation differs from the explicitly supported source contract."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _edits(relative: str) -> list[tuple[str, str]]:
    if relative == "srt/speculative/eagle_worker_v2.py":
        return [(_IMPORT_BEFORE, _IMPORT_AFTER), (_INIT_BEFORE, _INIT_AFTER),
                (_FORWARD_BEFORE, _FORWARD_AFTER)]
    if relative == "srt/managers/scheduler.py":
        return [(_SCHEDULER_BEFORE, _SCHEDULER_AFTER),
                (_SHUTDOWN_BEFORE, _SHUTDOWN_AFTER)]
    raise PatchError("Unknown patch target")


def transform_source(relative: str, data: bytes, *, reverse: bool = False) -> bytes:
    """Transform only exact expected anchors; callers must additionally check SHA."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchError("Source must be UTF-8") from exc
    edits = _edits(relative)
    if reverse:
        edits = [(after, before) for before, after in reversed(edits)]
    for before, after in edits:
        if text.count(before) != 1:
            raise PatchError(f"Expected one source anchor in {relative}")
        text = text.replace(before, after, 1)
    try:
        ast.parse(text, filename=relative)
    except SyntaxError as exc:
        raise PatchError(f"Transformed source does not parse: {relative}") from exc
    return text.encode("utf-8")


def _classify(relative: str, data: bytes) -> tuple[str, bytes | None, bytes | None]:
    if _sha(data) == ORIGINAL_SHA256[relative]:
        return "clean", data, transform_source(relative, data)
    try:
        original = transform_source(relative, data, reverse=True)
        if (_sha(original) == ORIGINAL_SHA256[relative]
                and transform_source(relative, original) == data):
            return "applied", original, data
    except PatchError:
        pass
    return "unrecognized", None, None


def _root(path: str | os.PathLike) -> Path:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise PatchError("sglang_root must be the package directory containing srt/")
    return root


def _target(root: Path, relative: str) -> Path:
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise PatchError(f"Patch target must be a regular file inside sglang_root: {relative}")
    return path


def inspect_patch(sglang_root: str | os.PathLike) -> dict:
    root = _root(sglang_root)
    rows = []
    for relative in ORIGINAL_SHA256:
        try:
            path = _target(root, relative)
            data = path.read_bytes()
            state, original, patched = _classify(relative, data)
            rows.append({"path": relative, "state": state, "sha256": _sha(data),
                         "original_sha256": ORIGINAL_SHA256[relative],
                         "patched_sha256": _sha(patched) if patched is not None else None,
                         "upstream_blob_sha": UPSTREAM_BLOB_SHA[relative]})
        except (OSError, PatchError) as exc:
            rows.append({"path": relative, "state": "unrecognized", "reason": str(exc),
                         "original_sha256": ORIGINAL_SHA256[relative], "sha256": None,
                         "patched_sha256": None, "upstream_blob_sha": UPSTREAM_BLOB_SHA[relative]})
    states = {row["state"] for row in rows}
    state = next(iter(states)) if len(states) == 1 else ("mixed" if states <= {"clean", "applied"} else "unrecognized")
    return {"schema_version": 1, "patch_id": PATCH_ID, "reference_version": REFERENCE_VERSION,
            "sglang_root": str(root), "state": state, "files": rows,
            "safe_to_apply": state in {"clean", "applied"},
            "safe_to_revert": state in {"clean", "applied", "mixed"},
            "gpu_execution_verified": False, "runtime_bridge_enabled": False}


def _atomic_write(path: Path, data: bytes, mode: int = 0o644) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".specpilot-stage-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _mutate(sglang_root: str | os.PathLike, *, reverse: bool, dry_run: bool) -> dict:
    if not isinstance(dry_run, bool):
        raise PatchError("dry_run must be a boolean")
    root = _root(sglang_root)
    before = inspect_patch(root)
    action, desired = ("revert", "clean") if reverse else ("apply", "applied")
    permitted = before["safe_to_revert"] if reverse else before["safe_to_apply"]
    if not permitted:
        raise PatchError(f"Refusing {action}: source state is {before['state']}; no installation file was changed")
    if before["state"] == desired:
        return {**before, "action": action, "dry_run": dry_run, "changed": False,
                "reason": "already_" + desired}

    replacements, originals, modes = {}, {}, {}
    for relative in ORIGINAL_SHA256:
        path = _target(root, relative)
        data = path.read_bytes()
        state, original, patched = _classify(relative, data)
        if state not in {"clean", "applied"} or original is None or patched is None:
            raise PatchError("Source changed during patch preparation; no installation file was changed")
        originals[path] = data
        modes[path] = stat.S_IMODE(path.stat().st_mode)
        replacements[path] = original if reverse else patched
    report = {**before, "action": action, "dry_run": dry_run, "changed": False,
              "planned_state": desired}
    if dry_run:
        return report

    # Save exact pre-operation files for crash recovery before changing any target.
    backup_root = root / "_specpilot_patch_backup" / PATCH_ID / action
    if not backup_root.resolve().is_relative_to(root):
        raise PatchError("Backup directory resolves outside sglang_root; no installation file was changed")
    backup_root.mkdir(parents=True, exist_ok=True)
    for path, data in originals.items():
        backup = backup_root / path.relative_to(root)
        if backup.is_symlink() or not backup.resolve().is_relative_to(root):
            raise PatchError("Backup target must remain inside sglang_root; no installation file was changed")
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            _atomic_write(backup, data, modes[path])
        elif backup.read_bytes() != data:
            # An original apply backup is still suitable when recovering a mixed
            # interrupted transaction; never overwrite a different known backup.
            old_state, _, _ = _classify(str(path.relative_to(root)), backup.read_bytes())
            if old_state not in {"clean", "applied"}:
                raise PatchError("Existing patch backup is modified; no installation file was changed")

    changed = []
    try:
        for path, replacement in replacements.items():
            if path.read_bytes() != originals[path]:
                raise PatchError("Source changed immediately before replacement")
            if replacement != originals[path]:
                _atomic_write(path, replacement, modes[path])
                changed.append(path)
    except BaseException:
        for path in reversed(changed):
            _atomic_write(path, originals[path], modes[path])
        raise

    after = inspect_patch(root)
    if after["state"] != desired:
        raise PatchError("Unexpected post-operation source state; inspect retained backups")
    manifest = {"schema_version": 1, "patch_id": PATCH_ID, "action": action,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "before_state": before["state"], "after_state": after["state"],
                "files": after["files"], "gpu_execution_verified": False}
    _atomic_write(root / "specpilot_patch_manifest.json",
                  (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode())
    return {**after, "action": action, "dry_run": False, "changed": bool(changed),
            "manifest_path": str(root / "specpilot_patch_manifest.json")}


def apply_patch(sglang_root: str | os.PathLike, *, dry_run: bool = True) -> dict:
    """Plan by default; explicit ``dry_run=False`` modifies verified source files."""
    return _mutate(sglang_root, reverse=False, dry_run=dry_run)


def revert_patch(sglang_root: str | os.PathLike, *, dry_run: bool = True) -> dict:
    """Restore byte-exact upstream files; refuses edits outside the known patch."""
    return _mutate(sglang_root, reverse=True, dry_run=dry_run)
