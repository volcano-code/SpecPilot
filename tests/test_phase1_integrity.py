"""Inventory matching is byte evidence, never self-certified runtime provenance."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.phase1_integrity import inventory_sha256, load_inventory, validate_inventory, verify_inventory

ROOT = Path(__file__).resolve().parents[1]
PROFILE = json.loads((ROOT / "configs/phase1_compatibility_manifest.json").read_text())


def file_entry(path, content, algorithm="git_blob_sha1"):
    digest = (hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
              if algorithm == "git_blob_sha1" else hashlib.sha256(content).hexdigest())
    return {"path": path, "size": len(content), "digest": {"algorithm": algorithm, "value": digest}}


def inventory(kind="engine", files=None):
    return {"schema_version": 1, "kind": kind, "repo": PROFILE[kind]["repo"],
            "revision": PROFILE[kind]["revision"],
            "origin": "engine_github_git_tree" if kind == "engine" else "model_huggingface_tree",
            "scope": "python_source_files" if kind == "engine" else "repository_files",
            "source_prefix": "python/sglang/" if kind == "engine" else "", "complete": True,
            "files": files or [file_entry("__init__.py", b"")]}


class Phase1IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.files = self.base / "files"
        self.files.mkdir()
        self.inventory_path = self.base / "inventory.json"

    def verify(self, value, **kwargs):
        self.inventory_path.write_text(json.dumps(value))
        return verify_inventory(self.inventory_path, self.files, PROFILE, value["kind"], **kwargs)

    def write(self, path, data):
        target = self.files / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    def test_empty_and_nonempty_python_files_match_git_blob_identity(self):
        self.write("__init__.py", b"")
        self.write("srt/model.py", b"x = 1\n")
        value = inventory(files=[file_entry("srt/model.py", b"x = 1\n"), file_entry("__init__.py", b"")])
        result = self.verify(value)
        self.assertTrue(result["ready"])
        self.assertTrue(result["source_scope_verified"])
        self.assertFalse(result["model_snapshot_files_verified"])
        self.assertEqual(result["verified_file_count"], 2)
        self.assertEqual(result["verified_bytes"], 6)
        for key in ("source_independently_attested", "model_execution_verified", "gpu_execution_verified",
                    "performance_claims_allowed", "network_used"):
            self.assertFalse(result[key])

    def test_model_snapshot_supports_lfs_sha256_and_small_git_files(self):
        self.write("config.json", b"{}")
        self.write("model.safetensors", b"test weight bytes")
        value = inventory("model", [file_entry("config.json", b"{}"),
                                    file_entry("model.safetensors", b"test weight bytes", "sha256")])
        result = self.verify(value)
        self.assertTrue(result["model_snapshot_files_verified"])
        self.assertFalse(result["source_scope_verified"])
        self.assertTrue(result["origin_is_declared_metadata"])

    def test_sha1_of_file_without_git_header_does_not_match(self):
        self.write("module.py", b"code")
        value = inventory(files=[file_entry("module.py", b"code")])
        value["files"][0]["digest"]["value"] = hashlib.sha1(b"code").hexdigest()
        result = self.verify(value)
        self.assertFalse(result["ready"])
        self.assertEqual(result["blockers"][0]["code"], "digest_mismatch")

    def test_missing_wrong_size_and_same_size_corruption_are_separate_failures(self):
        self.write("short.py", b"a")
        self.write("wrong.py", b"xx")
        result = self.verify(inventory(files=[file_entry("missing.py", b""),
                                              file_entry("short.py", b"aa"), file_entry("wrong.py", b"aa")]))
        self.assertFalse(result["ready"])
        self.assertEqual({item["code"] for item in result["blockers"]},
                         {"missing_file", "size_mismatch", "digest_mismatch"})

    def test_hf_cache_file_symlinks_are_verified_against_blob_targets(self):
        target = self.base / "blob"
        target.write_bytes(b"model")
        (self.files / "model.safetensors").symlink_to(target)
        result = self.verify(inventory("model", [file_entry("model.safetensors", b"model", "sha256")]))
        self.assertTrue(result["ready"])
        self.assertTrue(result["files"][0]["is_symlink"])
        self.assertEqual(result["files"][0]["resolved_path"], str(target))

    def test_extra_python_source_cannot_hide_in_installed_package(self):
        self.write("__init__.py", b"")
        self.write("untracked.py", b"injected")
        self.write("native.so", b"out of Python source scope")
        result = self.verify(inventory())
        self.assertFalse(result["ready"])
        self.assertEqual(result["unexpected_paths"], ["untracked.py"])
        self.assertEqual(result["ignored_out_of_scope_entries"], 1)
        self.assertFalse(result["source_scope_verified"])

    def test_pycache_bytecode_is_out_of_scope_but_python_source_is_not(self):
        self.write("__init__.py", b"")
        self.write("__pycache__/normal.pyc", b"cache")
        self.assertTrue(self.verify(inventory())["ready"])
        self.write("__pycache__/untracked.py", b"not a cache")
        self.assertFalse(self.verify(inventory())["ready"])

    def test_model_extra_file_is_blocked_but_hf_download_bookkeeping_allowed(self):
        self.write("config.json", b"{}")
        self.write(".cache/huggingface/download/config.json.metadata", b"cache metadata")
        value = inventory("model", [file_entry("config.json", b"{}")])
        self.assertTrue(self.verify(value)["ready"])
        self.write("unexpected.safetensors", b"extra")
        result = self.verify(value)
        self.assertFalse(result["ready"])
        self.assertEqual(result["unexpected_paths"], ["unexpected.safetensors"])

    def test_directory_symlink_is_not_silently_skipped(self):
        self.write("__init__.py", b"")
        external = self.base / "external"
        external.mkdir()
        (external / "hidden.py").write_text("bad")
        (self.files / "linked").symlink_to(external, target_is_directory=True)
        result = self.verify(inventory())
        self.assertFalse(result["ready"])
        self.assertEqual(result["blockers"][0]["code"], "symlink_directory_not_supported")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFO")
    def test_non_regular_file_is_rejected_without_reading_fifo(self):
        os.mkfifo(self.files / "module.py")
        result = self.verify(inventory(files=[file_entry("module.py", b"")]))
        self.assertFalse(result["ready"])
        self.assertEqual(result["blockers"][0]["code"], "non_regular_file")

    def test_mutation_during_streaming_read_is_detected(self):
        path = self.write("module.py", b"abcdefgh")
        original_read = os.read
        changed = False

        def mutate(descriptor, count):
            nonlocal changed
            chunk = original_read(descriptor, count)
            if chunk and not changed:
                changed = True
                path.write_bytes(b"abcdZZZZ")
            return chunk

        with patch("specpilot.phase1_integrity._CHUNK_BYTES", 4), \
             patch("specpilot.phase1_integrity.os.read", side_effect=mutate):
            result = self.verify(inventory(files=[file_entry("module.py", b"abcdefgh")]))
        self.assertFalse(result["ready"])
        self.assertEqual(result["blockers"][0]["code"], "file_changed_during_verification")

    def test_retargeted_hf_symlink_during_read_is_detected(self):
        first = self.base / "first"
        second = self.base / "second"
        first.write_bytes(b"abcdefgh")
        second.write_bytes(b"abcdefgh")
        link = self.files / "model.safetensors"
        link.symlink_to(first)
        original_read = os.read
        changed = False

        def replace(descriptor, count):
            nonlocal changed
            block = original_read(descriptor, count)
            if block and not changed:
                changed = True
                link.unlink()
                link.symlink_to(second)
            return block

        with patch("specpilot.phase1_integrity.os.read", side_effect=replace):
            result = self.verify(inventory("model", [file_entry("model.safetensors", b"abcdefgh", "sha256")]))
        self.assertFalse(result["ready"])
        self.assertEqual(result["blockers"][0]["code"], "file_changed_during_verification")

    def test_earlier_file_changed_while_later_file_is_hashed_is_rechecked(self):
        first = self.write("a.py", b"first")
        second = self.write("b.py", b"later")
        second_inode = second.stat().st_ino
        original_read = os.read
        changed = False

        def change_earlier(descriptor, count):
            nonlocal changed
            block = original_read(descriptor, count)
            if block and not changed and os.fstat(descriptor).st_ino == second_inode:
                changed = True
                first.write_bytes(b"other")
            return block

        with patch("specpilot.phase1_integrity.os.read", side_effect=change_earlier):
            result = self.verify(inventory(files=[file_entry("a.py", b"first"), file_entry("b.py", b"later")]))
        self.assertFalse(result["ready"])
        self.assertEqual(result["verified_file_count"], 1)
        self.assertEqual(result["files"][0]["status"], "blocked")
        self.assertIn({"path": "a.py", "code": "file_changed_during_verification"}, result["blockers"])

    def test_python_source_added_during_hashing_is_not_omitted_from_scope(self):
        self.write("module.py", b"content")
        original_read = os.read
        added = False

        def add_source(descriptor, count):
            nonlocal added
            block = original_read(descriptor, count)
            if block and not added:
                added = True
                self.write("injected.py", b"extra")
            return block

        with patch("specpilot.phase1_integrity.os.read", side_effect=add_source):
            result = self.verify(inventory(files=[file_entry("module.py", b"content")]))
        self.assertFalse(result["ready"])
        self.assertEqual(result["unexpected_paths"], ["injected.py"])
        self.assertIn({"code": "file_set_changed_during_verification"}, result["blockers"])

    def test_profile_revision_and_kind_mismatches_fail_before_file_access(self):
        value = inventory()
        wrong = copy.deepcopy(value)
        wrong["revision"] = "f" * 40
        with self.assertRaisesRegex(ValueError, "compatibility profile"):
            validate_inventory(wrong, PROFILE, "engine")
        with self.assertRaisesRegex(ValueError, "kind"):
            validate_inventory(value, PROFILE, "model")

    def test_inventory_digest_is_order_independent_but_binds_every_file(self):
        value = inventory(files=[file_entry("b.py", b"b"), file_entry("a.py", b"a")])
        reordered = copy.deepcopy(value)
        reordered["files"].reverse()
        self.assertEqual(inventory_sha256(value), inventory_sha256(reordered))
        reordered["files"][0]["size"] += 1
        self.assertNotEqual(inventory_sha256(value), inventory_sha256(reordered))

    def test_incomplete_empty_duplicate_traversal_and_malformed_inventory_are_rejected(self):
        changes = [lambda x: x.update(complete=False), lambda x: x.update(files=[]),
                   lambda x: x["files"].append(copy.deepcopy(x["files"][0])),
                   lambda x: x["files"][0].update(path="../escape.py"),
                   lambda x: x["files"][0].update(path="/absolute.py"),
                   lambda x: x["files"][0].update(path="part//file.py"),
                   lambda x: x["files"][0].update(path="a\\b.py"),
                   lambda x: x["files"][0].update(path="./file.py"),
                   lambda x: x["files"][0].update(path="C:/file.py"),
                   lambda x: x["files"][0].update(size=True),
                   lambda x: x["files"][0]["digest"].update(value="0" * 39),
                   lambda x: x["files"][0]["digest"].update(algorithm=[]),
                   lambda x: x.update(kind=[]),
                   lambda x: x.update(unknown=True),
                   lambda x: x.update(origin="self_asserted"),
                   lambda x: x["files"][0].update(path="native.so")]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                value = inventory()
                change(value)
                validate_inventory(value)

    def test_duplicate_json_keys_cannot_override_pinned_identity(self):
        raw = json.dumps(inventory()).replace('"complete": true', '"complete": false, "complete": true')
        self.inventory_path.write_text(raw)
        with self.assertRaises(ValueError):
            load_inventory(self.inventory_path)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFO")
    def test_inventory_input_cannot_block_on_a_fifo(self):
        os.mkfifo(self.inventory_path)
        with self.assertRaisesRegex(ValueError, "regular metadata"):
            load_inventory(self.inventory_path)

    def test_streaming_read_uses_bounded_chunks_and_records_verified_bytes(self):
        data = b"x" * (1024 * 1024 + 17)
        self.write("model.safetensors", data)
        original_read = os.read
        sizes = []

        def record(descriptor, count):
            sizes.append(count)
            return original_read(descriptor, count)

        with patch("specpilot.phase1_integrity.os.read", side_effect=record):
            result = self.verify(inventory("model", [file_entry("model.safetensors", data, "sha256")]))
        self.assertTrue(result["ready"])
        self.assertEqual(result["verified_bytes"], len(data))
        self.assertGreater(len(sizes), 1)
        self.assertLessEqual(max(sizes), 1024 * 1024)

    def test_expired_deadline_is_blocked_and_nonfinite_timeout_is_invalid(self):
        self.write("__init__.py", b"")
        with patch("specpilot.phase1_integrity.time.monotonic", side_effect=[1, 3, 3]):
            result = self.verify(inventory(), timeout_s=1)
        self.assertFalse(result["ready"])
        self.assertEqual(result["blockers"][0]["code"], "verification_deadline_exceeded")
        for value in (0, -1, float("nan"), float("inf"), True, "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.verify(inventory(), timeout_s=value)


if __name__ == "__main__":
    unittest.main()
