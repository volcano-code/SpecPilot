"""Real temporary-file moves for the narrowly approved collision layout."""
import base64
import copy
import csv
import hashlib
import io
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

from specpilot import phase1_layout as layout
from specpilot.phase1_wheels import AuditFailure


def digest(data):
    return hashlib.sha256(data).hexdigest()


def row(path, data):
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    return [path, "sha256=" + encoded, str(len(data))]


class Phase1LayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prefix = self.root / "env"
        self.main = self.prefix / "lib/python3.12/site-packages"
        self.main.mkdir(parents=True)
        self.cache = self.root / "cache"
        self.cache.mkdir(mode=0o700)
        self.archive = self.cache / "archive-v0"
        self.archive.mkdir()
        self.side = self.main.parent / layout.SIDE_NAME
        self.pth = self.main / layout.PTH_NAME
        self.lock = self.root / "requirements.lock"
        self.policy = copy.deepcopy(layout.POLICY)
        self.backends = {"flashinfer-python": b"# original FlashInfer build hooks\n",
                         "torch-c-dlpack-ext": b"# original DLPack build hooks\n"}
        self.metadata = {}
        self.records = {}
        self.rows = {}
        for name, package in (("flashinfer-python", "flashinfer"), ("torch-c-dlpack-ext", "torch_c_dlpack_ext")):
            p = self.policy[name]
            metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {p['version']}\n\n".encode()
            self.metadata[name] = metadata
            p.update(metadata_sha256=digest(metadata), backend_sha256=digest(self.backends[name]),
                     backend_bytes=len(self.backends[name]))
            files = {p["dist_info"] + "/METADATA": metadata,
                     p["dist_info"] + "/WHEEL": b"Wheel-Version: 1.0\nTag: cp312-cp312-linux_x86_64\n",
                     package + "/__init__.py": b"# fixture module; never imported\n",
                     "build_backend.py": self.backends[name]}
            if name == "torch-c-dlpack-ext":
                files[package + "/fixture.so"] = b"native fixture bytes"
            rows = []
            for relative, data in files.items():
                target = self.main / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                rows.append(row(relative, data))
            self.rows[name] = rows
            if name == "torch-c-dlpack-ext":
                canonical = [{"path": r[0], "algorithm": "sha256",
                              "digest": base64.urlsafe_b64decode(r[1].split("=", 1)[1] + "=").hex(), "size": int(r[2])}
                             for r in rows]
                canonical.sort(key=lambda item: item["path"])
                self.payload_digest = layout._digest(canonical)
                self.payload_count = len(canonical)
                self.payload_size = sum(item["size"] for item in canonical)
                extra = self.main / p["dist_info"] / "INSTALLER"
                extra.write_bytes(b"uv")
                rows.append(row(p["dist_info"] + "/INSTALLER", b"uv"))
            rows.append([p["dist_info"] + "/RECORD", "", ""])
            self.write_record(name)
            donor = self.archive / name
            (donor / p["dist_info"]).mkdir(parents=True)
            (donor / "build_backend.py").write_bytes(self.backends[name])
            (donor / p["dist_info"] / "METADATA").write_bytes(metadata)
        self.lock.write_text("".join(f"{name}=={p['version']} --hash=sha256:{p['wheel_sha256']}\n"
                                     for name, p in self.policy.items()))
        for target, value in (("POLICY", self.policy), ("PAYLOAD_MANIFEST_SHA256", self.payload_digest),
                              ("PAYLOAD_FILES", self.payload_count), ("PAYLOAD_BYTES", self.payload_size)):
            patcher = patch.object(layout, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for patcher in (patch.object(layout.sys, "prefix", str(self.prefix)),
                        patch.object(layout, "_target_supported", return_value=True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_record(self, name):
        buffer = io.StringIO(newline="")
        csv.writer(buffer, lineterminator="\n").writerows(self.rows[name])
        path = self.main / self.policy[name]["dist_info"] / "RECORD"
        path.write_text(buffer.getvalue())
        self.records[name] = path.read_bytes()

    def snapshot(self, root=None):
        root = root or self.root
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def run_layout(self, **kwargs):
        return layout.isolate_known_package_conflict(self.lock, self.cache, **kwargs)

    def codes(self, report):
        return {item["code"] for item in report["blockers"]}

    def assert_success(self, report):
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["extra_site_packages"], [str(self.side)])
        self.assertEqual(report["main_site_packages"], str(self.main))
        self.assertEqual(report["metadata_graph_before"], report["metadata_graph_after"])
        self.assertEqual(report["record_sha256_before"], report["record_sha256_after"])
        self.assertEqual(self.pth.read_bytes(), (str(self.side) + "\n").encode())
        self.assertEqual(report["pth"]["sha256"], digest(self.pth.read_bytes()))
        self.assertEqual((self.side / self.policy["torch-c-dlpack-ext"]["dist_info"] / "RECORD").read_bytes(),
                         self.records["torch-c-dlpack-ext"])
        self.assertEqual((self.main / "build_backend.py").read_bytes(), self.backends["flashinfer-python"])
        self.assertEqual((self.side / "build_backend.py").read_bytes(), self.backends["torch-c-dlpack-ext"])
        self.assertFalse((self.main / "torch_c_dlpack_ext").exists())
        self.assertEqual((self.side / "torch_c_dlpack_ext/fixture.so").read_bytes(), b"native fixture bytes")
        for key in ("deployment_ready", "gpu_execution_verified", "model_execution_verified", "record_rewritten",
                    "network_used", "full_wheel_archive_verified", "source_independently_attested"):
            self.assertFalse(report[key], key)

    def test_dlpack_winner_moves_original_and_restores_flashinfer_from_read_only_cache(self):
        before_cache = self.snapshot(self.cache)
        result = self.run_layout()
        self.assert_success(result)
        self.assertEqual(result["observed_flat_winner"], "torch-c-dlpack-ext")
        self.assertEqual(len(result["moves"]), 3)
        self.assertEqual(before_cache, self.snapshot(self.cache))

    def test_flashinfer_winner_keeps_main_inode_and_copies_dlpack_original_from_cache(self):
        path = self.main / "build_backend.py"
        path.write_bytes(self.backends["flashinfer-python"])
        inode = path.stat().st_ino
        before_cache = self.snapshot(self.cache)
        result = self.run_layout()
        self.assert_success(result)
        self.assertEqual(result["observed_flat_winner"], "flashinfer-python")
        self.assertEqual(len(result["moves"]), 2)
        self.assertEqual(path.stat().st_ino, inode)
        self.assertEqual(before_cache, self.snapshot(self.cache))

    def test_unknown_winner_blocks_without_moving_anything(self):
        (self.main / "build_backend.py").write_bytes(b"unrecognized bytes")
        before = self.snapshot()
        result = self.run_layout()
        self.assertIn("layout_unknown_conflicting_bytes", self.codes(result))
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(self.side.exists())

    def test_unknown_version_or_archive_hash_blocks_before_layout(self):
        for replacement in ("torch-c-dlpack-ext==0.1.6", "torch-c-dlpack-ext==0.1.5"):
            with self.subTest(replacement=replacement):
                self.lock.write_text(replacement + " --hash=sha256:" + "a" * 64 + "\n")
                before = self.snapshot()
                self.assertIn("layout_lock_not_supported", self.codes(self.run_layout()))
                self.assertEqual(self.snapshot(), before)

    def test_existing_side_or_pth_is_never_overwritten(self):
        for path in (self.side, self.pth):
            with self.subTest(path=path.name):
                path.write_bytes(b"preexisting")
                before = self.snapshot()
                result = self.run_layout()
                self.assertIn("layout_destination_already_exists", self.codes(result))
                self.assertEqual(self.snapshot(), before)
                path.unlink()

    def test_deleted_record_payload_row_cannot_hide_a_native_file(self):
        name = "torch-c-dlpack-ext"
        self.rows[name] = [r for r in self.rows[name] if not r[0].endswith("fixture.so")]
        self.write_record(name)
        before = self.snapshot()
        self.assertIn("layout_original_wheel_payload_manifest_differs", self.codes(self.run_layout()))
        self.assertEqual(self.snapshot(), before)

    def test_unrecorded_payload_file_blocks(self):
        (self.main / "torch_c_dlpack_ext/untracked.py").write_bytes(b"unexpected")
        before = self.snapshot()
        self.assertIn("layout_unrecorded_payload_file", self.codes(self.run_layout()))
        self.assertEqual(self.snapshot(), before)

    def test_modified_payload_bytes_block(self):
        (self.main / "torch_c_dlpack_ext/fixture.so").write_bytes(b"changed native bytes")
        before = self.snapshot()
        result = self.run_layout()
        self.assertTrue({"digest_mismatch", "size_mismatch"} & self.codes(result))
        self.assertEqual(self.snapshot(), before)

    def test_linked_payload_is_rejected_even_when_target_bytes_match(self):
        path = self.main / "torch_c_dlpack_ext/fixture.so"
        target = self.root / "external"
        target.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(target)
        result = self.run_layout()
        self.assertIn("layout_non_regular_or_linked_file", self.codes(result))
        self.assertFalse(self.side.exists())

    def test_wrong_cache_donor_metadata_blocks_before_moving(self):
        p = self.policy["flashinfer-python"]
        (self.archive / "flashinfer-python" / p["dist_info"] / "METADATA").write_bytes(b"wrong")
        before = self.snapshot()
        self.assertIn("layout_cache_donor_metadata_differs", self.codes(self.run_layout()))
        self.assertEqual(self.snapshot(), before)

    def test_missing_cache_donor_blocks(self):
        (self.archive / "flashinfer-python/build_backend.py").write_bytes(b"wrong bytes")
        before = self.snapshot()
        self.assertIn("layout_cache_donor_missing_or_ambiguous", self.codes(self.run_layout()))
        self.assertEqual(self.snapshot(), before)

    def test_unapproved_cache_root_is_not_read_or_changed(self):
        result = layout.isolate_known_package_conflict(self.lock, self.root, timeout_s=120)
        self.assertIn("layout_cache_not_private_sibling", self.codes(result))
        self.assertFalse(self.side.exists())

    def test_write_failure_after_moves_rolls_back_original_files(self):
        before = self.snapshot()
        with patch.object(layout, "_atomic_new_file", side_effect=OSError("fixture disk failure")):
            result = self.run_layout()
        self.assertFalse(result["passed"])
        self.assertTrue(result["rollback"]["completed"], result)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(self.side.exists())
        self.assertFalse(list(self.main.parent.glob(".specpilot-dlpack-stage-*")))

    def test_post_publication_validation_failure_removes_pth_and_restores_original_layout(self):
        before = self.snapshot()
        original = layout._metadata_graph
        def fail_after_publish(roots, *args, **kwargs):
            if len(roots) == 2:
                raise AuditFailure("fixture_post_move_failure")
            return original(roots, *args, **kwargs)
        with patch.object(layout, "_metadata_graph", side_effect=fail_after_publish):
            result = self.run_layout()
        self.assertFalse(result["passed"])
        self.assertTrue(result["rollback"]["completed"], result)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(self.side.exists())
        self.assertFalse(self.pth.exists())

    def test_sigterm_between_rename_and_bookkeeping_rolls_back(self):
        before = self.snapshot()
        original = layout.os.rename
        signalled = False
        def terminate_after_rename(source, target):
            nonlocal signalled
            original(source, target)
            if not signalled:
                signalled = True
                os.kill(os.getpid(), signal.SIGTERM)
        with patch.object(layout.os, "rename", side_effect=terminate_after_rename):
            result = self.run_layout()
        self.assertIn("layout_interrupted", self.codes(result))
        self.assertEqual(result["interrupted_signal"], signal.SIGTERM)
        self.assertTrue(result["rollback"]["completed"], result)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(list(self.main.parent.glob(".specpilot-dlpack-stage-*")))

    def test_sigterm_between_pth_publication_and_bookkeeping_rolls_back(self):
        before = self.snapshot()
        original = layout._atomic_new_file
        def terminate_after_pth(path, data):
            original(path, data)
            if path == self.pth:
                os.kill(os.getpid(), signal.SIGTERM)
        with patch.object(layout, "_atomic_new_file", side_effect=terminate_after_pth):
            result = self.run_layout()
        self.assertIn("layout_interrupted", self.codes(result))
        self.assertTrue(result["rollback"]["completed"], result)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(self.side.exists())

    def test_changed_main_backend_during_final_graph_check_blocks(self):
        original = layout._metadata_graph
        def change_after_publish(roots, *args, **kwargs):
            result = original(roots, *args, **kwargs)
            if len(roots) == 2:
                (self.main / "build_backend.py").write_bytes(b"unexpected concurrent change")
            return result
        with patch.object(layout, "_metadata_graph", side_effect=change_after_publish):
            result = self.run_layout()
        self.assertFalse(result["passed"])
        self.assertTrue({"digest_mismatch", "size_mismatch"} & self.codes(result))
        # A concurrent unrecognized replacement is retained for diagnosis.
        self.assertEqual(result["status"], "rollback_incomplete")
        self.assertFalse(self.pth.exists())


if __name__ == "__main__":
    unittest.main()
