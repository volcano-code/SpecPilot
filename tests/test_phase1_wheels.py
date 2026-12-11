"""Offline installed-wheel fixtures: local RECORD consistency and Git scope differ."""
import base64
import copy
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot import phase1_wheels as wheels
from specpilot.compatibility import manifest_sha256
from specpilot.phase1_integrity import inventory_sha256


ROOT = Path(__file__).resolve().parents[1]
PROFILE = json.loads((ROOT / "configs/phase1_compatibility_manifest.json").read_text())


def record_digest(content, algorithm="sha256"):
    value = base64.urlsafe_b64encode(hashlib.new(algorithm, content).digest()).decode().rstrip("=")
    return algorithm + "=" + value


def git_entry(path, content):
    digest = hashlib.sha1(b"blob " + str(len(content)).encode("ascii") + b"\0" + content).hexdigest()
    return {"path": path, "size": len(content), "digest": {"algorithm": "git_blob_sha1", "value": digest}}


class Phase1WheelsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.prefix = self.base / "env"
        self.site = self.prefix / "lib/python3.12/site-packages"
        self.site.mkdir(parents=True)
        self.lock = self.base / "requirements.lock"
        self.manifest = self.base / "manifest.json"
        self.manifest.write_text(json.dumps(PROFILE))
        self.inventory = self.base / "inventory.json"
        self.distributions = []
        self.rows = {}
        self.addCleanup(patch.stopall)
        patch.object(wheels.sys, "prefix", str(self.prefix)).start()
        patch.object(wheels.importlib.metadata, "distributions", side_effect=lambda: iter(self.distributions)).start()

    def lock_packages(self, packages):
        self.lock.write_text("".join(f"{name}=={version} --hash=sha256:{'1' * 64}\n"
                                     for name, version in sorted(packages.items())))

    def install(self, name="example", version="1.0", files=None, algorithms=None):
        metadata = self.site / (name.replace("-", "_") + "-" + version + ".dist-info")
        metadata.mkdir()
        content = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n\n".encode()
        (metadata / "METADATA").write_bytes(content)
        rows = [[metadata.name + "/METADATA", record_digest(content), str(len(content))]]
        for relative, data in (files if files is not None else {name.replace("-", "_") + "/__init__.py": b""}).items():
            target = Path(os.path.abspath(self.site / relative))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            rows.append([relative, record_digest(data, (algorithms or {}).get(relative, "sha256")), str(len(data))])
        wheel = b"Wheel-Version: 1.0\nGenerator: explicit-offline-fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        (metadata / "WHEEL").write_bytes(wheel)
        rows.append([metadata.name + "/WHEEL", record_digest(wheel), str(len(wheel))])
        rows.append([metadata.name + "/RECORD", "", ""])
        self.rows[metadata] = rows
        self.write_record(metadata)
        self.distributions.append(importlib.metadata.PathDistribution(metadata))
        return metadata

    def write_record(self, metadata):
        stream = io.StringIO(newline="")
        csv.writer(stream, lineterminator="\n").writerows(self.rows[metadata])
        (metadata / "RECORD").write_text(stream.getvalue(), newline="")

    def codes(self, report):
        return ({item["code"] for item in report["blockers"]}
                | {item["code"] for package in report.get("distributions", []) for item in package["blockers"]})

    def records(self, **kwargs):
        return wheels.audit_installed_records(self.lock, **kwargs)

    def engine(self, expected=None, installed=None):
        expected = expected or {"__init__.py": b"", "srt/model.py": b"VALUE = 1\n",
                                "kernels/aot/tool.py": b"# omitted from this wheel\n"}
        installed = installed or {"__init__.py": b"", "srt/model.py": b"VALUE = 1\n",
                                  "_version.py": b"__version__ = '0.5.23'\n"}
        value = {"schema_version": 1, "kind": "engine", "repo": PROFILE["engine"]["repo"],
                 "revision": PROFILE["engine"]["revision"], "origin": "engine_github_git_tree",
                 "scope": "python_source_files", "source_prefix": "python/sglang/", "complete": True,
                 "files": [git_entry(path, data) for path, data in expected.items()]}
        self.inventory.write_text(json.dumps(value))
        metadata = self.install("sglang", PROFILE["engine"]["version"],
                                {"sglang/" + path: data for path, data in installed.items()})
        self.lock_packages({"sglang": PROFILE["engine"]["version"]})
        return metadata, value

    def source(self, **kwargs):
        return wheels.audit_installed_engine_sources(self.manifest, self.inventory, **kwargs)

    def assert_no_execution_claim(self, result):
        for key in ("wheel_archive_verified", "source_independently_attested", "deployment_ready",
                    "gpu_execution_verified", "model_execution_verified", "performance_claims_allowed", "network_used"):
            self.assertFalse(result[key], key)

    def test_all_strong_record_hashes_and_in_prefix_console_scripts(self):
        files = {"example/__init__.py": b"code", "example/native.so": b"native",
                 "../../../bin/example": b"#!/env/bin/python\n"}
        self.install(files=files, algorithms={"example/native.so": "sha384", "../../../bin/example": "sha512"})
        self.lock_packages({"example": "1.0"})
        result = self.records()
        self.assertTrue(result["passed"], result)
        self.assertTrue(result["record_consistency_verified"])
        self.assertEqual(result["hashed_file_count"], 5)
        self.assertEqual(result["unhashed_file_count"], 1)
        self.assertEqual(result["lock_sha256"], hashlib.sha256(self.lock.read_bytes()).hexdigest())
        self.assertEqual(result["prefix"], str(self.prefix))
        self.assert_no_execution_claim(result)

    def test_self_only_record_cannot_certify_unchecked_installed_native_bytes(self):
        metadata = self.install(files={"example/native.so": b"unchecked native bytes"})
        self.lock_packages({"example": "1.0"})
        self.rows[metadata] = [[metadata.name + "/RECORD", "", ""]]
        self.write_record(metadata)
        result = self.records()
        self.assertFalse(result["passed"])
        self.assertFalse(result["record_consistency_verified"])
        self.assertEqual(result["verified_distribution_count"], 0)
        self.assertIn("record_has_no_hashed_payload", self.codes(result))

    def test_both_required_wheel_metadata_files_must_participate_in_hash_checks(self):
        metadata = self.install(files={"example/native.so": b"checked bytes"})
        self.lock_packages({"example": "1.0"})
        original = copy.deepcopy(self.rows[metadata])
        for filename in ("METADATA", "WHEEL"):
            for mode in ("omitted", "unhashed", "empty", "missing", "corrupted"):
                with self.subTest(filename=filename, mode=mode):
                    self.rows[metadata] = copy.deepcopy(original)
                    path = metadata / filename
                    content = path.read_bytes()
                    row = next(row for row in self.rows[metadata] if row[0] == metadata.name + "/" + filename)
                    if mode == "omitted":
                        self.rows[metadata].remove(row)
                    elif mode == "unhashed":
                        row[1:] = ["", ""]
                    elif mode == "empty":
                        row[1:] = [record_digest(b""), "0"]
                    elif mode == "missing":
                        path.unlink()
                    else:
                        path.write_bytes(content.replace(b"Metadata-Version: 2.1", b"Metadata-Version: 2.2")
                                         if filename == "METADATA" else content.replace(b"1.0", b"1.1"))
                    self.write_record(metadata)
                    result = self.records()
                    self.assertFalse(result["passed"], result)
                    self.assertFalse(result["record_consistency_verified"])
                    if mode == "corrupted":
                        self.assertIn("digest_mismatch", self.codes(result))
                    path.write_bytes(content)

    def test_metadata_only_wheel_is_valid_without_a_python_or_native_module(self):
        self.install(files={})
        self.lock_packages({"example": "1.0"})
        result = self.records()
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["hashed_file_count"], 2)
        self.assertGreater(result["hashed_bytes"], 0)

    def test_native_corruption_missing_file_and_wrong_size_block(self):
        self.install(files={"example/native.so": b"good", "example/missing.so": b"x", "example/short.so": b"long"})
        self.lock_packages({"example": "1.0"})
        (self.site / "example/native.so").write_bytes(b"evil")
        (self.site / "example/missing.so").unlink()
        (self.site / "example/short.so").write_bytes(b"x")
        result = self.records()
        self.assertFalse(result["passed"])
        self.assertTrue({"digest_mismatch", "missing_file", "size_mismatch"}.issubset(self.codes(result)))

    def test_missing_duplicate_and_wrong_version_distributions_block(self):
        self.install("wrong", "2.0")
        first = self.install("duplicate", "1.0")
        self.distributions.append(importlib.metadata.PathDistribution(first))
        self.lock_packages({"missing": "1.0", "wrong": "1.0", "duplicate": "1.0"})
        result = self.records()
        self.assertFalse(result["passed"])
        self.assertTrue({"distribution_missing", "duplicate_installed_distribution", "installed_version_mismatch"}
                        .issubset(self.codes(result)))

    def test_duplicate_record_paths_are_normalized_before_rejection(self):
        metadata = self.install()
        self.rows[metadata].append(["example/../example/__init__.py", record_digest(b""), "0"])
        self.write_record(metadata)
        self.lock_packages({"example": "1.0"})
        self.assertIn("duplicate_record_path", self.codes(self.records()))

    def test_record_escape_and_outside_symlink_target_block(self):
        metadata = self.install()
        self.lock_packages({"example": "1.0"})
        self.rows[metadata].insert(1, ["../../../../outside", record_digest(b"x"), "1"])
        self.write_record(metadata)
        self.assertIn("path_outside_interpreter_prefix", self.codes(self.records()))
        self.rows[metadata].pop(1)
        self.write_record(metadata)
        target = self.base / "outside"
        target.write_bytes(b"")
        path = self.site / "example/__init__.py"
        path.unlink()
        path.symlink_to(target)
        self.assertIn("path_outside_interpreter_prefix", self.codes(self.records()))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFO")
    def test_fifo_is_rejected_without_opening_a_blocking_reader(self):
        self.install()
        self.lock_packages({"example": "1.0"})
        path = self.site / "example/__init__.py"
        path.unlink()
        os.mkfifo(path)
        self.assertIn("non_regular_file", self.codes(self.records()))

    def test_unhashed_code_blocks_but_generated_bytecode_is_reported(self):
        metadata = self.install(files={"example/source.py": b"x=1", "example/__pycache__/source.pyc": b"cache"})
        self.lock_packages({"example": "1.0"})
        self.rows[metadata][2][1:] = ["", ""]
        self.write_record(metadata)
        result = self.records()
        self.assertTrue(result["passed"])
        self.assertEqual(result["unhashed_file_count"], 2)
        self.assertIn("example/__pycache__/source.pyc", result["distributions"][0]["unhashed_paths_sample"])
        self.rows[metadata][1][1:] = ["", ""]
        self.write_record(metadata)
        self.assertIn("unhashed_non_generated_record_file", self.codes(self.records()))

    def test_unknown_algorithm_malformed_hash_and_size_block(self):
        metadata = self.install()
        self.lock_packages({"example": "1.0"})
        for digest, size, code in (("sha1=AAAA", "0", "unsupported_record_digest"),
                                   ("sha256=???", "0", "invalid_record_digest"),
                                   (record_digest(b""), "-1", "invalid_record_size"),
                                   (record_digest(b""), "", "hashed_record_file_has_no_size")):
            with self.subTest(code=code):
                self.rows[metadata][1][1:] = [digest, size]
                self.write_record(metadata)
                self.assertIn(code, self.codes(self.records()))

    def test_file_change_after_hash_is_detected_by_final_observation(self):
        self.install(files={"example/first.so": b"good", "example/second.so": b"last"})
        self.lock_packages({"example": "1.0"})
        original = wheels._stream

        def change_first(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path.name == "second.so":
                (self.site / "example/first.so").write_bytes(b"evil")
            return result

        with patch.object(wheels, "_stream", side_effect=change_first):
            self.assertIn("file_changed_during_audit", self.codes(self.records()))

    def test_record_self_entry_cannot_overwrite_earlier_metadata_observation(self):
        metadata = self.install()
        self.lock_packages({"example": "1.0"})
        original = wheels._stream

        def change_record(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path.name == "__init__.py":
                with (metadata / "RECORD").open("a") as stream:
                    stream.write("changed after parsing\n")
            return result

        with patch.object(wheels, "_stream", side_effect=change_record):
            self.assertIn("file_changed_during_audit", self.codes(self.records()))

    def test_streaming_change_is_detected(self):
        self.install(files={"example/native.so": b"abcdefgh"})
        self.lock_packages({"example": "1.0"})
        original_read = os.read
        path = self.site / "example/native.so"
        inode = path.stat().st_ino
        changed = False

        def mutate(fd, count):
            nonlocal changed
            data = original_read(fd, count)
            if data and os.fstat(fd).st_ino == inode and not changed:
                changed = True
                path.write_bytes(b"abcdZZZZ")
            return data

        with patch.object(wheels, "CHUNK_BYTES", 4), patch.object(wheels.os, "read", side_effect=mutate):
            self.assertIn("file_changed_during_audit", self.codes(self.records()))

    def test_bounded_work_stops_at_byte_count_and_deadline_limits(self):
        self.install()
        self.lock_packages({"example": "1.0"})
        with patch.object(wheels, "MAX_HASH_BYTES", 1):
            self.assertIn("hashed_byte_limit", self.codes(self.records()))
        with patch.object(wheels, "MAX_FILES", 1):
            self.assertIn("invalid_or_oversized_record", self.codes(self.records()))
        with patch.object(wheels.time, "monotonic", side_effect=[0.0, 0.0] + [1.0] * 20):
            self.assertIn("audit_deadline_exceeded", self.codes(self.records(timeout_s=0.1)))
        for value in (0, -1, float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.records(timeout_s=value)

    def test_pinned_packaging_omissions_and_generated_file_have_separate_coverage(self):
        self.engine()
        result = self.source()
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["matched_source_files"], 2)
        self.assertEqual(result["omitted_upstream_paths"], ["kernels/aot/tool.py"])
        self.assertEqual(result["git_source_coverage"], {"matched": 2, "total": 3, "fraction": 2 / 3})
        self.assertEqual(result["installed_python_coverage"]["fraction"], 1.0)
        generated = result["generated_files"][0]
        self.assertEqual(generated["path"], "_version.py")
        self.assertEqual(generated["sha256"], hashlib.sha256((self.site / "sglang/_version.py").read_bytes()).hexdigest())
        self.assertFalse(generated["git_source_verified"])
        self.assertFalse(result["all_upstream_python_files_installed"])
        self.assert_no_execution_claim(result)

    def test_modified_source_cannot_pass_by_rewriting_its_record(self):
        self.engine(installed={"__init__.py": b"", "srt/model.py": b"VALUE = 9\n"})
        self.assertTrue(self.records()["record_consistency_verified"])
        result = self.source()
        self.assertFalse(result["passed"])
        self.assertIn("digest_mismatch", self.codes(result))

    def test_unexpected_upstream_omission_blocks(self):
        self.engine(installed={"__init__.py": b""})
        result = self.source()
        self.assertFalse(result["passed"])
        self.assertEqual(result["unexpected_omissions"], ["srt/model.py"])
        self.assertIn("unexpected_upstream_python_omissions", self.codes(result))

    def test_missing_recorded_source_does_not_become_packaging_omission(self):
        self.engine()
        (self.site / "sglang/srt/model.py").unlink()
        result = self.source()
        self.assertFalse(result["passed"])
        self.assertNotIn("srt/model.py", result["omitted_upstream_paths"])
        self.assertEqual(result["missing_installed_python_paths"], ["srt/model.py"])
        self.assertIn("missing_file", self.codes(result))

    def test_recorded_extra_and_unrecorded_python_block(self):
        self.engine(installed={"__init__.py": b"", "srt/model.py": b"VALUE = 1\n", "unknown.py": b"x=1\n"})
        (self.site / "sglang/unrecorded.py").write_text("x=2\n")
        result = self.source()
        self.assertFalse(result["passed"])
        self.assertEqual(result["extra_python_paths"], ["unknown.py"])
        self.assertEqual(result["unrecorded_python_paths"], ["unrecorded.py"])

    def test_recorded_python_outside_sglang_package_is_not_silently_ignored(self):
        metadata, _ = self.engine()
        code = b"x = 1\n"
        (self.site / "outside.py").write_bytes(code)
        self.rows[metadata].insert(1, ["outside.py", record_digest(code), str(len(code))])
        self.write_record(metadata)
        result = self.source()
        self.assertFalse(result["passed"])
        self.assertEqual(result["recorded_python_outside_package"], ["outside.py"])
        self.assertIn("engine_record_python_outside_package", self.codes(result))

    def test_different_commit_cannot_reuse_reviewed_packaging_exceptions(self):
        self.engine()
        profile = copy.deepcopy(PROFILE)
        profile["engine"]["revision"] = "a" * 40
        self.manifest.write_text(json.dumps(profile))
        value = json.loads(self.inventory.read_text())
        value["revision"] = "a" * 40
        self.inventory.write_text(json.dumps(value))
        result = self.source()
        self.assertFalse(result["passed"])
        self.assertIn("unsupported_source_packaging_reference", self.codes(result))

    def test_added_python_during_audit_blocks_final_file_set(self):
        self.engine()
        original = wheels._stream

        def add_source(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path.name == "model.py":
                (self.site / "sglang/late.py").write_text("x=1\n")
            return result

        with patch.object(wheels, "_stream", side_effect=add_source):
            self.assertIn("python_file_set_changed_during_audit", self.codes(self.source()))

    def test_combined_report_binds_same_interpreter_and_all_three_input_fingerprints(self):
        _, inventory = self.engine()
        for name, version in PROFILE["packages"].items():
            if name != "sglang":
                self.install(name, version)
        self.lock_packages(PROFILE["packages"])
        result = wheels.audit_installed_environment(self.manifest, self.lock, self.inventory)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["lock_sha256"], hashlib.sha256(self.lock.read_bytes()).hexdigest())
        self.assertEqual(result["manifest_sha256"], manifest_sha256(PROFILE))
        self.assertEqual(result["inventory_sha256"], inventory_sha256(inventory))
        for key in ("record_audit", "engine_source_audit"):
            self.assertEqual(result[key]["interpreter"], result["interpreter"])
            self.assertEqual(result[key]["prefix"], result["prefix"])
        self.assert_no_execution_claim(result)

    def test_combined_report_rejects_a_lock_missing_other_profile_packages(self):
        self.engine()
        result = wheels.audit_installed_environment(self.manifest, self.lock, self.inventory)
        self.assertFalse(result["passed"])
        self.assertIn("lock_profile_version_mismatch", self.codes(result))


if __name__ == "__main__":
    unittest.main()
