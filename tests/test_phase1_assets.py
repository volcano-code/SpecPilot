"""Structural model checks use tiny fixture files, never real model weights."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from specpilot.phase1_assets import check_local_model


class Phase1AssetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "model"
        self.model.mkdir()
        self.write("config.json", {"model_type": "fixture", "architectures": ["FixtureForCausalLM"]})
        self.write("tokenizer_config.json", {"tokenizer_class": "FixtureTokenizer"})
        self.write("tokenizer.json", {"model": {"type": "BPE", "vocab": {"ok": 0}}})
        (self.model / "model.safetensors").write_bytes(b"fixture-not-real-weights")

    def write(self, name, value):
        (self.model / name).write_text(json.dumps(value), encoding="utf-8")

    def test_valid_layout_does_not_claim_weight_or_revision_integrity(self):
        report = check_local_model(self.model)
        self.assertTrue(report["ready"])
        self.assertTrue(report["asset_layout_verified"])
        self.assertFalse(report["model_revision_verified"])
        self.assertFalse(report["model_bytes_verified"])
        self.assertFalse(report["model_execution_verified"])
        self.assertEqual(report["weight_file_count"], 1)
        self.assertEqual(report["weight_total_bytes"], 24)
        evidence = next(item for item in report["metadata_files"] if item["path"] == "config.json")
        self.assertEqual(evidence["sha256"], hashlib.sha256((self.model / "config.json").read_bytes()).hexdigest())

    def test_missing_directory_returns_blocked_evidence(self):
        report = check_local_model(self.model / "missing")
        self.assertFalse(report["ready"])
        self.assertFalse(report["checks"][0]["passed"])

    def test_empty_or_syntactically_invalid_model_config_is_blocked(self):
        for content in ("{}", "[]", '{"model_type":"fixture","architectures":[]}',
                        '{"model_type":"fixture","architectures":[""]}'):
            with self.subTest(content=content):
                (self.model / "config.json").write_text(content)
                self.assertFalse(check_local_model(self.model)["ready"])

    def test_duplicate_or_nonfinite_metadata_is_rejected(self):
        for filename in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            original = (self.model / filename).read_bytes()
            for value in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":1e999}'):
                with self.subTest(filename=filename, value=value):
                    (self.model / filename).write_text(value)
                    self.assertFalse(check_local_model(self.model)["ready"])
            (self.model / filename).write_bytes(original)

    def test_requires_tokenizer_config_and_tokenizer_asset(self):
        for filename in ("tokenizer_config.json", "tokenizer.json"):
            path = self.model / filename
            data = path.read_bytes()
            path.unlink()
            self.assertFalse(check_local_model(self.model)["ready"])
            path.write_bytes(data)

    def test_sentencepiece_file_is_supported_as_structural_evidence(self):
        (self.model / "tokenizer.json").unlink()
        (self.model / "tokenizer.model").write_bytes(b"binary-protobuf-fixture")
        report = check_local_model(self.model)
        self.assertTrue(report["ready"])
        self.assertFalse(report["model_bytes_verified"])

    def test_sharded_layout_counts_unique_shards(self):
        (self.model / "model.safetensors").unlink()
        (self.model / "part-01.safetensors").write_bytes(b"one")
        (self.model / "part-02.safetensors").write_bytes(b"two")
        self.write("model.safetensors.index.json", {"weight_map": {
            "layer.a": "part-01.safetensors", "layer.b": "part-01.safetensors",
            "layer.c": "part-02.safetensors"}})
        report = check_local_model(self.model)
        self.assertTrue(report["ready"])
        self.assertEqual(report["weight_file_count"], 2)
        self.assertEqual(report["weight_total_bytes"], 6)

    def test_missing_shard_does_not_fall_back_to_monolithic_weights(self):
        self.write("model.safetensors.index.json", {"weight_map": {"x": "missing.safetensors"}})
        self.assertFalse(check_local_model(self.model)["ready"])

    def test_invalid_shard_paths_are_rejected(self):
        for reference in ("../other.safetensors", "/tmp/other.safetensors", "./other.safetensors",
                          "sub/../other.safetensors", "sub//other.safetensors", "C:/other.safetensors",
                          "sub\\other.safetensors", "other.bin", "", 5):
            with self.subTest(reference=reference):
                self.write("model.safetensors.index.json", {"weight_map": {"x": reference}})
                self.assertFalse(check_local_model(self.model)["ready"])

    def test_malformed_index_is_rejected(self):
        for content in ('{"weight_map":{}}', '{"weight_map":[]}',
                        '{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}',
                        '{"weight_map":{"x":"model.safetensors"},"metadata":[]}'):
            with self.subTest(content=content):
                (self.model / "model.safetensors.index.json").write_text(content)
                self.assertFalse(check_local_model(self.model)["ready"])

    def test_empty_weights_or_directory_instead_of_file_is_blocked(self):
        path = self.model / "model.safetensors"
        path.write_bytes(b"")
        self.assertFalse(check_local_model(self.model)["ready"])
        path.unlink()
        path.mkdir()
        self.assertFalse(check_local_model(self.model)["ready"])

    def test_normal_huggingface_cache_symlinks_are_allowed(self):
        blobs = Path(self.tmp.name) / "blobs"
        blobs.mkdir()
        for filename in ("model.safetensors", "config.json"):
            path = self.model / filename
            blob = blobs / (filename + ".blob")
            path.replace(blob)
            path.symlink_to(blob)
        self.assertTrue(check_local_model(self.model)["ready"])

    def test_broken_selected_cache_links_do_not_silently_fall_back(self):
        (self.model / "model.safetensors.index.json").symlink_to("missing-index")
        self.assertFalse(check_local_model(self.model)["ready"])
        (self.model / "model.safetensors.index.json").unlink()
        (self.model / "tokenizer.json").unlink()
        (self.model / "tokenizer.json").symlink_to("missing-tokenizer")
        (self.model / "tokenizer.model").write_bytes(b"fallback")
        self.assertFalse(check_local_model(self.model)["ready"])

    def test_oversized_config_is_blocked_without_reading_its_payload(self):
        with (self.model / "config.json").open("wb") as stream:
            stream.truncate(8 * 1024 * 1024 + 1)
        self.assertFalse(check_local_model(self.model)["ready"])


if __name__ == "__main__":
    unittest.main()
