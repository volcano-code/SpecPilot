from __future__ import annotations

import hashlib
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from specpilot.dataset import check_dataset, fetch_dataset_sources, group_prompts, prepare_dataset
from specpilot.io import read_json, write_json


def fixture_config(root: Path, rows: list[dict] | None = None) -> Path:
    if rows is None:
        # Lexically independent cases; changing only the number would correctly
        # collapse to one template component and cannot form three splits.
        words = ["amber", "birch", "cedar", "delta", "elm", "fern", "garnet", "hazel", "iris", "jade",
                 "kelp", "linen", "maple", "navy", "opal", "pine", "quartz", "reed", "sage", "teal"]
        rows = [{"id": str(i), "prompt": f"{words[i % 20]} {words[(i * 3 + 1) % 20]} topic{i} topic{i + 100}"}
                for i in range(80)]
    source = root / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    config = {
        "schema_version": 1, "name": "unit-fixture", "seed": 42,
        "sources": [{"id": "fixture-source", "path": "source.jsonl", "url": "https://example.invalid/" + "a" * 40 + "/data.jsonl",
                     "revision": "a" * 40, "sha256": sha, "license": "fixture", "text_field": "prompt",
                     "id_field": "id", "group_field": None, "fixture": True}],
        "models": {"target": {"id": "fixture-target", "revision": "b" * 40},
                   "draft": {"id": "fixture-draft", "revision": "c" * 40}},
        "tokenizer": {"backend": "fixture_lexical", "path": "tokenizer", "model_id": "fixture-target",
                      "revision": "b" * 40, "files": {}, "add_special_tokens": True,
                      "mode": "raw_completions", "transformers_version": None, "tokenizers_version": None},
        "budgets": {"context_length": 256, "max_input_tokens": 128, "max_output_tokens": 64},
        "split_ratios": {"train": .6, "val": .2, "test": .2},
        "grouping": {"near_duplicate_jaccard": .8, "shingle_size": 3, "numeric_templates": True},
        "length_bucket_edges": [16, 64, 128], "minimum_per_split": 1,
    }
    return write_json(root / "config.json", config)


class DatasetTests(unittest.TestCase):
    def test_grouping_links_normalization_numeric_templates_and_transitive_families(self):
        rows = [
            {"record_id": "1", "prompt": "  Alice has 12 red apples.  ", "declared_group": None},
            {"record_id": "2", "prompt": "alice HAS 12 red apples.", "declared_group": None},
            {"record_id": "3", "prompt": "Alice has 38 red apples.", "declared_group": "trajectory-a"},
            {"record_id": "4", "prompt": "Explain a totally different followup", "declared_group": "trajectory-a"},
            {"record_id": "5", "prompt": "Copper conducts electricity", "declared_group": None},
        ]
        grouped, stats = group_prompts(rows)
        self.assertEqual(len({row["group_id"] for row in grouped[:4]}), 1)
        self.assertNotEqual(grouped[0]["group_id"], grouped[4]["group_id"])
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(group_prompts(list(reversed(rows)))[0], grouped)
        self.assertFalse(stats["semantic_deduplication_verified"])

    def test_near_duplicate_one_word_change_is_grouped(self):
        common = "Explain how the water cycle moves water from the ocean into the atmosphere and then back to land through rain"
        rows = [{"record_id": "a", "prompt": common + " today"},
                {"record_id": "b", "prompt": common + " tomorrow"}]
        grouped, stats = group_prompts(rows)
        self.assertEqual(grouped[0]["group_id"], grouped[1]["group_id"])
        self.assertGreater(stats["links"]["near_duplicate"], 0)

    def test_prepare_is_deterministic_and_fixture_cannot_be_formal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture_config(root)
            a = prepare_dataset(config, root / "a", allow_fixture=True)
            b = prepare_dataset(config, root / "b", allow_fixture=True)
            self.assertEqual(a, b)
            for name in a["files"]:
                self.assertEqual((root / "a" / name).read_bytes(), (root / "b" / name).read_bytes())
            self.assertFalse(a["formal_ready"])
            self.assertTrue(a["contains_fixture_data"])
            loaded = check_dataset(root / "a", allow_fixture=True)
            self.assertEqual(set(loaded["splits"]), {"train", "val", "test"})
            groups = [set(row["group_id"] for row in loaded["splits"][split]) for split in ("train", "val", "test")]
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
            with self.assertRaisesRegex(ValueError, "Fixture"):
                check_dataset(root / "a")
            with self.assertRaisesRegex(ValueError, "Fixture"):
                prepare_dataset(config, root / "denied")
            with self.assertRaisesRegex(ValueError, "must not exist"):
                prepare_dataset(config, root / "a", allow_fixture=True)

    def test_mutable_revision_budget_and_tokenizer_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            original = read_json(path)
            mutations = [
                lambda c: c["models"]["target"].update(revision="main"),
                lambda c: c["tokenizer"].update(model_id="wrong-target"),
                lambda c: c["budgets"].update(context_length=100),
                lambda c: c["split_ratios"].update(train=.9),
                lambda c: c["tokenizer"].update(add_special_tokens=False),
                lambda c: c["grouping"].update(numeric_templates=False),
            ]
            for i, mutate in enumerate(mutations):
                config = json.loads(json.dumps(original))
                mutate(config)
                write_json(path, config)
                with self.assertRaises(ValueError):
                    prepare_dataset(path, root / f"bad-{i}", allow_fixture=True)

    def test_source_and_output_tampering_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            prepare_dataset(path, root / "out", allow_fixture=True)
            with (root / "source.jsonl").open("a") as handle:
                handle.write('{}\n')
            with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
                prepare_dataset(path, root / "bad", allow_fixture=True)
            with (root / "out/train.jsonl").open("a") as handle:
                handle.write('{}\n')
            with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
                check_dataset(root / "out", allow_fixture=True)

    def test_single_template_family_cannot_be_split_to_fill_quotas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root, [{"id": str(i), "prompt": f"Compute {i} plus {i + 1} and explain the answer"} for i in range(50)])
            with self.assertRaisesRegex(ValueError, "Too few retained"):
                prepare_dataset(path, root / "out", allow_fixture=True)
            self.assertFalse((root / "out").exists())

    def test_unknown_tokenizer_assets_fail_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            c = read_json(path)
            c["sources"][0]["fixture"] = False
            c["tokenizer"].update(backend="transformers", transformers_version="5.19.0", tokenizers_version="0.23.2",
                                  files={"tokenizer.json": {"sha256": "d" * 64}, "tokenizer_config.json": {"sha256": "e" * 64}})
            write_json(path, c)
            with self.assertRaisesRegex(ValueError, "tokenizer directory unavailable"):
                prepare_dataset(path, root / "out")
            (root / "tokenizer").mkdir()
            (root / "tokenizer/tokenizer.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Tokenizer asset hash mismatch"):
                prepare_dataset(path, root / "out")

    def test_length_filter_keeps_whole_source_grouping_before_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            c = read_json(path)
            c["budgets"]["max_input_tokens"] = 6
            c["length_bucket_edges"] = [6]
            write_json(path, c)
            manifest = prepare_dataset(path, root / "out", allow_fixture=True)
            self.assertTrue(all(row["input_tokens"] <= 6 for split in check_dataset(root / "out", allow_fixture=True)["splits"].values() for row in split))
            self.assertEqual(manifest["grouping_summary"]["records"], 80)

    def test_declared_group_field_is_mandatory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            c = read_json(path)
            c["sources"][0]["group_field"] = "trajectory"
            write_json(path, c)
            with self.assertRaisesRegex(ValueError, "group_field"):
                prepare_dataset(path, root / "out", allow_fixture=True)

    def test_file_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            prepare_dataset(path, root / "out", allow_fixture=True)
            f = root / "out/train.jsonl"
            f.rename(root / "outside.jsonl")
            f.symlink_to(root / "outside.jsonl")
            with self.assertRaisesRegex(ValueError, "symlinks"):
                check_dataset(root / "out", allow_fixture=True)

    def test_fetch_requires_pinned_url_and_hash_checks_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            c = read_json(path)
            c["sources"][0]["fixture"] = False
            c["tokenizer"].update(backend="transformers", transformers_version="5.19.0", tokenizers_version="0.23.2",
                                  files={"tokenizer.json": {"sha256": "d" * 64}, "tokenizer_config.json": {"sha256": "e" * 64}})
            c["sources"][0]["url"] = "https://example.invalid/main/data.jsonl"
            write_json(path, c)
            with self.assertRaisesRegex(ValueError, "immutable revision"):
                fetch_dataset_sources(path, root / "download")
            c["sources"][0]["url"] = "https://example.invalid/" + "a" * 40 + "/data.jsonl"
            write_json(path, c)

            class Response:
                def __enter__(self): return self
                def __exit__(self, *args): return None
                def geturl(self): return c["sources"][0]["url"]
                def read(self, limit): return b"wrong bytes"

            with patch("specpilot.dataset.urllib.request.urlopen", return_value=Response()):
                with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
                    fetch_dataset_sources(path, root / "bad-hash")
            self.assertFalse((root / "bad-hash/prepare.json").exists())

    def test_rehashed_cross_split_copy_is_caught_by_lexical_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            prepare_dataset(path, root / "out", allow_fixture=True)
            bundle = check_dataset(root / "out", allow_fixture=True)
            train = bundle["splits"]["train"][0]
            val = bundle["splits"]["val"]
            for key in ("prompt", "prompt_id", "normalized_prompt_sha256", "input_tokens", "length_bucket", "token_ids_sha256"):
                val[0][key] = train[key]
            blob = "".join(json.dumps(row) + "\n" for row in val).encode()
            (root / "out/val.jsonl").write_bytes(blob)
            manifest = bundle["manifest"]
            manifest["files"]["val.jsonl"].update(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
            write_json(root / "out/manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "Lexical/family leakage"):
                check_dataset(root / "out", allow_fixture=True)

    def test_tokenizer_load_uses_only_pinned_assets_and_no_remote_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            config = read_json(path)
            assets = root / "tokenizer"
            assets.mkdir()
            pin_files = {}
            for name in ("tokenizer.json", "tokenizer_config.json"):
                blob = ("{\"file\": \"" + name + "\"}").encode()
                (assets / name).write_bytes(blob)
                pin_files[name] = {"sha256": hashlib.sha256(blob).hexdigest()}
            (assets / "custom_tokenizer.py").write_text("raise AssertionError('must never be imported')")
            (assets / "config.json").write_text('{"untrusted":true}')
            config["sources"][0]["fixture"] = False
            config["tokenizer"].update(backend="transformers", transformers_version="5.19.0", tokenizers_version="0.23.2", files=pin_files)
            write_json(path, config)
            seen = {}

            class FakeTokenizer:
                is_fast = True

                def encode(self, text, *, add_special_tokens, truncation):
                    self_case.assertTrue(add_special_tokens)
                    self_case.assertFalse(truncation)
                    return [0, 1, 2, 3]

            class FakeAutoTokenizer:
                @staticmethod
                def from_pretrained(directory, **kwargs):
                    seen["files"] = {p.name for p in Path(directory).iterdir()}
                    seen["kwargs"] = kwargs
                    return FakeTokenizer()

            self_case = self
            module = types.SimpleNamespace(AutoTokenizer=FakeAutoTokenizer)
            versions = {"transformers": "5.19.0", "tokenizers": "0.23.2"}
            with patch.dict("sys.modules", {"transformers": module}), patch("specpilot.dataset.importlib.metadata.version", side_effect=lambda name: versions[name]):
                # This artifact only exists inside a unit-test mock and is not
                # retained or reported as a formal real-tokenizer validation.
                manifest = prepare_dataset(path, root / "mocked-branch")
            self.assertEqual(seen["files"], set(pin_files))
            self.assertEqual(seen["kwargs"], {"local_files_only": True, "trust_remote_code": False, "use_fast": True})
            self.assertEqual(set(manifest["tokenizer"]["files"]), set(pin_files))
            for entry in manifest["tokenizer"]["files"].values():
                self.assertEqual(len(entry["sha256"]), 64)
                self.assertEqual(len(entry["git_blob_sha1"]), 40)

    def test_fixture_manifest_cannot_claim_formal_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            manifest = prepare_dataset(path, root / "out", allow_fixture=True)
            manifest.update(contains_fixture_data=False, formal_ready=True)
            write_json(root / "out/manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "fixture status"):
                check_dataset(root / "out")


if __name__ == "__main__":
    unittest.main()
