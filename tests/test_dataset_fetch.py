"""Source fetch publishes only complete, checked, reusable source bundles."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.dataset import _load_config, _read_sources, fetch_dataset_sources
from specpilot.io import read_json, write_json


PROJECT = Path(__file__).resolve().parents[1]


class Response:
    def __init__(self, payload, url):
        self.payload, self.url = payload, url

    def __enter__(self):
        return self

    def __exit__(self, *arguments):
        return None

    def geturl(self):
        return self.url

    def read(self, limit):
        return self.payload[:limit]


class DatasetFetchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "published"
        self.config = read_json(PROJECT / "configs/dataset_gsm8k.json")
        self.config["tokenizer"]["path"] = "local-tokenizer"
        self.prompts = ["First paragraph\u2028second paragraph\u2029final\u0085line", "Ordinary prompt"]
        self.payloads = [(json.dumps({"question": text}, ensure_ascii=False) + "\n").encode("utf-8")
                         for text in self.prompts]
        template = self.config["sources"][0]
        self.config["sources"] = []
        for index, payload in enumerate(self.payloads):
            source = deepcopy(template)
            source.update(id=f"source-{index}", sha256=hashlib.sha256(payload).hexdigest(),
                          url=f"https://example.invalid/{source['revision']}/source-{index}.jsonl")
            self.config["sources"].append(source)
        self.path = write_json(self.root / "config.json", self.config)

    def response(self, index):
        return Response(self.payloads[index], self.config["sources"][index]["url"])

    def assert_unpublished(self):
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.is_symlink())
        self.assertEqual(list(self.root.glob(".published-fetch-*")), [])

    def test_success_uses_final_paths_and_preserves_unicode_jsonl_records(self):
        with patch("specpilot.dataset.urllib.request.urlopen", side_effect=[self.response(0), self.response(1)]):
            result = fetch_dataset_sources(self.path, self.output)
        self.assertEqual(result["config_path"], str(self.output / "prepare.json"))
        self.assertEqual(read_json(self.output / "fetch.json"), result)
        checked, base = _load_config(result["config_path"], allow_fixture=False)
        self.assertEqual(base, self.output)
        self.assertEqual(checked["tokenizer"]["path"], str(self.root / "local-tokenizer"))
        records, sources = _read_sources(checked, base)
        self.assertEqual([row["prompt"] for row in records], self.prompts)
        self.assertEqual([row["records"] for row in sources], [1, 1])
        for index, item in enumerate(result["files"]):
            self.assertEqual((self.output / item["file"]).read_bytes(), self.payloads[index])
        self.assertFalse(result["formal_dataset_prepared"])
        self.assertNotIn("-fetch-", json.dumps(result))
        self.assertEqual(list(self.root.glob(".published-fetch-*")), [])

    def test_later_network_failure_removes_staging_and_allows_same_path_retry(self):
        with patch("specpilot.dataset.urllib.request.urlopen", side_effect=[self.response(0), OSError("download interrupted")]):
            with self.assertRaisesRegex(OSError, "interrupted"):
                fetch_dataset_sources(self.path, self.output)
        self.assert_unpublished()
        with patch("specpilot.dataset.urllib.request.urlopen", side_effect=[self.response(0), self.response(1)]):
            self.assertEqual(fetch_dataset_sources(self.path, self.output)["status"], "sources_verified")

    def test_later_hash_failure_leaves_no_published_bundle(self):
        wrong = Response(b"wrong bytes", self.config["sources"][1]["url"])
        with patch("specpilot.dataset.urllib.request.urlopen", side_effect=[self.response(0), wrong]):
            with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
                fetch_dataset_sources(self.path, self.output)
        self.assert_unpublished()

    def test_every_url_is_checked_before_first_network_call(self):
        self.config["sources"][1]["url"] = "http://example.invalid/" + self.config["sources"][1]["revision"]
        write_json(self.path, self.config)
        with patch("specpilot.dataset.urllib.request.urlopen") as network:
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                fetch_dataset_sources(self.path, self.output)
            network.assert_not_called()
        self.assert_unpublished()

    def test_existing_directory_and_dangling_symlink_are_preserved(self):
        self.output.mkdir()
        marker = self.output / "user-file.txt"
        marker.write_text("keep")
        with patch("specpilot.dataset.urllib.request.urlopen") as network:
            with self.assertRaisesRegex(ValueError, "must not exist"):
                fetch_dataset_sources(self.path, self.output)
            network.assert_not_called()
        self.assertEqual(marker.read_text(), "keep")
        marker.unlink()
        self.output.rmdir()
        self.output.symlink_to(self.root / "absent-target", target_is_directory=True)
        with patch("specpilot.dataset.urllib.request.urlopen") as network:
            with self.assertRaisesRegex(ValueError, "must not exist"):
                fetch_dataset_sources(self.path, self.output)
            network.assert_not_called()
        self.assertTrue(self.output.is_symlink())
        self.assertFalse((self.root / "absent-target").exists())

    def test_destination_created_during_download_is_not_replaced(self):
        def response(request, **kwargs):
            index = 0 if request.full_url.endswith("source-0.jsonl") else 1
            if index == 1:
                self.output.mkdir()
                (self.output / "owner.txt").write_text("another owner")
            return self.response(index)

        with patch("specpilot.dataset.urllib.request.urlopen", side_effect=response):
            with self.assertRaisesRegex(ValueError, "must not exist"):
                fetch_dataset_sources(self.path, self.output)
        self.assertEqual((self.output / "owner.txt").read_text(), "another owner")
        self.assertEqual(list(self.root.glob(".published-fetch-*")), [])

    def test_hash_correct_but_invalid_jsonl_is_rejected_before_publication(self):
        self.payloads[1] = b"not JSON\n"
        self.config["sources"][1]["sha256"] = hashlib.sha256(self.payloads[1]).hexdigest()
        write_json(self.path, self.config)
        with patch("specpilot.dataset.urllib.request.urlopen", side_effect=[self.response(0), self.response(1)]):
            with self.assertRaises(ValueError):
                fetch_dataset_sources(self.path, self.output)
        self.assert_unpublished()

    def test_report_write_failure_does_not_publish_sources(self):
        actual_write = write_json

        def write(path, value):
            if Path(path).name == "fetch.json":
                raise OSError("report disk failure")
            return actual_write(path, value)

        with patch("specpilot.dataset.urllib.request.urlopen", side_effect=[self.response(0), self.response(1)]), \
                patch("specpilot.dataset.write_json", side_effect=write):
            with self.assertRaisesRegex(OSError, "report disk failure"):
                fetch_dataset_sources(self.path, self.output)
        self.assert_unpublished()


if __name__ == "__main__":
    unittest.main()
