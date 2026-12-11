"""Public metadata collection contracts; no remote requests or model downloads."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import copy
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts import collect_phase1_inventory as collector

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/phase1_compatibility_manifest.json"
PROFILE = json.loads(MANIFEST.read_text())
ENGINE_REV = PROFILE["engine"]["revision"]
MODEL_REV = PROFILE["model"]["revision"]
MODEL_REPO = PROFILE["model"]["repo"]
MODEL_PATH = f"/api/models/{MODEL_REPO}/tree/{MODEL_REV}"
NEXT_URL = "https://huggingface.co" + MODEL_PATH + "?recursive=true&expand=false&limit=1000&cursor=page2"


def blob(value):
    return hashlib.sha1(b"blob " + str(len(value)).encode() + b"\0" + value).hexdigest()


def tree(sha, entries):
    return {"sha": sha, "truncated": False, "tree": entries}


def engine_pages():
    return [
        {"sha": ENGINE_REV, "tree": {"sha": "a" * 40}},
        tree("a" * 40, [{"path": "python", "type": "tree", "mode": "040000", "sha": "b" * 40}]),
        tree("b" * 40, [{"path": "sglang", "type": "tree", "mode": "040000", "sha": "c" * 40}]),
        tree("c" * 40, [
            {"path": "__init__.py", "type": "blob", "mode": "100644", "size": 0, "sha": blob(b"")},
            {"path": "srt", "type": "tree", "mode": "040000", "sha": "e" * 40},
            {"path": "srt/worker.py", "type": "blob", "mode": "100755", "size": 3, "sha": blob(b"x=1")},
            {"path": "srt/kernel.cu", "type": "blob", "mode": "100644", "size": 5, "sha": blob(b"other")},
        ]),
    ]


def model_pages():
    return [
        {"id": MODEL_REPO, "sha": MODEL_REV},
        [{"type": "directory", "path": "weights", "oid": "b" * 40},
         {"type": "file", "path": "config.json", "size": 2, "oid": blob(b"{}")},
         {"type": "file", "path": ".gitattributes", "size": 0, "oid": blob(b"")}],
        [{"type": "file", "path": "weights/model.safetensors", "size": 3, "oid": "e" * 40,
          "lfs": {"size": 3, "oid": hashlib.sha256(b"abc").hexdigest(), "pointerSize": 128}}],
    ]


@contextmanager
def local_response(body=b"{}", *, status=200, headers=None, trickle=False, raw_header_trickle=False):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append({"path": self.path, "headers": dict(self.headers)})
            try:
                if raw_header_trickle:
                    self.connection.sendall(b"HTTP/1.1 200 OK\r\n")
                    for _ in range(100):
                        self.connection.sendall(b"X-Padding: keepwaiting\r\n")
                        time.sleep(0.01)
                    return
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                if trickle:
                    for item in body:
                        self.wfile.write(bytes([item])); self.wfile.flush()
                        time.sleep(0.01)
                else:
                    self.wfile.write(body)
            except (OSError, ConnectionError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    def connect(host, timeout):
        return http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=timeout)
    try:
        with patch.object(collector.http.client, "HTTPSConnection", side_effect=connect):
            yield seen
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=1)


class InventoryCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "collected"

    def collect(self, kind, pages, links=None):
        index = 0
        observed = []
        def request(url, deadline):
            nonlocal index
            observed.append(url)
            value = pages[index]
            header = (links or {}).get(index, "")
            index += 1
            raw = json.dumps(value).encode()
            return value, {"link": header}, {"url": url, "bytes": len(raw),
                                             "response_sha256": hashlib.sha256(raw).hexdigest()}
        with patch.object(collector, "_request_json", side_effect=request):
            report = collector.collect_inventory(str(MANIFEST), str(self.output), kind=kind)
        self.assertEqual(report, json.loads((self.output / "collection.json").read_text()))
        self.assertFalse(report["model_weights_downloaded"])
        self.assertFalse(report["source_contents_downloaded"])
        self.assertFalse(report["local_files_verified"])
        self.assertFalse(report["source_independently_attested"])
        self.assertFalse(report["gpu_execution_verified"])
        return report, observed

    def test_git_commit_to_package_tree_is_bound_and_only_python_sources_collected(self):
        report, urls = self.collect("engine", engine_pages())
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["file_count"], 2)
        self.assertEqual(len(urls), 4)
        self.assertTrue(urls[0].endswith("/commits/" + ENGINE_REV))
        self.assertTrue(urls[-1].endswith("/trees/" + "c" * 40 + "?recursive=1"))
        inventory = json.loads((self.output / "inventory.json").read_text())
        self.assertEqual(inventory["source_prefix"], "python/sglang/")
        self.assertEqual([item["path"] for item in inventory["files"]], ["__init__.py", "srt/worker.py"])
        self.assertEqual(inventory["files"][0]["size"], 0)

    def test_default_collection_does_not_discover_environment_tokens(self):
        with patch.dict(os.environ, {"GITHUB_TOKEN": "unused-default-token",
                                     "SPECPILOT_GITHUB_TOKEN": "unused-selected-token"}):
            report, _ = self.collect("engine", engine_pages())
        self.assertTrue(report["passed"], report)
        self.assertFalse(report["github_token_explicitly_selected"])
        self.assertNotIn("unused-", json.dumps(report))

    def test_explicit_engine_token_is_passed_to_each_github_request_but_not_saved(self):
        token = "ghs_test_only_explicit_token"
        pages = iter(engine_pages())
        observed = []
        def request(url, deadline, *, github_token):
            self.assertTrue(url.startswith("https://api.github.com/repos/"))
            self.assertEqual(github_token, token)
            observed.append(url)
            value = next(pages)
            raw = json.dumps(value).encode()
            return value, {}, {"url": url, "bytes": len(raw),
                               "response_sha256": hashlib.sha256(raw).hexdigest()}
        with patch.dict(os.environ, {"SELECTED_GITHUB_TOKEN": token}), \
                patch.object(collector, "_request_json", side_effect=request):
            report = collector.collect_inventory(str(MANIFEST), str(self.output), kind="engine",
                                                 github_token_env="SELECTED_GITHUB_TOKEN")
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(observed), 4)
        self.assertTrue(report["github_token_explicitly_selected"])
        for path in self.output.iterdir():
            self.assertNotIn(token, path.read_text())
            self.assertNotIn("Authorization", path.read_text())

    def test_missing_empty_or_unsafe_explicit_token_is_blocked_before_network(self):
        for index, value in enumerate((None, "", " ", "token\n", "token\r\nX-Injected: bad", "nonascii-☃")):
            with self.subTest(value=value):
                output = self.root / f"invalid-token-{index}"
                environment = {} if value is None else {"SELECTED_GITHUB_TOKEN": value}
                with patch.dict(os.environ, environment, clear=True), \
                        patch.object(collector, "_request_json") as request:
                    report = collector.collect_inventory(str(MANIFEST), str(output), kind="engine",
                                                         github_token_env="SELECTED_GITHUB_TOKEN")
                request.assert_not_called()
                self.assertEqual(report["status"], "blocked")
                self.assertFalse(report["passed"])
                self.assertTrue(report["github_token_explicitly_selected"])
                self.assertEqual(report, json.loads((output / "collection.json").read_text()))
                self.assertFalse((output / "inventory.json").exists())

    def test_model_auth_option_is_rejected_before_reading_environment_or_network(self):
        with patch.object(os.environ, "get", side_effect=AssertionError("must not read token")), \
                patch.object(collector, "_request_json") as request:
            with self.assertRaisesRegex(ValueError, "only for engine"):
                collector.collect_inventory(str(MANIFEST), str(self.output), kind="model",
                                             github_token_env="SELECTED_GITHUB_TOKEN")
        request.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_auth_option_requires_an_environment_variable_name(self):
        for name in (False, 123, "", "1NAME", "token=value", "bad name", "NAME\n"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "environment variable name"):
                collector.collect_inventory(str(MANIFEST), str(self.output), kind="engine", github_token_env=name)
        self.assertFalse(self.output.exists())

    def test_cli_authenticated_http_failure_does_not_disclose_token_or_response_body(self):
        token = "ghs_test_secret_must_not_be_saved"
        output = io.StringIO()
        argv = ["collect_phase1_inventory.py", "--manifest", str(MANIFEST), "--kind", "engine",
                "--output-dir", str(self.output), "--github-token-env", "SELECTED_GITHUB_TOKEN"]
        with local_response(json.dumps({"message": token}).encode(), status=403,
                            headers={"Authorization": token, "X-RateLimit-Remaining": token}) as seen, \
                patch.dict(os.environ, {"SELECTED_GITHUB_TOKEN": token}), \
                patch.object(collector.sys, "argv", argv), redirect_stdout(output):
            exit_code = collector.main()
        self.assertEqual(exit_code, 1)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["headers"]["Authorization"], "Bearer " + token)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "blocked")
        self.assertIn("HTTP 403", report["error_message"])
        self.assertNotIn(token, output.getvalue())
        self.assertEqual(report, json.loads((self.output / "collection.json").read_text()))
        self.assertFalse((self.output / "inventory.json").exists())

    def test_truncated_git_tree_never_becomes_complete_inventory(self):
        pages = engine_pages(); pages[-1]["truncated"] = True
        report, _ = self.collect("engine", pages)
        self.assertFalse(report["passed"])
        self.assertFalse((self.output / "inventory.json").exists())

    def test_changed_git_commit_identity_is_blocked(self):
        pages = engine_pages(); pages[0]["sha"] = "f" * 40
        report, urls = self.collect("engine", pages)
        self.assertFalse(report["passed"])
        self.assertEqual(len(urls), 1)

    def test_changed_git_tree_identity_is_blocked(self):
        pages = engine_pages(); pages[1]["sha"] = "f" * 40
        report, _ = self.collect("engine", pages)
        self.assertFalse(report["passed"])

    def test_python_symlink_is_not_hash_checked_as_regular_source(self):
        pages = engine_pages(); pages[-1]["tree"][0]["mode"] = "120000"
        report, _ = self.collect("engine", pages)
        self.assertFalse(report["passed"])

    def test_duplicate_git_paths_fail(self):
        pages = engine_pages(); pages[-1]["tree"].append(copy.deepcopy(pages[-1]["tree"][0]))
        report, _ = self.collect("engine", pages)
        self.assertFalse(report["passed"])

    def test_hf_pagination_uses_lfs_content_hash_and_keeps_small_git_files(self):
        report, urls = self.collect("model", model_pages(), {1: f'<{NEXT_URL}>; rel="next"'})
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(urls), 3)
        self.assertEqual(urls[-1], NEXT_URL)
        inventory = json.loads((self.output / "inventory.json").read_text())
        entries = {item["path"]: item for item in inventory["files"]}
        self.assertEqual(entries["config.json"]["digest"]["algorithm"], "git_blob_sha1")
        self.assertEqual(entries["weights/model.safetensors"]["digest"],
                         {"algorithm": "sha256", "value": hashlib.sha256(b"abc").hexdigest()})
        self.assertEqual(report["total_file_bytes"], 5)

    def test_hf_changed_revision_fails_before_file_pages(self):
        pages = model_pages(); pages[0]["sha"] = "f" * 40
        report, urls = self.collect("model", pages)
        self.assertFalse(report["passed"])
        self.assertEqual(len(urls), 1)

    def test_hf_lfs_size_mismatch_fails(self):
        pages = model_pages(); pages[2][0]["lfs"]["size"] = 128
        report, _ = self.collect("model", pages, {1: f'<{NEXT_URL}>; rel="next"'})
        self.assertFalse(report["passed"])

    def test_hf_duplicate_file_across_pages_fails(self):
        pages = model_pages(); pages[2].append(copy.deepcopy(pages[1][1]))
        report, _ = self.collect("model", pages, {1: f'<{NEXT_URL}>; rel="next"'})
        self.assertFalse(report["passed"])

    def test_cross_provider_pagination_is_rejected_before_request(self):
        bad = NEXT_URL.replace("huggingface.co", "example.com")
        report, urls = self.collect("model", model_pages(), {1: f'<{bad}>; rel="next"'})
        self.assertFalse(report["passed"])
        self.assertEqual(len(urls), 2)

    def test_pagination_cannot_change_revision_or_drop_recursion(self):
        for url in (NEXT_URL.replace(MODEL_REV, "a" * 40), NEXT_URL.replace("recursive=true", "recursive=false"),
                    NEXT_URL + "&token=secret", NEXT_URL + "&cursor=duplicate"):
            with self.subTest(url=url), self.assertRaises(collector.MetadataError):
                collector._next_page(f'<{url}>; rel="next"', MODEL_PATH)

    def test_unknown_pagination_header_is_not_treated_as_complete(self):
        with self.assertRaises(collector.MetadataError):
            collector._next_page("not a link", MODEL_PATH)

    def test_repeated_page_is_rejected(self):
        report, urls = self.collect("model", model_pages(), {
            1: f'<{NEXT_URL}>; rel="next"', 2: f'<{NEXT_URL}>; rel="next"'})
        self.assertFalse(report["passed"])
        self.assertEqual(len(urls), 3)

    def test_metadata_path_traversal_is_rejected(self):
        pages = model_pages(); pages[1][1]["path"] = "../config.json"
        report, _ = self.collect("model", pages)
        self.assertFalse(report["passed"])

    def test_partial_failure_retains_report_and_no_usable_inventory(self):
        with patch.object(collector, "_request_json", side_effect=collector.MetadataError("Metadata request returned HTTP 429")):
            report = collector.collect_inventory(str(MANIFEST), str(self.output), kind="engine")
        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "blocked")
        self.assertTrue((self.output / "collection.json").is_file())
        self.assertFalse((self.output / "inventory.json").exists())

    def test_existing_output_cannot_be_overwritten(self):
        self.output.mkdir(); (self.output / "keep").write_text("previous evidence")
        with self.assertRaises(FileExistsError):
            collector.collect_inventory(str(MANIFEST), str(self.output), kind="model")
        self.assertEqual((self.output / "keep").read_text(), "previous evidence")

    def test_invalid_deadline_fails_before_output(self):
        for timeout in (False, 0, -1, float("nan"), float("inf"), 1801):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                collector.collect_inventory(str(MANIFEST), str(self.output), kind="engine", timeout_s=timeout)
        self.assertFalse(self.output.exists())


class MetadataTransportTests(unittest.TestCase):
    URL = "https://api.github.com/repos/sgl-project/sglang/git/trees/" + "a" * 40

    def test_no_proxy_or_credentials_are_sent(self):
        with local_response() as seen, patch.dict(os.environ, {
            "HTTPS_PROXY": "http://127.0.0.1:1", "HF_TOKEN": "secret", "GITHUB_TOKEN": "secret"}):
            value, _, evidence = collector._request_json(self.URL, time.monotonic() + 2)
        self.assertEqual(value, {})
        self.assertEqual(evidence["bytes"], 2)
        self.assertNotIn("Authorization", seen[0]["headers"])
        self.assertNotIn("secret", json.dumps(seen))

    def test_explicit_token_is_sent_only_as_github_bearer_header_without_proxy(self):
        token = "ghs_test_transport_token"
        with local_response() as seen, patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:1"}):
            value, _, evidence = collector._request_json(self.URL, time.monotonic() + 2, github_token=token)
        self.assertEqual(value, {})
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["headers"]["Authorization"], "Bearer " + token)
        self.assertNotIn(token, seen[0]["path"])
        self.assertNotIn(token, json.dumps(evidence))

    def test_explicit_token_cannot_be_sent_to_hf_or_any_other_host(self):
        for url in ("https://huggingface.co/api/models/owner/model",
                    "https://api.github.com.example.com/repos/owner/repo",
                    "https://api.github.com:443/repos/owner/repo"):
            with self.subTest(url=url), patch.object(collector.http.client, "HTTPSConnection") as connection:
                with self.assertRaises(collector.MetadataError):
                    collector._request_json(url, time.monotonic() + 2, github_token="ghs_test_token")
                connection.assert_not_called()

    def test_authenticated_redirect_is_refused_without_forwarding_token(self):
        token = "ghs_test_redirect_token"
        with local_response(status=302, headers={"Location": "https://huggingface.co/api/models/owner/model"}) as seen:
            with self.assertRaisesRegex(collector.MetadataError, "302"):
                collector._request_json(self.URL, time.monotonic() + 2, github_token=token)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["headers"]["Authorization"], "Bearer " + token)

    def test_redirect_is_not_followed(self):
        with local_response(status=302, headers={"Location": "https://example.com/secret"}) as seen:
            with self.assertRaisesRegex(collector.MetadataError, "302"):
                collector._request_json(self.URL, time.monotonic() + 2)
        self.assertEqual(len(seen), 1)

    def test_duplicate_nonfinite_and_invalid_json_fail(self):
        for body in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}', b'not json', b'\xff'):
            with self.subTest(body=body), local_response(body):
                with self.assertRaises(collector.MetadataError):
                    collector._request_json(self.URL, time.monotonic() + 2)

    def test_response_size_is_bounded(self):
        with local_response(b'{"long":1}'), patch.object(collector, "MAX_RESPONSE_BYTES", 3):
            with self.assertRaisesRegex(collector.MetadataError, "size limit"):
                collector._request_json(self.URL, time.monotonic() + 2)

    def test_body_trickle_has_total_deadline(self):
        with local_response(b' ' * 100 + b'{}', trickle=True):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                collector._request_json(self.URL, time.monotonic() + 0.1)
            self.assertLess(time.monotonic() - started, 0.6)

    def test_header_trickle_has_total_deadline(self):
        with local_response(raw_header_trickle=True):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                collector._request_json(self.URL, time.monotonic() + 0.1)
            self.assertLess(time.monotonic() - started, 0.6)

    def test_url_policy_rejects_credentials_and_non_metadata_hosts(self):
        for url in ("http://api.github.com/repos/x/y", "https://user:pass@huggingface.co/api/models/x/y",
                    "https://huggingface.co/x/y/resolve/main/model.bin", "https://api.github.com:443/repos/x/y",
                    "https://example.com/repos/x/y", "https://api.github.com/repos/x/y?token=secret"):
            with self.subTest(url=url), self.assertRaises(collector.MetadataError):
                collector._safe_url(url)


if __name__ == "__main__":
    unittest.main()
