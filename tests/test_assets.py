from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from specpilot.assets import (
    _PinnedRedirectHandler, check_tokenizer_assets, download_tokenizer_assets,
    import_tokenizer_assets,
)
from specpilot.io import read_json, write_json
from tests.test_dataset import fixture_config


def assets_config(root: Path) -> tuple[Path, dict[str, bytes]]:
    path = fixture_config(root)
    config = read_json(path)
    config["sources"][0]["fixture"] = False
    config["models"]["target"]["id"] = "example/Target"
    config["models"]["draft"]["id"] = "example/Draft"
    payloads = {"config.json": b'{"model_type":"qwen3"}\n',
                "tokenizer.json": b'{"version":"1.0","model":{}}\n',
                "tokenizer_config.json": b'{"tokenizer_class":"PreTrainedTokenizerFast"}\n'}
    pins = {name: {"sha256": hashlib.sha256(payload).hexdigest(),
                   "git_blob_sha1": hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()}
            for name, payload in payloads.items()}
    config["tokenizer"].update(backend="transformers", model_id="example/Target", path="assets/tokenizer",
                              files=pins, transformers_version="5.19.0", tokenizers_version="0.23.2")
    write_json(path, config)
    return path, payloads


class Response(io.BytesIO):
    def __init__(self, payload: bytes, url: str, *, length: str | None = None, encoding: str = "identity"):
        super().__init__(payload)
        self.url = url
        self.headers = {"Content-Length": str(len(payload)) if length is None else length,
                        "Content-Encoding": encoding}

    def geturl(self):
        return self.url

    def getcode(self):
        return 200


class Opener:
    def __init__(self, payloads: dict[str, bytes]):
        self.payloads = payloads
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        return Response(self.payloads[request.full_url.rsplit("/", 1)[1]], request.full_url)


class TokenizerAssetsTests(unittest.TestCase):
    def test_check_missing_is_read_only_and_not_tokenizer_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, _ = assets_config(root)
            result = check_tokenizer_assets(config)
            self.assertFalse(result["ready"])
            self.assertFalse((root / "assets").exists())
            self.assertFalse(result["tokenizer_implementation_executed"])
            self.assertFalse(result["model_execution_verified"])

    def test_import_commits_only_verified_files_then_check_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            source = root / "provided"
            source.mkdir()
            for name, payload in payloads.items():
                (source / name).write_bytes(payload)
            (source / "model.safetensors").write_bytes(b"must not be copied")
            result = import_tokenizer_assets(config, source)
            self.assertTrue(result["ready"], result)
            destination = Path(result["asset_directory"])
            self.assertEqual({path.name for path in destination.iterdir()}, set(payloads))
            self.assertTrue(check_tokenizer_assets(config)["ready"])
            self.assertFalse(result["network_used"])
            self.assertFalse(result["model_weights_downloaded"])
            self.assertEqual(sum(f["bytes"] for f in result["files"]), sum(map(len, payloads.values())))

    def test_matching_destination_reuses_without_network_or_credential_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            destination = root / "assets/tokenizer"
            destination.mkdir(parents=True)
            for name, payload in payloads.items():
                (destination / name).write_bytes(payload)
            with patch("specpilot.assets.urllib.request.build_opener") as network:
                result = download_tokenizer_assets(config, token_env="SPECPILOT_NONEXISTENT_TEST_TOKEN")
            self.assertTrue(result["ready"])
            self.assertTrue(result["reused_existing"])
            network.assert_not_called()

    def test_incomplete_or_conflicting_existing_directory_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            destination = root / "assets/tokenizer"
            destination.mkdir(parents=True)
            (destination / "config.json").write_bytes(b"wrong")
            with patch("specpilot.assets.urllib.request.build_opener") as network:
                result = download_tokenizer_assets(config)
            self.assertFalse(result["ready"])
            self.assertEqual(result["blockers"][0]["code"], "destination_conflict")
            self.assertEqual((destination / "config.json").read_bytes(), b"wrong")
            self.assertEqual(len(list(destination.iterdir())), 1)
            network.assert_not_called()

    def test_import_hash_mismatch_never_publishes_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            source = root / "provided"
            source.mkdir()
            for name, payload in payloads.items():
                (source / name).write_bytes(payload)
            (source / "tokenizer.json").write_bytes(b"{}")
            result = import_tokenizer_assets(config, source)
            self.assertFalse(result["ready"])
            self.assertTrue(any(item["code"] == "asset_integrity_mismatch" for item in result["blockers"]))
            self.assertFalse((root / "assets/tokenizer").exists())

    def test_download_verifies_all_files_before_atomic_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            opener = Opener(payloads)
            destination = root / "assets/tokenizer"
            original_open = opener.open

            def open_and_check(request, timeout):
                self.assertFalse(destination.exists())
                return original_open(request, timeout)

            with patch("specpilot.assets.urllib.request.build_opener", return_value=opener), patch.object(opener, "open", side_effect=open_and_check):
                result = download_tokenizer_assets(config)
            self.assertTrue(result["ready"], result)
            self.assertTrue(result["network_used"])
            self.assertEqual(len(opener.requests), len(payloads))
            self.assertTrue(all("/resolve/" + "b" * 40 + "/" in req.full_url for req in opener.requests))
            self.assertTrue(all(not req.has_header("Authorization") for req in opener.requests))
            self.assertTrue(check_tokenizer_assets(config)["ready"])

    def test_later_corrupt_download_cleans_staging_and_leaves_no_partial_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            payloads["tokenizer_config.json"] = b"corrupt"
            with patch("specpilot.assets.urllib.request.build_opener", return_value=Opener(payloads)):
                result = download_tokenizer_assets(config)
            self.assertFalse(result["ready"])
            self.assertEqual(result["blockers"][0]["code"], "asset_integrity_mismatch")
            self.assertFalse((root / "assets/tokenizer").exists())
            self.assertEqual(list((root / "assets").iterdir()), [])

    def test_access_denials_are_blocked_without_credential_body_or_signed_url(self):
        for status in (401, 403):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config, _ = assets_config(root)
                secret = "hf_SUPER_SECRET_CREDENTIAL"
                with patch.dict(os.environ, {"SPECPILOT_TEST_TOKEN": secret}), patch("specpilot.assets.urllib.request.build_opener") as factory:
                    factory.return_value.open.side_effect = urllib.error.HTTPError(
                        "https://huggingface.co/fake?signature=secret", status,
                        "private error " + secret, {}, io.BytesIO(secret.encode()))
                    result = download_tokenizer_assets(config, token_env="SPECPILOT_TEST_TOKEN")
                serialized = json.dumps(result)
                self.assertNotIn(secret, serialized)
                self.assertNotIn("signature", serialized)
                self.assertEqual(result["blockers"][0]["code"], "model_access_required")
                self.assertEqual(result["blockers"][0]["http_status"], status)
                self.assertFalse((root / "assets/tokenizer").exists())

    def test_network_error_text_is_not_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = assets_config(Path(tmp))
            with patch("specpilot.assets.urllib.request.build_opener") as factory:
                factory.return_value.open.side_effect = urllib.error.URLError("secret-proxy-password-and-signed-url")
                result = download_tokenizer_assets(config)
            self.assertNotIn("secret-proxy", json.dumps(result))
            self.assertEqual(result["blockers"][0]["code"], "network_or_file_transfer_failed")

    def test_malformed_http_stream_and_slow_chunks_never_publish_partial_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            with patch("specpilot.assets.urllib.request.build_opener") as factory:
                factory.return_value.open.side_effect = http.client.IncompleteRead(b"private-body-content")
                result = download_tokenizer_assets(config)
            self.assertNotIn("private-body", json.dumps(result))
            self.assertEqual(result["blockers"][0]["code"], "network_or_file_transfer_failed")
            clock = [0.0]

            class SlowResponse(Response):
                def read1(self, limit):
                    clock[0] += 61
                    return super().read1(limit)

            class SlowOpener:
                def open(self, req, timeout):
                    return SlowResponse(payloads[req.full_url.rsplit("/", 1)[1]], req.full_url)

            with patch("specpilot.assets.urllib.request.build_opener", return_value=SlowOpener()), patch("specpilot.assets.time.monotonic", side_effect=lambda: clock[0]):
                result = download_tokenizer_assets(config)
            self.assertEqual(result["blockers"][0]["code"], "asset_transfer_timeout")
            self.assertFalse((root / "assets/tokenizer").exists())
            self.assertEqual(list((root / "assets").iterdir()), [])

    def test_redirects_keep_same_origin_auth_and_strip_cross_origin_auth(self):
        handler = _PinnedRedirectHandler()
        request = urllib.request.Request("https://huggingface.co/example/Target/resolve/" + "b" * 40 + "/tokenizer.json",
                                         headers={"Authorization": "Bearer hf_secret", "Cookie": "secret-cookie",
                                                  "Proxy-Authorization": "secret-proxy", "Accept-Encoding": "identity"})
        same = handler.redirect_request(request, None, 302, "Found", {}, "/api/resolve-cache/tokenizer.json")
        self.assertEqual(same.get_header("Authorization"), "Bearer hf_secret")
        cross = handler.redirect_request(request, None, 302, "Found", {}, "https://us.aws.cdn.hf.co/asset?signature=opaque")
        self.assertIsNone(cross.get_header("Authorization"))
        self.assertIsNone(cross.get_header("Cookie"))
        self.assertIsNone(cross.get_header("Proxy-authorization"))
        self.assertEqual(cross.get_header("Accept-encoding"), "identity")
        returned = handler.redirect_request(cross, None, 302, "Found", {}, "https://huggingface.co/asset")
        self.assertIsNone(returned.get_header("Authorization"))

    def test_redirects_reject_arbitrary_origins_and_unsafe_https_forms(self):
        handler = _PinnedRedirectHandler()
        request = urllib.request.Request("https://huggingface.co/example/Target/resolve/" + "b" * 40 + "/tokenizer.json")
        for url in ("http://huggingface.co/asset", "https://127.0.0.1/asset", "https://huggingface.co.evil.example/asset",
                    "https://huggingface.co@evil.example/asset", "https://user@huggingface.co/asset",
                    "https://huggingface.co:8443/asset", "https://huggingface.co:0/asset", "file:///etc/passwd", "https://huggingface.co/asset#fragment"):
            with self.subTest(url=url), self.assertRaisesRegex(Exception, "download_origin_rejected"):
                handler.redirect_request(request, None, 302, "Found", {}, url)

    def test_symlink_destination_parent_and_required_source_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            real = root / "real"
            real.mkdir()
            (root / "assets").symlink_to(real, target_is_directory=True)
            result = download_tokenizer_assets(config)
            self.assertEqual(result["blockers"][0]["code"], "symlink_path_rejected")
            self.assertEqual(list(real.iterdir()), [])
            source = root / "source"
            source.mkdir()
            for name, payload in payloads.items():
                (source / name).write_bytes(payload)
            (source / "tokenizer.json").unlink()
            (real / "tokenizer.json").write_bytes(payloads["tokenizer.json"])
            (source / "tokenizer.json").symlink_to(real / "tokenizer.json")
            result = import_tokenizer_assets(config, source, root / "new")
            self.assertFalse(result["ready"])
            self.assertFalse((root / "new").exists())

    def test_wrong_revision_repo_and_mutable_revision_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _ = assets_config(root)
            original = read_json(path)
            mutations = [lambda c: c["tokenizer"].update(revision="c" * 40),
                         lambda c: c["models"]["target"].update(revision="main"),
                         lambda c: (c["models"]["target"].update(id="https://evil.example/model"),
                                    c["tokenizer"].update(model_id="https://evil.example/model"))]
            for change in mutations:
                current = json.loads(json.dumps(original))
                change(current)
                write_json(path, current)
                with patch("specpilot.assets.urllib.request.build_opener") as network, self.assertRaises(ValueError):
                    download_tokenizer_assets(path)
                network.assert_not_called()

    def test_declared_size_and_both_hash_pins_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            with patch("specpilot.assets.MAX_ASSET_BYTES", 5), patch("specpilot.assets.urllib.request.build_opener", return_value=Opener(payloads)):
                result = download_tokenizer_assets(config)
            self.assertEqual(result["blockers"][0]["code"], "asset_size_limit")
            current = read_json(config)
            current["tokenizer"]["files"]["config.json"]["git_blob_sha1"] = "0" * 40
            write_json(config, current)
            with patch("specpilot.assets.urllib.request.build_opener", return_value=Opener(payloads)):
                result = download_tokenizer_assets(config)
            self.assertEqual(result["blockers"][0]["code"], "asset_integrity_mismatch")

    def test_missing_explicit_credential_and_invalid_timeout_do_not_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = assets_config(Path(tmp))
            with patch.dict(os.environ, {}, clear=True), patch("specpilot.assets.urllib.request.build_opener") as network:
                result = download_tokenizer_assets(config, token_env="SPECPILOT_MISSING_TOKEN")
                self.assertEqual(result["blockers"][0]["code"], "requested_credential_unavailable")
                for timeout in (0, -1, float("nan"), float("inf"), 301, True):
                    with self.assertRaises(ValueError):
                        download_tokenizer_assets(config, timeout_s=timeout)
                with self.assertRaises(ValueError):
                    download_tokenizer_assets(config, token_env="bad;echo")
                network.assert_not_called()

    def test_concurrently_appearing_destination_is_preserved(self):
        from specpilot.assets import _publish
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, payloads = assets_config(root)
            destination = root / "assets/tokenizer"

            def competing_publish(source, target):
                target.mkdir()
                (target / "owner.txt").write_text("another process")
                _publish(source, target)

            with patch("specpilot.assets.urllib.request.build_opener", return_value=Opener(payloads)), patch("specpilot.assets._publish", side_effect=competing_publish):
                result = download_tokenizer_assets(config)
            self.assertFalse(result["ready"])
            self.assertEqual(result["blockers"][0]["code"], "destination_already_exists")
            self.assertEqual((destination / "owner.txt").read_text(), "another process")
            self.assertFalse((destination / "tokenizer.json").exists())


if __name__ == "__main__":
    unittest.main()
