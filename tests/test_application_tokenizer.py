"""Offline tokenizer asset, template and count contracts; no model execution."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from specpilot.application_tokenizer import (
    JINJA2_VERSION, load_chat_tokenizer, validate_chat_tokenizer_evidence,
)


_MODULE = "specpilot.application_tokenizer"
_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}assistant:"
_VERSIONS = {"transformers": "5.19.0", "tokenizers": "0.23.2", "jinja2": JINJA2_VERSION}
_MESSAGES = [{"role": "user", "content": "private-question-中🙂"}]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _assets(base):
    source = base / "private-tokenizer-location"
    source.mkdir()
    contents = {
        "tokenizer.json": b'{"version":"1.0","model":{"type":"WordLevel"}}',
        "tokenizer_config.json": b'{"tokenizer_class":"PreTrainedTokenizerFast"}',
        "chat_template.jinja": _TEMPLATE.encode("utf-8"),
    }
    for name, raw in contents.items():
        (source / name).write_bytes(raw)
    return {
        "backend": "transformers", "path": source.name, "model_id": "example/chat-model",
        "revision": "a" * 40,
        "files": {name: {"sha256": _sha(raw)} for name, raw in contents.items()},
        "transformers_version": _VERSIONS["transformers"],
        "tokenizers_version": _VERSIONS["tokenizers"],
        "chat_template_sha256": _sha(_TEMPLATE.encode("utf-8")),
        "chat_template_kwargs": {"enable_thinking": False},
    }


class _FastTokenizer:
    def __init__(self):
        self.is_fast = True
        self.chat_template = _TEMPLATE
        self.get_chat_template = Mock(return_value=_TEMPLATE)
        self.apply_chat_template = Mock(return_value=[101, 7, 8, 102])
        self.encode = Mock(side_effect=AssertionError("A second encoding pass is forbidden"))


class TokenizerFixtureTests(unittest.TestCase):
    def test_fixture_requires_explicit_opt_in_and_exact_identity(self):
        spec = {"backend": "fixture_utf8", "model_id": "fixture/chat", "revision": "b" * 40}
        with self.assertRaisesRegex(ValueError, "explicit fixture"):
            load_chat_tokenizer(spec, Path("."))
        for changed in ({**spec, "extra": True}, {**spec, "model_id": "actual/model"},
                        {**spec, "revision": "main"}):
            with self.subTest(spec=changed), self.assertRaises(ValueError):
                load_chat_tokenizer(changed, Path("."), allow_fixture=True)
        with self.assertRaises(ValueError):
            load_chat_tokenizer(spec, Path("."), allow_fixture=1)

    def test_fixture_counts_documented_utf8_framing_and_never_claims_model_tokens(self):
        spec = {"backend": "fixture_utf8", "model_id": "fixture/chat", "revision": "b" * 40}
        with patch(_MODULE + ".metadata.version", side_effect=AssertionError("No optional dependency")):
            counter, manifest = load_chat_tokenizer(spec, Path("."), allow_fixture=True)
            self.assertEqual(counter([{"role": "user", "content": "中🙂"}]), 31)
            self.assertEqual(counter([{"role": "user", "content": "a"}]), 25)
        self.assertTrue(manifest["fixture"])
        self.assertFalse(manifest["model_token_count"])
        self.assertFalse(manifest["remote_service_equivalence_verified"])
        self.assertIn("utf8_bytes", manifest["count_scope"])

    def test_fixture_and_formal_messages_share_strict_text_protocol(self):
        spec = {"backend": "fixture_utf8", "model_id": "fixture/chat", "revision": "b" * 40}
        count, _ = load_chat_tokenizer(spec, Path("."), allow_fixture=True)
        invalid = [[], [{"role": "tool", "content": "x"}],
                   [{"role": "user", "content": "x", "name": "private"}],
                   [{"role": "user", "content": ["x"]}],
                   [{"role": "user", "content": "\ud800"}]]
        for messages in invalid:
            with self.subTest(messages=repr(messages)), self.assertRaises(ValueError):
                count(messages)


class OfflineTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="specpilot-test-private-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.spec = _assets(self.base)
        self.tokenizer = _FastTokenizer()
        self.loader = Mock(return_value=self.tokenizer)
        self.modules = {
            "transformers": SimpleNamespace(__version__=_VERSIONS["transformers"],
                                             AutoTokenizer=SimpleNamespace(from_pretrained=self.loader)),
            "tokenizers": SimpleNamespace(__version__=_VERSIONS["tokenizers"]),
            "jinja2": SimpleNamespace(__version__=JINJA2_VERSION),
        }
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.metadata = self.stack.enter_context(patch(_MODULE + ".metadata.version", side_effect=_VERSIONS.__getitem__))
        self.importer = self.stack.enter_context(patch(_MODULE + ".import_module", side_effect=self.modules.__getitem__))

    def test_only_verified_isolated_copies_are_loaded_offline_and_survive_source_changes(self):
        source = self.base / self.spec["path"]
        (source / "unverified.py").write_text("raise RuntimeError('not permitted')", encoding="utf-8")
        stages = []

        def load(path, **kwargs):
            staged = Path(path)
            stages.append(staged)
            self.assertNotEqual(staged, source)
            self.assertEqual({p.name for p in staged.iterdir()}, set(self.spec["files"]))
            for name, record in self.spec["files"].items():
                self.assertEqual(_sha((staged / name).read_bytes()), record["sha256"])
            self.assertEqual(kwargs, {"local_files_only": True, "trust_remote_code": False, "use_fast": True})
            (source / "tokenizer.json").write_text("source changed after snapshot", encoding="utf-8")
            return self.tokenizer

        self.loader.side_effect = load
        count, manifest = load_chat_tokenizer(self.spec, self.base)
        self.assertEqual(count(_MESSAGES), 4)
        self.assertTrue(all(not stage.exists() for stage in stages))
        self.assertTrue(manifest["local_files_verified"])
        self.assertFalse(manifest["source_revision_verified"])
        self.assertFalse(manifest["remote_service_equivalence_verified"])
        self.assertFalse(manifest["model_execution_verified"])
        self.assertEqual(manifest["jinja2_version"], JINJA2_VERSION)
        self.assertNotIn(str(source), json.dumps(manifest))
        self.assertNotIn("private-question", json.dumps(manifest))
        for name, record in manifest["files"].items():
            self.assertEqual(record["sha256"], self.spec["files"][name]["sha256"])
            self.assertGreater(record["bytes"], 0)

    def test_exact_template_count_disables_truncation_without_double_encoding(self):
        before = deepcopy(_MESSAGES)
        count, manifest = load_chat_tokenizer(self.spec, self.base)
        self.assertEqual(count(_MESSAGES), 4)
        self.tokenizer.apply_chat_template.assert_called_once_with(
            before, tokenize=True, add_generation_prompt=True, truncation=False,
            return_dict=False, enable_thinking=False,
        )
        self.tokenizer.encode.assert_not_called()
        self.assertEqual(_MESSAGES, before)
        self.assertFalse(manifest["truncation"])
        self.assertEqual(manifest["chat_template_sha256"], self.spec["chat_template_sha256"])

    def test_manifest_and_spec_mutation_cannot_change_counting_arguments(self):
        count, manifest = load_chat_tokenizer(self.spec, self.base)
        manifest["chat_template_kwargs"]["enable_thinking"] = True
        self.spec["chat_template_kwargs"]["enable_thinking"] = True
        count(_MESSAGES)
        self.assertFalse(self.tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])

    def test_evidence_validation_is_pure_and_returns_a_detached_manifest(self):
        _, manifest = load_chat_tokenizer(self.spec, self.base)
        self.metadata.side_effect = AssertionError("Evidence validation cannot inspect dependencies")
        self.importer.side_effect = AssertionError("Evidence validation cannot import dependencies")
        with patch(_MODULE + "._read_regular", side_effect=AssertionError("No asset reads")):
            checked = validate_chat_tokenizer_evidence(self.spec, manifest)
        self.assertEqual(checked, manifest)
        checked["chat_template_kwargs"]["enable_thinking"] = True
        checked["files"]["tokenizer.json"]["bytes"] = 0
        self.assertFalse(manifest["chat_template_kwargs"]["enable_thinking"])
        self.assertGreater(manifest["files"]["tokenizer.json"]["bytes"], 0)

    def test_evidence_rejects_tampered_identity_template_scope_flags_or_file_records(self):
        _, manifest = load_chat_tokenizer(self.spec, self.base)
        cases = []
        for key, value in (("count_scope", "remote_service_tokens"), ("chat_template_sha256", "0" * 64),
                           ("chat_template_kwargs", {"enable_thinking": True}), ("schema_version", True),
                           ("jinja2_version", "different"), ("transformers_version", "different"),
                           ("fixture", 0), ("truncation", True), ("model_execution_verified", True),
                           ("remote_service_equivalence_verified", True), ("source_revision_verified", True)):
            cases.append({**manifest, key: value})
        for key, value in (("sha256", "0" * 64), ("bytes", True), ("bytes", -1), ("bytes", 65 * 1024 * 1024)):
            altered = deepcopy(manifest)
            altered["files"]["tokenizer.json"][key] = value
            cases.append(altered)
        cases.append({**manifest, "unexpected": "private"})
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_chat_tokenizer_evidence(self.spec, value)
        with self.assertRaises(ValueError):
            validate_chat_tokenizer_evidence({**self.spec, "unexpected": True}, manifest)

    def test_fixture_evidence_cannot_cross_the_formal_boundary(self):
        fixture = {"backend": "fixture_utf8", "model_id": "fixture/chat", "revision": "b" * 40}
        _, evidence = load_chat_tokenizer(fixture, self.base, allow_fixture=True)
        self.assertEqual(validate_chat_tokenizer_evidence(fixture, evidence, allow_fixture=True), evidence)
        with self.assertRaises(ValueError):
            validate_chat_tokenizer_evidence(fixture, evidence)
        with self.assertRaises(ValueError):
            validate_chat_tokenizer_evidence(self.spec, evidence, allow_fixture=True)
        for field, value in (("model_token_count", True), ("local_files_verified", True),
                             ("fixture_framing_version", True), ("files", {"tokenizer.json": {}})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_chat_tokenizer_evidence(fixture, {**evidence, field: value}, allow_fixture=True)

    def test_unknown_missing_fields_and_invalid_source_identity_reject_before_loading(self):
        invalid = [{**self.spec, "unexpected": True}, {**self.spec, "backend": "remote"},
                   {**self.spec, "revision": "main"}, {**self.spec, "model_id": "../private/model"},
                   {**self.spec, "path": "private\x00location"}, {**self.spec, "path": False}]
        for field in self.spec:
            invalid.append({key: value for key, value in self.spec.items() if key != field})
        for spec in invalid:
            with self.subTest(keys=sorted(spec)), self.assertRaises(ValueError):
                load_chat_tokenizer(spec, self.base)
        self.loader.assert_not_called()

    def test_kwargs_cannot_override_tokenization_truncation_or_generation_prefix(self):
        for kwargs in ({"truncation": True}, {"tokenize": False}, {"add_special_tokens": True},
                       {"add_generation_prompt": False}, {"max_length": 1}, {"enable_thinking": 1},
                       {"enable_thinking": "false"}, [], None):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_chat_tokenizer({**self.spec, "chat_template_kwargs": kwargs}, self.base)
        self.loader.assert_not_called()

    def test_flat_asset_names_only_with_bounded_exact_records(self):
        digest = "0" * 64
        for files in ({}, {"../tokenizer.json": {"sha256": digest}},
                      {"nested/tokenizer.json": {"sha256": digest}},
                      {"/tokenizer.json": {"sha256": digest}},
                      {"tokenizer\\config.json": {"sha256": digest}},
                      {"model.py": {"sha256": digest}}, {"merges.txt": {"sha256": digest}},
                      {"tokenizer.json": {"sha256": digest, "bytes": 1}},
                      {"tokenizer.json": digest}, {"tokenizer.json": {"sha256": "bad"}},
                      {f"file{i}.json": {"sha256": digest} for i in range(17)}):
            with self.subTest(files=files), self.assertRaises(ValueError):
                load_chat_tokenizer({**self.spec, "files": files}, self.base)
        self.loader.assert_not_called()

    def test_hash_mismatch_and_symlink_fail_without_path_or_content_disclosure(self):
        source = self.base / self.spec["path"]
        secret = "private-content-that-must-not-appear"
        (source / "tokenizer.json").write_text(secret, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch") as error:
            load_chat_tokenizer(self.spec, self.base)
        self.assertNotIn(str(source), str(error.exception))
        self.assertNotIn(secret, str(error.exception))
        (source / "tokenizer.json").unlink()
        (source / "tokenizer.json").symlink_to(source / "tokenizer_config.json")
        with self.assertRaisesRegex(ValueError, "read safely"):
            load_chat_tokenizer(self.spec, self.base)
        self.loader.assert_not_called()

    def test_strict_json_duplicate_keys_and_loader_references_are_rejected(self):
        source = self.base / self.spec["path"]
        cases = [b'{"private":1,"private":2}', b'{"private":NaN}', b'[]', b'\xff',
                 b'{"auto_map":{"AutoTokenizer":"private.module"}}',
                 b'{"tokenizer_file":"/private/tokenizer.json"}',
                 b'{"fast_tokenizer_files":["unverified.json"]}',
                 b'{"trust_remote_code":true}']
        for raw in cases:
            (source / "tokenizer_config.json").write_bytes(raw)
            self.spec["files"]["tokenizer_config.json"]["sha256"] = _sha(raw)
            with self.subTest(raw=raw), self.assertRaises(ValueError) as error:
                load_chat_tokenizer(self.spec, self.base)
            self.assertNotIn("/private/", str(error.exception))
        self.loader.assert_not_called()

    def test_saved_local_files_metadata_cannot_override_offline_load_argument(self):
        raw = b'{"tokenizer_class":"PreTrainedTokenizerFast","local_files_only":false}'
        (self.base / self.spec["path"] / "tokenizer_config.json").write_bytes(raw)
        self.spec["files"]["tokenizer_config.json"]["sha256"] = _sha(raw)
        load_chat_tokenizer(self.spec, self.base)
        self.assertTrue(self.loader.call_args.kwargs["local_files_only"])

    def test_file_and_aggregate_byte_budgets_reject_before_loader(self):
        with patch(_MODULE + ".MAX_TOKENIZER_FILE_BYTES", 8), self.assertRaisesRegex(ValueError, "read safely"):
            load_chat_tokenizer(self.spec, self.base)
        with patch(_MODULE + ".MAX_TOKENIZER_TOTAL_BYTES", 100), self.assertRaisesRegex(ValueError, "read safely"):
            load_chat_tokenizer(self.spec, self.base)
        self.loader.assert_not_called()

    def test_missing_or_wrong_dependency_versions_fail_before_import(self):
        for dependency in _VERSIONS:
            with self.subTest(dependency=dependency):
                versions = dict(_VERSIONS)
                versions[dependency] += ".different"
                self.metadata.side_effect = versions.__getitem__
                with self.assertRaisesRegex(ValueError, "version mismatch"):
                    load_chat_tokenizer(self.spec, self.base)
        self.importer.assert_not_called()
        self.metadata.side_effect = RuntimeError("/private/environment/path")
        with self.assertRaises(ValueError) as error:
            load_chat_tokenizer(self.spec, self.base)
        self.assertNotIn("/private/", str(error.exception))

    def test_imported_module_version_must_match_installed_metadata(self):
        self.modules["transformers"].__version__ = "different"
        with self.assertRaisesRegex(ValueError, "imported dependency version mismatch"):
            load_chat_tokenizer(self.spec, self.base)
        self.loader.assert_not_called()

    def test_slow_tokenizer_or_ambiguous_missing_or_wrong_template_is_rejected(self):
        self.tokenizer.is_fast = False
        with self.assertRaisesRegex(ValueError, "fast chat tokenizer"):
            load_chat_tokenizer(self.spec, self.base)
        self.tokenizer.is_fast = True
        self.tokenizer.chat_template = {"default": _TEMPLATE, "tool_use": "other"}
        with self.assertRaisesRegex(ValueError, "fast chat tokenizer"):
            load_chat_tokenizer(self.spec, self.base)
        self.tokenizer.chat_template = _TEMPLATE
        for returned in (None, [], "", "\ud800"):
            self.tokenizer.get_chat_template.return_value = returned
            with self.subTest(template=repr(returned)), self.assertRaisesRegex(ValueError, "fast chat tokenizer"):
                load_chat_tokenizer(self.spec, self.base)
        self.tokenizer.get_chat_template.return_value = _TEMPLATE + "unexpected"
        with self.assertRaisesRegex(ValueError, "template hash mismatch"):
            load_chat_tokenizer(self.spec, self.base)

    def test_loader_and_count_errors_do_not_include_private_exception_text(self):
        secret = "private-prompt and /private/tokenizer/path"
        self.loader.side_effect = RuntimeError(secret)
        with self.assertRaises(ValueError) as error:
            load_chat_tokenizer(self.spec, self.base)
        self.assertNotIn(secret, str(error.exception))
        self.assertTrue(error.exception.__suppress_context__)
        self.loader.side_effect = None
        count, _ = load_chat_tokenizer(self.spec, self.base)
        self.tokenizer.apply_chat_template.side_effect = RuntimeError(secret)
        with self.assertRaises(ValueError) as error:
            count(_MESSAGES)
        self.assertNotIn(secret, str(error.exception))
        self.assertTrue(error.exception.__suppress_context__)

    def test_returned_token_ids_must_be_a_nonempty_bounded_flat_integer_list(self):
        count, _ = load_chat_tokenizer(self.spec, self.base)
        for ids in ([], [True], [-1], [1.5], [float("nan")], [1 << 64], [[1]],
                    {"input_ids": [1]}, "1", (1,)):
            self.tokenizer.apply_chat_template.return_value = ids
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "invalid chat input IDs"):
                count(_MESSAGES)
        self.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        with patch(_MODULE + ".MAX_TOKEN_IDS", 2), self.assertRaisesRegex(ValueError, "invalid chat input IDs"):
            count(_MESSAGES)


@unittest.skipUnless(all(util.find_spec(name) is not None for name in ("transformers", "tokenizers", "jinja2")),
                     "optional tokenizer dependencies are not installed")
class RealFastTokenizerTests(unittest.TestCase):
    def test_real_local_fast_tokenizer_uses_each_template_special_token_once(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast

        vocabulary = {"[UNK]": 0, "<bos>": 1, "<eos>": 2, "user": 3,
                      "assistant": 4, ":": 5, "hello": 6, "你好": 7, "🙂": 8}
        core = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
        core.pre_tokenizer = pre_tokenizers.Whitespace()
        core.post_processor = processors.TemplateProcessing(
            single="<bos> $A <eos>", special_tokens=[("<bos>", 1), ("<eos>", 2)],
        )
        template = ("{{ bos_token }}{% for message in messages %}{{ message['role'] }}: "
                    "{{ message['content'] }} {{ eos_token }}{% endfor %}"
                    "{% if add_generation_prompt %}assistant: {% endif %}")
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, bos_token="<bos>",
                                           eos_token="<eos>", unk_token="[UNK]", chat_template=template)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "tiny"
            tokenizer.save_pretrained(source)
            files = {path.name: {"sha256": _sha(path.read_bytes())} for path in source.iterdir()}
            spec = {
                "backend": "transformers", "path": "tiny", "model_id": "fixture/local-fast",
                "revision": "c" * 40, "files": files,
                "transformers_version": metadata.version("transformers"),
                "tokenizers_version": metadata.version("tokenizers"),
                "chat_template_sha256": _sha(template.encode("utf-8")), "chat_template_kwargs": {},
            }
            count, manifest = load_chat_tokenizer(spec, Path(directory))
            self.assertEqual(count([{"role": "user", "content": "你好 🙂"}]), 8)
            self.assertEqual(validate_chat_tokenizer_evidence(spec, manifest), manifest)


if __name__ == "__main__":
    unittest.main()
