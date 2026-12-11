"""Offline, hash-bound chat-template input counting for application preparation.

The declared model/revision and supplied file hashes are caller inputs. This
module verifies the local bytes and tokenizer behavior; it neither attests the
upstream model revision nor establishes equivalence to a remote serving engine.
No weights are loaded, no model is executed and no network fetch is permitted.
"""
from __future__ import annotations

import hashlib
from importlib import import_module, metadata
import os
from pathlib import Path
import re
import tempfile

from .application import _read_regular
from .application_workload import _messages
from .rounds import strict_json_loads


MAX_TOKENIZER_FILES = 16
MAX_TOKENIZER_FILE_BYTES = 64 * 1024 * 1024
MAX_TOKENIZER_TOTAL_BYTES = 128 * 1024 * 1024
MAX_TOKEN_IDS = 8 * 1024 * 1024
JINJA2_VERSION = "3.1.6"
_FORMAL_FIELDS = {
    "backend", "path", "model_id", "revision", "files", "transformers_version",
    "tokenizers_version", "chat_template_sha256", "chat_template_kwargs",
}
_FIXTURE_FIELDS = {"backend", "model_id", "revision"}
_JSON_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json\Z")
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,255}\Z")
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+!_-]{0,127}\Z")
_LOAD_POINTERS = {
    "auto_map", "custom_pipelines", "tokenizer_file", "vocab_file", "merges_file",
    "added_tokens_file", "special_tokens_map_file", "tokenizer_config_file",
    "chat_template_file", "sp_model_file", "sentencepiece_model_file",
}
_FIXTURE_FRAME = "<|{role}|>\n{content}\n"
_FIXTURE_SUFFIX = "<|assistant|>\n"


def _digest(value, length):
    if (not isinstance(value, str)
            or re.fullmatch(r"[0-9a-fA-F]{" + str(length) + r"}", value) is None):
        raise ValueError("Invalid tokenizer identity digest")
    return value.lower()


def _identity(spec):
    model = spec["model_id"]
    if (not isinstance(model, str) or _MODEL_ID.fullmatch(model) is None
            or any(part in {"", ".", ".."} for part in model.split("/"))):
        raise ValueError("Invalid tokenizer model identity")
    return model, _digest(spec["revision"], 40)


def _kwargs(value):
    if (not isinstance(value, dict) or set(value) - {"enable_thinking"}
            or any(type(item) is not bool for item in value.values())):
        raise ValueError("Invalid tokenizer chat template arguments")
    return dict(value)


def _file_spec(value):
    if not isinstance(value, dict) or not 1 <= len(value) <= MAX_TOKENIZER_FILES:
        raise ValueError("Invalid tokenizer file manifest")
    result = {}
    for name, record in value.items():
        if (not isinstance(name, str)
                or (name != "chat_template.jinja" and _JSON_NAME.fullmatch(name) is None)
                or not isinstance(record, dict) or set(record) != {"sha256"}):
            raise ValueError("Invalid tokenizer file manifest")
        result[name] = _digest(record["sha256"], 64)
    return result


def _validated_spec(spec, allow_fixture):
    """Validate caller inputs without reading files or importing dependencies."""
    if not isinstance(spec, dict) or type(allow_fixture) is not bool:
        raise ValueError("Invalid tokenizer specification")
    if spec.get("backend") == "fixture_utf8":
        if set(spec) != _FIXTURE_FIELDS or not allow_fixture:
            raise ValueError("Fixture tokenizer requires explicit fixture permission")
        model, revision = _identity(spec)
        if model != "fixture/chat":
            raise ValueError("Invalid fixture tokenizer identity")
        return {"backend": "fixture_utf8", "model_id": model, "revision": revision}
    if spec.get("backend") != "transformers" or set(spec) != _FORMAL_FIELDS:
        raise ValueError("Invalid tokenizer specification")
    model, revision = _identity(spec)
    files = _file_spec(spec["files"])
    template_sha = _digest(spec["chat_template_sha256"], 64)
    kwargs = _kwargs(spec["chat_template_kwargs"])
    source_text = spec["path"]
    if (not isinstance(source_text, str) or not source_text
            or len(source_text) > 4096 or any(ord(c) < 32 for c in source_text)):
        raise ValueError("Invalid tokenizer asset location")
    for name in ("transformers", "tokenizers"):
        version = spec[name + "_version"]
        if not isinstance(version, str) or _VERSION.fullmatch(version) is None:
            raise ValueError("Invalid tokenizer dependency version")
    return {**spec, "model_id": model, "revision": revision,
            "files": {name: {"sha256": digest} for name, digest in files.items()},
            "chat_template_sha256": template_sha, "chat_template_kwargs": kwargs}


def _evidence(spec, records):
    result = {
        "schema_version": 1, "backend": spec["backend"],
        "fixture": spec["backend"] == "fixture_utf8",
        "model_id": spec["model_id"], "revision": spec["revision"], "files": records,
        "remote_service_equivalence_verified": False, "model_execution_verified": False,
        "source_revision_verified": False,
    }
    if result["fixture"]:
        return {**result,
                "count_scope": "fixture_utf8_bytes_with_role_framing_and_assistant_prefix",
                "fixture_framing_version": 1, "model_token_count": False,
                "local_files_verified": False}
    return {**result,
            "transformers_version": spec["transformers_version"],
            "tokenizers_version": spec["tokenizers_version"], "jinja2_version": JINJA2_VERSION,
            "chat_template_sha256": spec["chat_template_sha256"],
            "chat_template_kwargs": dict(spec["chat_template_kwargs"]),
            "count_scope": "local_chat_template_input_ids_with_generation_prompt",
            "tokenize": True, "add_generation_prompt": True, "truncation": False,
            "return_dict": False, "model_token_count": True, "local_files_verified": True}


def _same_typed(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return (set(actual) == set(expected)
                and all(_same_typed(actual[key], value) for key, value in expected.items()))
    return actual == expected


def validate_chat_tokenizer_evidence(spec, manifest, *, allow_fixture=False):
    """Check retained count metadata against its recipe, without loading assets.

    This is a pure shape/consistency check, not a new observation of source bytes,
    a token-count replay, or an attestation of the declared upstream revision.
    A detached validated manifest is returned; unknown fields are rejected.
    """
    spec = _validated_spec(spec, allow_fixture)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("Invalid tokenizer evidence")
    files = {} if spec["backend"] == "fixture_utf8" else spec["files"]
    if set(manifest["files"]) != set(files):
        raise ValueError("Tokenizer evidence file manifest mismatch")
    records, total = {}, 0
    for name, declared in files.items():
        observed = manifest["files"][name]
        if (not isinstance(observed, dict) or set(observed) != {"sha256", "bytes"}
                or observed["sha256"] != declared["sha256"]
                or type(observed["bytes"]) is not int
                or not 0 <= observed["bytes"] <= MAX_TOKENIZER_FILE_BYTES):
            raise ValueError("Invalid tokenizer evidence file record")
        records[name] = {"sha256": observed["sha256"], "bytes": observed["bytes"]}
        total += observed["bytes"]
    if total > MAX_TOKENIZER_TOTAL_BYTES:
        raise ValueError("Tokenizer evidence exceeds its byte budget")
    expected = _evidence(spec, records)
    if not _same_typed(manifest, expected):
        raise ValueError("Tokenizer evidence does not match its recipe")
    return expected


def _json_asset(name, raw, filenames):
    try:
        value = strict_json_loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("Tokenizer assets must contain strict UTF-8 JSON") from None
    if not isinstance(value, dict):
        raise ValueError("Tokenizer JSON assets must contain objects")
    if name in {"config.json", "tokenizer_config.json"}:
        # A complete fast-tokenizer serialization and ordinary token metadata
        # are accepted. Additional loaders or caller-selected file paths are
        # not: they could escape the verified, isolated asset directory.
        if set(value) & _LOAD_POINTERS:
            raise ValueError("Tokenizer configuration contains unsupported loader references")
        if "trust_remote_code" in value and value["trust_remote_code"] is not False:
            raise ValueError("Tokenizer configuration cannot request remote code")
        alternatives = value.get("fast_tokenizer_files", [])
        if (not isinstance(alternatives, list)
                or any(not isinstance(item, str) or item not in filenames for item in alternatives)):
            raise ValueError("Tokenizer configuration references unverified files")


def _snapshot_assets(source, staged, files):
    records, total = {}, 0
    for name in sorted(files):
        remaining = min(MAX_TOKENIZER_FILE_BYTES, MAX_TOKENIZER_TOTAL_BYTES - total)
        try:
            raw, observed, _ = _read_regular(source / name, remaining)
        except (ValueError, OSError, TypeError):
            raise ValueError("Tokenizer assets could not be read safely") from None
        if observed["sha256"] != files[name]:
            raise ValueError("Tokenizer asset hash mismatch")
        total += observed["bytes"]
        if name.endswith(".json"):
            _json_asset(name, raw, files)
        else:
            try:
                raw.decode("utf-8")
            except UnicodeError:
                raise ValueError("Tokenizer chat template must be UTF-8") from None
        try:
            descriptor = os.open(staged / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(raw)
        except OSError:
            raise ValueError("Tokenizer assets could not be isolated safely") from None
        records[name] = dict(observed)
    return records


def _load_dependencies(spec):
    expected = {}
    for name in ("transformers", "tokenizers"):
        version = spec[name + "_version"]
        try:
            installed = metadata.version(name)
        except Exception:
            raise ValueError("Tokenizer dependencies are unavailable") from None
        if installed != version:
            raise ValueError("Tokenizer dependency version mismatch")
        expected[name] = version
    try:
        if metadata.version("jinja2") != JINJA2_VERSION:
            raise ValueError("version_mismatch")
    except Exception:
        raise ValueError("Tokenizer template dependency version mismatch") from None
    expected["jinja2"] = JINJA2_VERSION
    try:
        modules = {name: import_module(name) for name in expected}
    except Exception:
        raise ValueError("Tokenizer dependencies could not be imported") from None
    if any(getattr(modules[name], "__version__", None) != version
           for name, version in expected.items()):
        raise ValueError("Tokenizer imported dependency version mismatch")
    return modules["transformers"], expected


def _fixture(spec):
    def count_messages(messages):
        messages = _messages(messages)
        # This deliberately counts UTF-8 bytes, including an explicit role
        # frame and assistant prefix. It is never presented as model tokens.
        return sum(len(_FIXTURE_FRAME.format(**message).encode("utf-8"))
                   for message in messages) + len(_FIXTURE_SUFFIX.encode("utf-8"))

    return count_messages, _evidence(spec, {})


def load_chat_tokenizer(spec: dict, base: Path, *, allow_fixture=False):
    """Return ``(count_messages, manifest)`` without contacting a model service.

    Relative source paths are resolved against ``base``. Formal tokenizer files
    must be individually hash-bound, flat JSON files or ``chat_template.jinja``.
    Only isolated copies enter ``AutoTokenizer``. The returned callable keeps
    the loaded fast tokenizer in memory after the temporary copies are removed.

    ``apply_chat_template(tokenize=True)`` is the only encoding operation: its
    template already owns special-token placement, so no second ``encode`` call
    is made. Truncation is explicitly disabled; excess or invalid output raises.
    """
    spec = _validated_spec(spec, allow_fixture)
    if spec["backend"] == "fixture_utf8":
        return _fixture(spec)
    files = {name: record["sha256"] for name, record in spec["files"].items()}
    template_sha = spec["chat_template_sha256"]
    kwargs = spec["chat_template_kwargs"]
    source_text = spec["path"]
    try:
        source = Path(source_text)
        if not source.is_absolute():
            source = Path(base) / source
    except (TypeError, ValueError, OSError):
        raise ValueError("Invalid tokenizer asset location") from None
    transformers, _ = _load_dependencies(spec)
    try:
        with tempfile.TemporaryDirectory(prefix="specpilot-tokenizer-") as directory:
            staged = Path(directory)
            records = _snapshot_assets(source, staged, files)
            try:
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    str(staged), local_files_only=True, trust_remote_code=False, use_fast=True,
                )
                if getattr(tokenizer, "is_fast", None) is not True:
                    raise ValueError("not_fast")
                # Multiple named templates are deliberately outside this first
                # profile. A later counting call cannot silently select a
                # different tool-use or other default template.
                if not isinstance(getattr(tokenizer, "chat_template", None), str):
                    raise ValueError("ambiguous_template")
                template = tokenizer.get_chat_template()
                if not isinstance(template, str) or not template:
                    raise ValueError("missing_template")
                encoded_template = template.encode("utf-8")
                if len(encoded_template) > MAX_TOKENIZER_FILE_BYTES:
                    raise ValueError("template_too_large")
            except Exception:
                raise ValueError("Tokenizer assets could not be loaded as a fast chat tokenizer") from None
            if hashlib.sha256(encoded_template).hexdigest() != template_sha:
                raise ValueError("Tokenizer chat template hash mismatch")
            tokenizer.chat_template = template
    except OSError:
        raise ValueError("Tokenizer assets could not be isolated safely") from None

    def count_messages(messages):
        messages = _messages(messages)
        try:
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, truncation=False,
                return_dict=False, **kwargs,
            )
        except Exception:
            raise ValueError("Tokenizer chat counting failed") from None
        if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_TOKEN_IDS
                or any(type(token) is not int or not 0 <= token <= (1 << 63) - 1 for token in ids)):
            raise ValueError("Tokenizer returned invalid chat input IDs")
        return len(ids)

    return count_messages, _evidence(spec, records)
